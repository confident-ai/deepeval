import math
import re
from collections import Counter
from decimal import Decimal
from itertools import permutations
from typing import Any, Callable, List, Optional, Sequence, Tuple

from deepeval.semantic_layer.evaluator import (
    EvaluatorConcern,
    EvaluatorEvalMode,
    EvaluatorInfo,
    EvaluatorTarget,
)
from deepeval.metrics import BaseMetric
from deepeval.metrics.indicator import metric_progress_indicator
from deepeval.metrics.utils import (
    check_llm_test_case_params,
    construct_verbose_logs,
)
from deepeval.test_case import LLMTestCase, SingleTurnParams

Row = Tuple[Any, ...]
Executor = Callable[[str], Sequence[Sequence[Any]]]

_CODE_FENCE = re.compile(r"^\s*```[a-zA-Z]*\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL)
_LINE_COMMENT = re.compile(r"--[^\n]*")
_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_READ_ONLY_START = re.compile(r"^\s*\(*\s*(SELECT|WITH)\b", re.IGNORECASE)
_WRITE_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|MERGE|DROP|ALTER|CREATE|TRUNCATE|"
    r"GRANT|REVOKE|ATTACH|DETACH|PRAGMA|VACUUM|COPY|CALL|EXEC|EXECUTE)\b",
    re.IGNORECASE,
)
_STRING_LITERAL = re.compile(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"")

# Above this many columns, column-order-insensitive matching falls back to
# comparing columns by position (the permutation search would be too large).
_MAX_PERMUTATION_COLUMNS = 8
_MAX_ROWS_IN_REASON = 3


class TextToSQLExecutionAccuracyMetric(BaseMetric):
    """Execution accuracy for Text-to-SQL.

    Runs the generated SQL (``actual_output``) and the reference SQL
    (``expected_output``) against the same database and passes when both
    return the same result set. This is the "execution accuracy" measure used
    by the Spider and BIRD benchmarks: two queries that look different
    (aliases, join style, column order) are equally correct if they return the
    same data.

    By default rows are compared as a multiset (row order is ignored, as SQL
    gives no order without ``ORDER BY``) and columns may appear in a different
    order. Numbers are compared after rounding to ``float_precision`` decimal
    places, so ``3``, ``3.0`` and ``Decimal("3.00")`` are equal.

    The metric is deterministic and needs no LLM. Pass either a DB-API 2.0
    ``connection`` (``sqlite3``, ``psycopg``, ``duckdb``, ...) or an
    ``executor`` callable that takes a SQL string and returns its rows.

    Only statements starting with ``SELECT`` or ``WITH`` are executed. This
    guard is best-effort, so use a read-only connection or database user.
    """

    _required_params: List[SingleTurnParams] = [
        SingleTurnParams.INPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
        SingleTurnParams.EXPECTED_OUTPUT,
    ]
    evaluator_info = EvaluatorInfo(
        summary="Measures whether generated SQL (actual_output) returns the same result set as the reference SQL (expected_output) when both are executed against the same database.",
        use_when=[
            "You evaluate a Text-to-SQL system and have reference SQL plus a database to run queries on.",
            "You need a free, repeatable correctness check with no model call.",
        ],
        avoid_when=[
            "You have no database to execute the queries against.",
            "The question has several valid answers with different result sets.",
        ],
        concern=EvaluatorConcern.CORRECTNESS,
        targets=[EvaluatorTarget.SINGLE_TURN],
        eval_modes=[EvaluatorEvalMode.DETERMINISTIC],
        score_meaning="The score is binary: 1 means both queries returned the same result set, 0 means they did not or the generated SQL failed to run.",
    )

    def __init__(
        self,
        connection: Optional[Any] = None,
        executor: Optional[Executor] = None,
        order_sensitive: bool = False,
        column_order_sensitive: bool = False,
        float_precision: int = 6,
        strip_code_fences: bool = True,
        threshold: Optional[float] = 1.0,
        include_reason: bool = True,
        strict_mode: bool = False,
        verbose_mode: bool = False,
        flaky: bool = False,
    ):
        if (connection is None) == (executor is None):
            raise ValueError(
                "TextToSQLExecutionAccuracyMetric requires exactly one of "
                "`connection` (a DB-API 2.0 connection) or `executor` "
                "(a callable that takes a SQL string and returns rows)."
            )
        if float_precision < 0:
            raise ValueError("`float_precision` must be >= 0.")
        self.connection = connection
        self.executor = executor
        self.order_sensitive = order_sensitive
        self.column_order_sensitive = column_order_sensitive
        self.float_precision = float_precision
        self.strip_code_fences = strip_code_fences
        self.threshold = 1.0 if strict_mode else threshold
        self.include_reason = include_reason
        self.strict_mode = strict_mode
        self.verbose_mode = verbose_mode
        self.flaky = flaky
        # Deterministic metric: no evaluation model is used.
        self.model = None
        self.using_native_model = False
        self.async_mode = False

    def measure(
        self,
        test_case: LLMTestCase,
        _show_indicator: bool = True,
        _in_component: bool = False,
    ) -> float:
        check_llm_test_case_params(
            test_case, self._required_params, None, None, self
        )
        self.test_case = test_case
        with metric_progress_indicator(
            self,
            _show_indicator=_show_indicator,
            _in_component=_in_component,
        ):
            generated_sql = self._clean_sql(test_case.actual_output)
            reference_sql = self._clean_sql(test_case.expected_output)

            # A broken reference is a dataset problem, not a model failure.
            reference_rows = self._run(reference_sql, label="expected_output")

            matched, detail = self._evaluate_generated(
                generated_sql, reference_rows
            )
            score = 1.0 if matched else 0.0
            self.score = (
                0 if self.strict_mode and score < self.threshold else score
            )
            self.success = self.is_successful()
            self.reason = detail if self.include_reason else None
            self.verbose_logs = construct_verbose_logs(
                self,
                steps=[
                    f"Generated SQL:\n{generated_sql}",
                    f"Reference SQL:\n{reference_sql}",
                    f"Reference rows: {len(reference_rows)}",
                    f"Score: {self.score}\nReason: {detail}",
                ],
            )
            return self.score

    async def a_measure(
        self,
        test_case: LLMTestCase,
        _show_indicator: bool = True,
        _in_component: bool = False,
    ) -> float:
        # Deterministic metric: no async work to do; reuse the sync path.
        return self.measure(
            test_case,
            _show_indicator=_show_indicator,
            _in_component=_in_component,
        )

    # ------------------------------------------------------------------ #
    # Execution
    # ------------------------------------------------------------------ #

    def _evaluate_generated(
        self, generated_sql: str, reference_rows: List[Row]
    ) -> Tuple[bool, str]:
        if not self._is_read_only(generated_sql):
            return False, (
                "The generated SQL was not executed because it is not a "
                "single read-only SELECT/WITH statement."
            )
        try:
            generated_rows = self._execute(generated_sql)
        except Exception as e:
            return False, (
                f"The generated SQL failed to execute: "
                f"{type(e).__name__}: {e}"
            )
        return self._compare(generated_rows, reference_rows)

    def _run(self, sql: str, label: str) -> List[Row]:
        if not self._is_read_only(sql):
            raise ValueError(
                f"The SQL in '{label}' must be a single read-only "
                f"SELECT/WITH statement."
            )
        try:
            return self._execute(sql)
        except Exception as e:
            raise ValueError(
                f"The SQL in '{label}' failed to execute: "
                f"{type(e).__name__}: {e}"
            ) from e

    def _execute(self, sql: str) -> List[Row]:
        if self.executor is not None:
            return [tuple(row) for row in self.executor(sql)]
        cursor = self.connection.cursor()
        try:
            cursor.execute(sql)
            return [tuple(row) for row in cursor.fetchall()]
        finally:
            try:
                cursor.close()
            except Exception:
                pass
            # Never leave a transaction open (and clear an aborted one, as
            # Postgres requires after an error). Queries are read-only, so
            # rolling back loses nothing.
            rollback = getattr(self.connection, "rollback", None)
            if rollback is not None:
                try:
                    rollback()
                except Exception:
                    pass

    # ------------------------------------------------------------------ #
    # SQL cleaning and the read-only guard
    # ------------------------------------------------------------------ #

    def _clean_sql(self, sql: str) -> str:
        sql = sql.strip()
        if self.strip_code_fences:
            fenced = _CODE_FENCE.match(sql)
            if fenced:
                sql = fenced.group(1).strip()
        return sql.rstrip().rstrip(";").rstrip()

    @staticmethod
    def _is_read_only(sql: str) -> bool:
        # Blank out string literals first, so that '--', ';' or keywords
        # inside them are not mistaken for SQL.
        code = _STRING_LITERAL.sub("''", sql)
        code_without_strings = _BLOCK_COMMENT.sub(
            " ", _LINE_COMMENT.sub(" ", code)
        )
        if ";" in code_without_strings:
            return False  # more than one statement
        if not _READ_ONLY_START.match(code_without_strings):
            return False
        return not _WRITE_KEYWORDS.search(code_without_strings)

    # ------------------------------------------------------------------ #
    # Result comparison
    # ------------------------------------------------------------------ #

    def _normalize_value(self, value: Any) -> Any:
        if isinstance(value, bool) or value is None:
            return value
        if isinstance(value, int):
            return value
        if isinstance(value, (float, Decimal)):
            as_float = float(value)
            if math.isnan(as_float):
                return "NaN"  # NaN != NaN, so give it a comparable stand-in
            if math.isinf(as_float):
                return as_float
            rounded = round(as_float, self.float_precision)
            if rounded == 0:
                return 0  # avoid -0.0 vs 0.0
            if rounded.is_integer():
                return int(rounded)
            return rounded
        if isinstance(value, (bytes, bytearray, memoryview)):
            return bytes(value)
        return value

    def _normalize_rows(self, rows: List[Row]) -> List[Row]:
        return [tuple(self._normalize_value(v) for v in row) for row in rows]

    def _rows_equal(self, generated: List[Row], reference: List[Row]) -> bool:
        if self.order_sensitive:
            return generated == reference
        return Counter(generated) == Counter(reference)

    def _compare(
        self, generated_rows: List[Row], reference_rows: List[Row]
    ) -> Tuple[bool, str]:
        generated = self._normalize_rows(generated_rows)
        reference = self._normalize_rows(reference_rows)

        gen_cols = len(generated[0]) if generated else None
        ref_cols = len(reference[0]) if reference else None
        if (
            gen_cols is not None
            and ref_cols is not None
            and gen_cols != ref_cols
        ):
            return False, (
                f"The generated SQL returned {gen_cols} column(s), but the "
                f"reference SQL returned {ref_cols}."
            )
        if len(generated) != len(reference):
            return False, (
                f"The generated SQL returned {len(generated)} row(s), but "
                f"the reference SQL returned {len(reference)}."
                + self._diff_sample(generated, reference)
            )
        if self._rows_equal(generated, reference):
            return True, self._match_reason(len(reference))

        if not self.column_order_sensitive and gen_cols:
            permuted = self._match_with_column_permutation(generated, reference)
            if permuted is not None:
                return True, (
                    self._match_reason(len(reference))
                    + f" Columns matched in a different order: {permuted}."
                )

        if self.order_sensitive and Counter(generated) == Counter(reference):
            return False, (
                "The generated SQL returned the same rows as the reference "
                "SQL, but in a different order (order_sensitive=True)."
            )
        return False, (
            "The generated SQL returned different values from the reference "
            "SQL." + self._diff_sample(generated, reference)
        )

    def _match_with_column_permutation(
        self, generated: List[Row], reference: List[Row]
    ) -> Optional[Tuple[int, ...]]:
        n = len(generated[0])
        if n < 2 or n > _MAX_PERMUTATION_COLUMNS:
            return None
        # Only try mappings where each generated column holds the same
        # multiset of values as the reference column it is mapped to.
        gen_columns = [Counter(row[i] for row in generated) for i in range(n)]
        ref_columns = [Counter(row[i] for row in reference) for i in range(n)]
        candidates = [
            [g for g in range(n) if gen_columns[g] == ref_columns[r]]
            for r in range(n)
        ]
        if any(not c for c in candidates):
            return None
        for perm in permutations(range(n)):
            if any(perm[r] not in candidates[r] for r in range(n)):
                continue
            reordered = [
                tuple(row[perm[r]] for r in range(n)) for row in generated
            ]
            if self._rows_equal(reordered, reference):
                return perm
        return None

    @staticmethod
    def _match_reason(n_rows: int) -> str:
        return (
            f"The generated SQL returned the same result set as the "
            f"reference SQL ({n_rows} row(s))."
        )

    @staticmethod
    def _diff_sample(generated: List[Row], reference: List[Row]) -> str:
        missing = list((Counter(reference) - Counter(generated)).elements())
        extra = list((Counter(generated) - Counter(reference)).elements())
        parts = []
        if missing:
            parts.append(
                f" Missing rows (sample): {missing[:_MAX_ROWS_IN_REASON]}."
            )
        if extra:
            parts.append(
                f" Unexpected rows (sample): {extra[:_MAX_ROWS_IN_REASON]}."
            )
        return "".join(parts)

    @property
    def __name__(self):
        return "Text-to-SQL Execution Accuracy"
