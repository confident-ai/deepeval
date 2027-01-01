"""Tests for TextToSQLExecutionAccuracyMetric.

Every test runs against an in-memory sqlite database, so no API key or
external database is needed.
"""

import asyncio
import sqlite3
import threading
from decimal import Decimal

import pytest

from deepeval import evaluate
from deepeval.errors import MissingTestCaseParamsError
from deepeval.evaluate.configs import AsyncConfig, DisplayConfig
from deepeval.metrics.community import TextToSQLExecutionAccuracyMetric
from deepeval.test_case import LLMTestCase


@pytest.fixture
def conn():
    connection = sqlite3.connect(":memory:")
    connection.executescript(
        """
        CREATE TABLE orders (
            id INTEGER PRIMARY KEY,
            country TEXT,
            amount REAL,
            year INTEGER,
            coupon TEXT
        );
        INSERT INTO orders VALUES
            (1, 'IN', 100.0, 2024, NULL),
            (2, 'IN',  50.5, 2024, 'NEW10'),
            (3, 'US', 200.0, 2024, NULL),
            (4, 'US',  10.0, 2023, 'NEW10'),
            (5, 'DE',  70.25, 2024, NULL);
        """
    )
    yield connection
    connection.close()


def _case(actual: str, expected: str) -> LLMTestCase:
    return LLMTestCase(
        input="Total revenue per country in 2024?",
        actual_output=actual,
        expected_output=expected,
    )


REFERENCE = (
    "SELECT country, SUM(amount) FROM orders "
    "WHERE year = 2024 GROUP BY country"
)


# --------------------------------------------------------------------- #
# Passing cases
# --------------------------------------------------------------------- #


def test_identical_sql_passes(conn):
    metric = TextToSQLExecutionAccuracyMetric(connection=conn)
    assert metric.measure(_case(REFERENCE, REFERENCE)) == 1.0
    assert metric.is_successful()
    assert "same result set" in metric.reason


def test_different_sql_same_result_passes(conn):
    generated = (
        "SELECT o.country AS c, SUM(o.amount) AS revenue FROM orders o "
        "WHERE o.year >= 2024 GROUP BY 1 ORDER BY revenue DESC"
    )
    metric = TextToSQLExecutionAccuracyMetric(connection=conn)
    assert metric.measure(_case(generated, REFERENCE)) == 1.0


def test_row_order_ignored_by_default(conn):
    metric = TextToSQLExecutionAccuracyMetric(connection=conn)
    tc = _case(
        "SELECT id FROM orders ORDER BY id DESC",
        "SELECT id FROM orders ORDER BY id ASC",
    )
    assert metric.measure(tc) == 1.0


def test_column_order_ignored_by_default(conn):
    generated = (
        "SELECT SUM(amount), country FROM orders "
        "WHERE year = 2024 GROUP BY country"
    )
    metric = TextToSQLExecutionAccuracyMetric(connection=conn)
    assert metric.measure(_case(generated, REFERENCE)) == 1.0
    assert "different order" in metric.reason


def test_numeric_normalization():
    # 3 vs 3.0 vs Decimal("3.000"), and float noise (0.1 + 0.2), compare equal.
    rows = {
        "SELECT a": [(3, 0.1 + 0.2, -0.0)],
        "SELECT b": [(Decimal("3.000"), Decimal("0.300000"), 0)],
    }
    metric = TextToSQLExecutionAccuracyMetric(executor=lambda sql: rows[sql])
    assert metric.measure(_case("SELECT a", "SELECT b")) == 1.0


def test_nan_values_compare_equal():
    rows = {
        "SELECT a": [(float("nan"),)],
        "SELECT b": [(float("nan"),)],
    }
    metric = TextToSQLExecutionAccuracyMetric(executor=lambda sql: rows[sql])
    assert metric.measure(_case("SELECT a", "SELECT b")) == 1.0


def test_nulls_compare_equal(conn):
    metric = TextToSQLExecutionAccuracyMetric(connection=conn)
    tc = _case(
        "SELECT id, coupon FROM orders WHERE coupon IS NULL",
        "SELECT id, coupon FROM orders WHERE coupon IS NULL ORDER BY id",
    )
    assert metric.measure(tc) == 1.0


def test_code_fences_and_trailing_semicolon_stripped(conn):
    generated = f"```sql\n{REFERENCE};\n```"
    metric = TextToSQLExecutionAccuracyMetric(connection=conn)
    assert metric.measure(_case(generated, REFERENCE)) == 1.0


def test_empty_results_match(conn):
    metric = TextToSQLExecutionAccuracyMetric(connection=conn)
    tc = _case(
        "SELECT id FROM orders WHERE year = 1999",
        "SELECT id FROM orders WHERE amount < 0",
    )
    assert metric.measure(tc) == 1.0


def test_string_literal_with_keywords_is_allowed(conn):
    metric = TextToSQLExecutionAccuracyMetric(connection=conn)
    tc = _case(
        "SELECT id FROM orders WHERE coupon = 'DROP; DELETE --'",
        "SELECT id FROM orders WHERE 1 = 0",
    )
    assert metric.measure(tc) == 1.0


# --------------------------------------------------------------------- #
# Failing cases
# --------------------------------------------------------------------- #


def test_wrong_filter_fails_with_row_sample(conn):
    generated = "SELECT country, SUM(amount) FROM orders GROUP BY country"  # forgot the year filter
    metric = TextToSQLExecutionAccuracyMetric(connection=conn)
    assert metric.measure(_case(generated, REFERENCE)) == 0.0
    assert not metric.is_successful()
    assert "different values" in metric.reason
    assert (
        "Missing rows" in metric.reason and "Unexpected rows" in metric.reason
    )


def test_row_count_mismatch(conn):
    metric = TextToSQLExecutionAccuracyMetric(connection=conn)
    tc = _case("SELECT id FROM orders", "SELECT id FROM orders WHERE id < 3")
    assert metric.measure(tc) == 0.0
    assert "5 row(s)" in metric.reason and "2" in metric.reason


def test_column_count_mismatch(conn):
    metric = TextToSQLExecutionAccuracyMetric(connection=conn)
    tc = _case("SELECT country FROM orders", "SELECT id, country FROM orders")
    assert metric.measure(tc) == 0.0
    assert "column(s)" in metric.reason


def test_order_sensitive_flags_wrong_order(conn):
    metric = TextToSQLExecutionAccuracyMetric(
        connection=conn, order_sensitive=True
    )
    tc = _case(
        "SELECT id FROM orders ORDER BY id DESC",
        "SELECT id FROM orders ORDER BY id ASC",
    )
    assert metric.measure(tc) == 0.0
    assert "different order" in metric.reason


def test_column_order_sensitive(conn):
    generated = (
        "SELECT SUM(amount), country FROM orders "
        "WHERE year = 2024 GROUP BY country"
    )
    metric = TextToSQLExecutionAccuracyMetric(
        connection=conn, column_order_sensitive=True
    )
    assert metric.measure(_case(generated, REFERENCE)) == 0.0


def test_float_precision_controls_tolerance(conn):
    rows = {"SELECT a": [(1.0001,)], "SELECT b": [(1.0002,)]}
    loose = TextToSQLExecutionAccuracyMetric(
        executor=lambda sql: rows[sql], float_precision=3
    )
    strict = TextToSQLExecutionAccuracyMetric(
        executor=lambda sql: rows[sql], float_precision=6
    )
    assert loose.measure(_case("SELECT a", "SELECT b")) == 1.0
    assert strict.measure(_case("SELECT a", "SELECT b")) == 0.0


def test_generated_sql_error_scores_zero(conn):
    metric = TextToSQLExecutionAccuracyMetric(connection=conn)
    tc = _case("SELECT revenue FROM sales", REFERENCE)
    assert metric.measure(tc) == 0.0
    assert "failed to execute" in metric.reason
    assert "no such table" in metric.reason


# --------------------------------------------------------------------- #
# Safety
# --------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "generated",
    [
        "DELETE FROM orders",
        "DROP TABLE orders",
        "UPDATE orders SET amount = 0",
        "SELECT 1; DELETE FROM orders",
        "WITH x AS (SELECT 1) DELETE FROM orders",
        "INSERT INTO orders VALUES (9, 'X', 1, 2024, NULL)",
    ],
)
def test_non_read_only_generated_sql_is_not_executed(conn, generated):
    metric = TextToSQLExecutionAccuracyMetric(connection=conn)
    assert (
        metric.measure(_case(generated, "SELECT COUNT(*) FROM orders")) == 0.0
    )
    assert "not executed" in metric.reason
    # The table is untouched.
    assert conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 5


def test_broken_reference_raises(conn):
    metric = TextToSQLExecutionAccuracyMetric(connection=conn)
    with pytest.raises(ValueError, match="expected_output"):
        metric.measure(_case(REFERENCE, "SELECT nope FROM nowhere"))


# --------------------------------------------------------------------- #
# Configuration and plumbing
# --------------------------------------------------------------------- #


def test_requires_exactly_one_of_connect_connection_or_executor(conn):
    with pytest.raises(ValueError):
        TextToSQLExecutionAccuracyMetric()
    with pytest.raises(ValueError):
        TextToSQLExecutionAccuracyMetric(
            connection=conn, executor=lambda sql: []
        )
    with pytest.raises(ValueError):
        TextToSQLExecutionAccuracyMetric(connection=conn, connect=lambda: conn)


def test_missing_expected_output_raises(conn):
    metric = TextToSQLExecutionAccuracyMetric(connection=conn)
    tc = LLMTestCase(input="q", actual_output=REFERENCE)
    with pytest.raises(MissingTestCaseParamsError):
        metric.measure(tc)


def test_include_reason_false(conn):
    metric = TextToSQLExecutionAccuracyMetric(
        connection=conn, include_reason=False
    )
    metric.measure(_case(REFERENCE, REFERENCE))
    assert metric.reason is None


def test_threshold_none_is_score_only(conn):
    metric = TextToSQLExecutionAccuracyMetric(connection=conn, threshold=None)
    assert metric.measure(_case("SELECT 1", "SELECT 2")) == 0.0


def test_async_measure_matches_sync(conn):
    metric = TextToSQLExecutionAccuracyMetric(connection=conn)
    score = asyncio.run(metric.a_measure(_case(REFERENCE, REFERENCE)))
    assert score == 1.0


def test_name():
    metric = TextToSQLExecutionAccuracyMetric(executor=lambda sql: [])
    assert metric.__name__ == "Text-to-SQL Execution Accuracy"


# --------------------------------------------------------------------- #
# Result values: arrays/JSON, exact numbers, NaN
# --------------------------------------------------------------------- #


def _fixed_executor(results):
    """Executor returning canned rows: results[sql] -> rows."""
    return lambda sql: results[sql]


def test_array_and_json_values_are_compared():
    rows = [([1, 2], {"a": 1, "b": [3]})]
    metric = TextToSQLExecutionAccuracyMetric(
        executor=_fixed_executor({"SELECT 1": rows, "SELECT 2": list(rows)})
    )
    assert metric.measure(_case("SELECT 1", "SELECT 2")) == 1.0

    metric = TextToSQLExecutionAccuracyMetric(
        executor=_fixed_executor(
            {"SELECT 1": [([1, 2],)], "SELECT 2": [([2, 1],)]}
        )
    )
    assert metric.measure(_case("SELECT 1", "SELECT 2")) == 0.0


def test_large_exact_numbers_keep_their_digits():
    big = 9007199254740993  # not representable as a float
    metric = TextToSQLExecutionAccuracyMetric(
        executor=_fixed_executor(
            {
                "SELECT 1": [(Decimal("9007199254740993"),)],
                "SELECT 2": [(big,)],
                "SELECT 3": [(big - 1,)],
            }
        )
    )
    assert metric.measure(_case("SELECT 1", "SELECT 2")) == 1.0
    assert metric.measure(_case("SELECT 1", "SELECT 3")) == 0.0


def test_distinct_precise_decimals_stay_distinct():
    metric = TextToSQLExecutionAccuracyMetric(
        executor=_fixed_executor(
            {
                "SELECT 1": [(Decimal("12345678901234567.01"),)],
                "SELECT 2": [(Decimal("12345678901234567.02"),)],
                "SELECT 3": [(Decimal("12345678901234567.0100"),)],
            }
        )
    )
    assert metric.measure(_case("SELECT 1", "SELECT 2")) == 0.0
    assert metric.measure(_case("SELECT 1", "SELECT 3")) == 1.0


def test_numeric_nan_does_not_match_text_nan():
    metric = TextToSQLExecutionAccuracyMetric(
        executor=_fixed_executor(
            {"SELECT 1": [(float("nan"),)], "SELECT 2": [("NaN",)]}
        )
    )
    assert metric.measure(_case("SELECT 1", "SELECT 2")) == 0.0


# --------------------------------------------------------------------- #
# Connections, threads and transactions
# --------------------------------------------------------------------- #


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "shop.db"
    with sqlite3.connect(path) as setup:
        setup.executescript(
            """
            CREATE TABLE orders (country TEXT, amount REAL, year INTEGER);
            INSERT INTO orders VALUES
                ('IN', 100.0, 2024), ('IN', 50.5, 2024), ('US', 200.0, 2024);
            """
        )
    setup.close()
    return path


def test_connection_with_pending_writes_is_refused(conn):
    conn.execute("INSERT INTO orders VALUES (6, 'FR', 1.0, 2024, NULL)")
    assert conn.in_transaction
    metric = TextToSQLExecutionAccuracyMetric(connection=conn)
    with pytest.raises(ValueError, match="open transaction"):
        metric.measure(_case(REFERENCE, REFERENCE))
    # The caller's uncommitted row was not rolled back.
    assert conn.in_transaction
    assert conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 6


def test_connect_factory_opens_and_closes_a_connection(db_path):
    opened = []

    def connect():
        connection = sqlite3.connect(db_path)
        opened.append(connection)
        return connection

    metric = TextToSQLExecutionAccuracyMetric(connect=connect)
    assert metric.measure(_case(REFERENCE, REFERENCE)) == 1.0
    assert len(opened) == 1
    with pytest.raises(sqlite3.ProgrammingError):
        opened[0].execute("SELECT 1")  # closed


def test_connect_factory_works_from_another_thread(db_path):
    metric = TextToSQLExecutionAccuracyMetric(
        connect=lambda: sqlite3.connect(db_path)
    )
    scores = []
    worker = threading.Thread(
        target=lambda: scores.append(
            metric.measure(_case(REFERENCE, REFERENCE))
        )
    )
    worker.start()
    worker.join()
    assert scores == [1.0]


def test_thread_bound_connection_error_explains_the_fix(db_path):
    connection = sqlite3.connect(db_path)  # bound to this thread
    metric = TextToSQLExecutionAccuracyMetric(connection=connection)
    errors = []

    def run():
        try:
            metric.measure(_case(REFERENCE, REFERENCE))
        except ValueError as e:
            errors.append(str(e))

    worker = threading.Thread(target=run)
    worker.start()
    worker.join()
    connection.close()
    assert errors and "connect=" in errors[0]


def test_a_measure_with_connect_runs_off_the_event_loop(db_path):
    loop_thread = threading.get_ident()
    query_threads = []

    def connect():
        query_threads.append(threading.get_ident())
        return sqlite3.connect(db_path)

    metric = TextToSQLExecutionAccuracyMetric(connect=connect)
    assert asyncio.run(metric.a_measure(_case(REFERENCE, REFERENCE))) == 1.0
    assert query_threads and query_threads[0] != loop_thread


@pytest.mark.parametrize("run_async", [True, False])
def test_evaluate_with_connect(db_path, run_async):
    metric = TextToSQLExecutionAccuracyMetric(
        connect=lambda: sqlite3.connect(db_path)
    )
    result = evaluate(
        test_cases=[_case(REFERENCE, REFERENCE)],
        metrics=[metric],
        async_config=AsyncConfig(run_async=run_async),
        display_config=DisplayConfig(show_indicator=False, print_results=False),
    )
    metric_data = result.test_results[0].metrics_data[0]
    assert metric_data.error is None
    assert metric_data.score == 1.0
