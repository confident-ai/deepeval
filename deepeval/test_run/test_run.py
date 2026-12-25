from datetime import datetime
from enum import Enum
import logging
import os
import json
from pathlib import Path
from pydantic import BaseModel, Field
from typing import Any, Optional, List, Dict, Union, Tuple
import sys
from rich.table import Table
from rich.console import Console
from rich import print


from deepeval.metrics import BaseMetric
from deepeval.confident.api import Api, Endpoints, HttpMethods, is_confident
from deepeval.test_run.api import (
    LLMApiTestCase,
    ConversationalApiTestCase,
    TestRunHttpResponse,
    MetricData,
    Classification,
)
from deepeval.tracing.utils import make_json_serializable
from deepeval.tracing.api import SpanApiType, span_api_type_literals
from deepeval.test_case import LLMTestCase, ConversationalTestCase
from deepeval.utils import (
    custom_console,
    delete_file_if_exists,
    get_is_running_deepeval,
    get_test_run_official,
    is_read_only_env,
    open_browser,
    shorten,
    format_turn,
    len_short,
)
from deepeval.test_run.cache import global_test_run_cache_manager
from deepeval.test_run.stream import TestRunStream
from deepeval.telemetry import (
    LoginPromptSurface,
    capture_login_prompt_shown,
)
from deepeval.constants import CONFIDENT_TEST_CASE_BATCH_SIZE, HIDDEN_DIR
from deepeval.config.settings import get_settings
from deepeval.prompt import (
    PromptMessage,
    ModelSettings,
    PromptInterpolationType,
    OutputType,
)
from rich.panel import Panel
from rich.columns import Columns

portalocker = None
if not is_read_only_env():
    try:
        import portalocker
    except Exception as e:
        print(
            f"Warning: failed to import portalocker: {e}",
            file=sys.stderr,
        )
else:
    print(
        "Warning: DeepEval is configured for read only environment. Test runs will not be written to disk."
    )


TEMP_FILE_PATH = f"{HIDDEN_DIR}/.temp_test_run_data.json"
LATEST_TEST_RUN_FILE_PATH = f"{HIDDEN_DIR}/.latest_test_run.json"
# Full TestRun payload (same as timestamped exports); overwritten each run.
LATEST_FULL_TEST_RUN_FILE_PATH = f"{HIDDEN_DIR}/.latest_run_full.json"
LATEST_TEST_RUN_DATA_KEY = "testRunData"
LATEST_TEST_RUN_LINK_KEY = "testRunLink"
console = Console()
logger = logging.getLogger(__name__)

# The stream's identifier for a test case is never part of a test case upload.
UPLOAD_EXCLUDED_TEST_CASE_FIELDS = {
    "test_cases": {"__all__": {"stream_uuid"}},
    "conversational_test_cases": {"__all__": {"stream_uuid"}},
}


MONTH_ABBREVIATIONS = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)


def default_test_run_identifier(started_at: datetime) -> str:
    """The name a run gets on Confident AI when none was given, e.g.
    ``Deepeval Run Dec 11 2:05 pm``. Spelled out rather than through
    strftime so the user's locale can't change it."""
    hour = started_at.hour % 12 or 12
    meridiem = "am" if started_at.hour < 12 else "pm"
    month = MONTH_ABBREVIATIONS[started_at.month - 1]
    return (
        f"Deepeval Run {month} {started_at.day} "
        f"{hour}:{started_at.minute:02d} {meridiem}"
    )


def _announce_streamed_test_run(link: str):
    # Printed from the stream's background thread. It goes through the
    # console the progress bars use, so it lands above them instead of
    # tearing through their redraw.
    custom_console.print(
        "[rgb(5,245,141)]✓[/rgb(5,245,141)] Watch this test run live on "
        f"Confident AI: [link={link}]{link}[/link]"
    )
    open_browser(link)


class TestRunResultDisplay(Enum):
    ALL = "all"
    FAILING = "failing"
    PASSING = "passing"


class MetricScoreType(BaseModel):
    metric: str
    score: float

    @classmethod
    def from_metric(cls, metric: BaseMetric):
        return cls(metric=metric.__name__, score=metric.score)


class MetricScores(BaseModel):
    metric: str
    scores: List[float]
    passes: int
    fails: int
    errors: int


class TraceMetricScores(BaseModel):
    agent: Dict[str, Dict[str, MetricScores]] = Field(default_factory=dict)
    tool: Dict[str, Dict[str, MetricScores]] = Field(default_factory=dict)
    retriever: Dict[str, Dict[str, MetricScores]] = Field(default_factory=dict)
    llm: Dict[str, Dict[str, MetricScores]] = Field(default_factory=dict)
    base: Dict[str, Dict[str, MetricScores]] = Field(default_factory=dict)


class PromptData(BaseModel):
    alias: Optional[str] = None
    hash: Optional[str] = None
    version: Optional[str] = None
    text_template: Optional[str] = None
    messages_template: Optional[List[PromptMessage]] = None
    model_settings: Optional[ModelSettings] = None
    output_type: Optional[OutputType] = None
    interpolation_type: Optional[PromptInterpolationType] = None


class MetricsAverageDict:
    def __init__(self):
        self.metric_dict = {}
        self.metric_count = {}

    def add_metric(self, metric_name, score):
        if metric_name not in self.metric_dict:
            self.metric_dict[metric_name] = score
            self.metric_count[metric_name] = 1
        else:
            self.metric_dict[metric_name] += score
            self.metric_count[metric_name] += 1

    def get_average_metric_score(self):
        return [
            MetricScoreType(
                metric=metric,
                score=self.metric_dict[metric] / self.metric_count[metric],
            )
            for metric in self.metric_dict
        ]


class RemainingTestRun(BaseModel):
    testRunId: str
    test_cases: List[LLMApiTestCase] = Field(
        alias="testCases", default_factory=lambda: []
    )
    conversational_test_cases: List[ConversationalApiTestCase] = Field(
        alias="conversationalTestCases", default_factory=lambda: []
    )


class TestRun(BaseModel):
    test_file: Optional[str] = Field(
        None,
        alias="testFile",
    )
    test_cases: List[LLMApiTestCase] = Field(
        alias="testCases", default_factory=lambda: []
    )
    conversational_test_cases: List[ConversationalApiTestCase] = Field(
        alias="conversationalTestCases", default_factory=lambda: []
    )
    metrics_scores: List[MetricScores] = Field(
        default_factory=lambda: [], alias="metricsScores"
    )
    trace_metrics_scores: Optional[TraceMetricScores] = Field(
        None, alias="traceMetricsScores"
    )
    identifier: Optional[str] = None
    hyperparameters: Optional[Dict[str, Any]] = Field(None)
    prompts: Optional[List[PromptData]] = Field(None)
    test_passed: Optional[int] = Field(None, alias="testPassed")
    test_failed: Optional[int] = Field(None, alias="testFailed")
    run_duration: float = Field(0.0, alias="runDuration")
    evaluation_cost: Union[float, None] = Field(None, alias="evaluationCost")
    dataset_alias: Optional[str] = Field(None, alias="datasetAlias")
    dataset_id: Optional[str] = Field(None, alias="datasetId")
    dataset_version: Optional[str] = Field(None, alias="datasetVersion")
    official: bool = False

    @staticmethod
    def _stable_identity_value(value: Any) -> str:
        return json.dumps(
            make_json_serializable(value),
            sort_keys=True,
            separators=(",", ":"),
        )

    @classmethod
    def _get_llm_test_case_identity(
        cls, test_case: LLMApiTestCase
    ) -> Tuple[str, ...]:
        return (
            test_case.name,
            cls._stable_identity_value(test_case.input),
            cls._stable_identity_value(test_case.expected_output),
            cls._stable_identity_value(test_case.context),
            cls._stable_identity_value(test_case.retrieval_context),
            cls._stable_identity_value(test_case.tools_called),
            cls._stable_identity_value(test_case.expected_tools),
            cls._stable_identity_value(test_case.tags),
            cls._stable_identity_value(test_case.metadata),
            cls._stable_identity_value(test_case.comments),
            cls._stable_identity_value(test_case.images_mapping),
        )

    @classmethod
    def _get_conversational_test_case_identity(
        cls, test_case: ConversationalApiTestCase
    ) -> Tuple[str, ...]:
        return (
            test_case.name,
            cls._stable_identity_value(test_case.scenario),
            cls._stable_identity_value(test_case.expected_outcome),
            cls._stable_identity_value(test_case.user_description),
            cls._stable_identity_value(test_case.context),
            cls._stable_identity_value(test_case.turns),
            cls._stable_identity_value(test_case.tags),
            cls._stable_identity_value(test_case.metadata),
            cls._stable_identity_value(test_case.comments),
            cls._stable_identity_value(test_case.images_mapping),
        )

    @classmethod
    def _get_test_case_identity(
        cls, test_case: Union[LLMApiTestCase, ConversationalApiTestCase]
    ) -> Tuple[str, ...]:
        if isinstance(test_case, ConversationalApiTestCase):
            return cls._get_conversational_test_case_identity(test_case)
        return cls._get_llm_test_case_identity(test_case)

    def add_test_case(
        self, api_test_case: Union[LLMApiTestCase, ConversationalApiTestCase]
    ):
        if isinstance(api_test_case, ConversationalApiTestCase):
            target_test_cases = self.conversational_test_cases
        else:
            target_test_cases = self.test_cases

        api_test_case_identity = self._get_test_case_identity(api_test_case)
        replaced_evaluation_cost = None
        for index, test_case in enumerate(target_test_cases):
            if (
                self._get_test_case_identity(test_case)
                == api_test_case_identity
            ):
                replaced_evaluation_cost = test_case.evaluation_cost
                target_test_cases[index] = api_test_case
                break
        else:
            target_test_cases.append(api_test_case)

        if (
            replaced_evaluation_cost is not None
            and self.evaluation_cost is not None
        ):
            self.evaluation_cost -= replaced_evaluation_cost

        if api_test_case.evaluation_cost is not None:
            if self.evaluation_cost is None:
                self.evaluation_cost = api_test_case.evaluation_cost
            else:
                self.evaluation_cost += api_test_case.evaluation_cost

    def set_dataset_properties(
        self,
        test_case: Union[LLMTestCase, ConversationalTestCase],
    ):
        if self.dataset_alias is None:
            self.dataset_alias = test_case._dataset_alias

        if self.dataset_id is None:
            self.dataset_id = test_case._dataset_id
            # Taken with the id so the version always belongs to that dataset.
            self.dataset_version = test_case._dataset_version

    @staticmethod
    def _assign_unique_orders(test_cases):
        """Assign unique sequential orders to a sorted list of test cases.

        Preserves the original gap-filling behaviour (only touch test cases
        whose order is ``None``) **unless** duplicates are detected.  When
        multiple ``evaluate()`` calls accumulate into the same test run each
        call starts its order counter from 0, producing duplicates such as
        ``[0, 0, 1, 1, ...]``.  Confident AI treats ``order`` as a unique
        position identifier, so duplicates cause earlier test cases to be
        displayed as *Skipped*.  In that case we fall back to a full
        sequential re-number to guarantee uniqueness.
        """
        # --- original logic: fill Nones, keep existing values ---
        highest_order = 0
        for test_case in test_cases:
            if test_case.order is None:
                test_case.order = highest_order
            highest_order = test_case.order + 1

        # --- check for duplicates introduced by accumulation ---
        seen = set()
        has_duplicates = False
        for test_case in test_cases:
            if test_case.order in seen:
                has_duplicates = True
                break
            seen.add(test_case.order)

        if has_duplicates:
            for i, test_case in enumerate(test_cases):
                test_case.order = i

    def sort_test_cases(self):
        self.test_cases.sort(
            key=lambda x: (x.order if x.order is not None else float("inf"))
        )
        self._assign_unique_orders(self.test_cases)

        self.conversational_test_cases.sort(
            key=lambda x: (x.order if x.order is not None else float("inf"))
        )
        self._assign_unique_orders(self.conversational_test_cases)

    def construct_metrics_scores(self) -> int:
        # Use a dict to aggregate scores, passes, and fails for each metric.
        metrics_dict: Dict[str, Dict[str, Any]] = {}
        # Add dict for trace metrics
        trace_metrics_dict: Dict[
            span_api_type_literals, Dict[str, Dict[str, Dict[str, Any]]]
        ] = {
            SpanApiType.AGENT.value: {},
            SpanApiType.TOOL.value: {},
            SpanApiType.RETRIEVER.value: {},
            SpanApiType.LLM.value: {},
            SpanApiType.BASE.value: {},
        }
        valid_scores = 0

        def process_metric_data(metric_data: MetricData):
            """
            Process and aggregate metric data for overall test metrics.

            Args:
                metric_data: The metric data to process
            """
            nonlocal valid_scores
            metric_name = metric_data.name
            score = metric_data.score
            success = metric_data.success

            # Uploaded as the test case's expectationsData, not as a metric.
            if metric_data.expectations_data is not None:
                if score is not None and success is not None:
                    valid_scores += 1
                return

            if metric_name not in metrics_dict:
                metrics_dict[metric_name] = {
                    "scores": [],
                    "passes": 0,
                    "fails": 0,
                    "errors": 0,
                }

            metric_dict = metrics_dict[metric_name]

            if score is None or success is None:
                metric_dict["errors"] += 1
            else:
                valid_scores += 1
                metric_dict["scores"].append(score)
                if success:
                    metric_dict["passes"] += 1
                else:
                    metric_dict["fails"] += 1

        def process_span_metric_data(
            metric_data: MetricData,
            span_type: span_api_type_literals,
            span_name: str,
        ):
            """
            Process and aggregate metric data for a specific span.

            Args:
                metric_data: The metric data to process
                span_type: The type of span (agent, tool, retriever, llm, base)
                span_name: The name of the span
            """
            metric_name = metric_data.name
            score = metric_data.score
            success = metric_data.success

            if span_name not in trace_metrics_dict[span_type]:
                trace_metrics_dict[span_type][span_name] = {}

            if metric_name not in trace_metrics_dict[span_type][span_name]:
                trace_metrics_dict[span_type][span_name][metric_name] = {
                    "scores": [],
                    "passes": 0,
                    "fails": 0,
                    "errors": 0,
                }

            metric_dict = trace_metrics_dict[span_type][span_name][metric_name]

            if score is None or success is None:
                metric_dict["errors"] += 1
            else:
                metric_dict["scores"].append(score)
                if success:
                    metric_dict["passes"] += 1
                else:
                    metric_dict["fails"] += 1

        def process_spans(spans, span_type: span_api_type_literals):
            """
            Process all metrics for a list of spans of a specific type.

            Args:
                spans: List of spans to process
                span_type: The type of spans being processed
            """
            for span in spans:
                if span.metrics_data is not None:
                    for metric_data in span.metrics_data:
                        process_metric_data(metric_data)
                        process_span_metric_data(
                            metric_data, span_type, span.name
                        )

        # Process non-conversational test cases.
        for test_case in self.test_cases:
            if test_case.metrics_data is None:
                continue
            for metric_data in test_case.metrics_data:
                process_metric_data(metric_data)

            if test_case.trace is None:
                continue

            # Process all span types using the helper function
            process_spans(test_case.trace.agent_spans, SpanApiType.AGENT.value)
            process_spans(test_case.trace.tool_spans, SpanApiType.TOOL.value)
            process_spans(
                test_case.trace.retriever_spans, SpanApiType.RETRIEVER.value
            )
            process_spans(test_case.trace.llm_spans, SpanApiType.LLM.value)
            process_spans(test_case.trace.base_spans, SpanApiType.BASE.value)

        # Process conversational test cases.
        for convo_test_case in self.conversational_test_cases:
            if convo_test_case.metrics_data is not None:
                for metric_data in convo_test_case.metrics_data:
                    process_metric_data(metric_data)

        # Create MetricScores objects with the aggregated data.
        self.metrics_scores = [
            MetricScores(
                metric=metric,
                scores=data["scores"],
                passes=data["passes"],
                fails=data["fails"],
                errors=data["errors"],
            )
            for metric, data in metrics_dict.items()
        ]

        # Create a single TraceMetricScores object instead of a list
        trace_metrics_score = TraceMetricScores()
        has_span_metrics = False

        for span_type, spans in trace_metrics_dict.items():
            if not spans:  # Skip empty span types
                continue

            span_dict = {}
            for span_name, metrics in spans.items():
                span_dict[span_name] = {
                    metric_name: MetricScores(
                        metric=metric_name,
                        scores=metric_data["scores"],
                        passes=metric_data["passes"],
                        fails=metric_data["fails"],
                        errors=metric_data["errors"],
                    )
                    for metric_name, metric_data in metrics.items()
                }

            if span_dict:  # Only set if there are spans
                has_span_metrics = True
                setattr(trace_metrics_score, span_type, span_dict)

        # Set to None if no span metrics were found
        self.trace_metrics_scores = (
            trace_metrics_score if has_span_metrics else None
        )
        return valid_scores

    def has_metrics_data(self) -> bool:
        """Whether any test case ran metrics, on itself or on its trace, as
        opposed to a run whose test cases only carry classifications."""
        return any(
            test_case.metrics_data
            or getattr(test_case, "trace", None) is not None
            for test_case in [*self.test_cases, *self.conversational_test_cases]
        )

    def calculate_test_passes_and_fails(self):
        test_passed = 0
        test_failed = 0
        for test_case in self.test_cases:
            if test_case.success is not None:
                if test_case.success:
                    test_passed += 1
                else:
                    test_failed += 1

        for test_case in self.conversational_test_cases:
            # we don't count for conversational messages success
            if test_case.success is not None:
                if test_case.success:
                    test_passed += 1
                else:
                    test_failed += 1

        self.test_passed = test_passed
        self.test_failed = test_failed

    def save(self, f):
        try:
            body = self.model_dump(by_alias=True, exclude_none=True)
        except AttributeError:
            body = self.dict(by_alias=True, exclude_none=True)
        json.dump(body, f, cls=TestRunEncoder)
        f.flush()
        os.fsync(f.fileno())
        return self

    @classmethod
    def load(cls, f):
        data: dict = json.load(f)
        return cls(**data)

    def guard_mllm_test_cases(self):
        for test_case in self.test_cases:
            if test_case.is_multimodal():
                raise ValueError(
                    "Unable to send multimodal test cases to Confident AI."
                )


class TestRunEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, Enum):
            return obj.value
        return make_json_serializable(obj)


class TestRunManager:
    def __init__(self):
        self.test_run = None
        self.temp_file_path = TEMP_FILE_PATH
        self.save_to_disk = False
        self.disable_request = False
        self.results_folder: Optional[str] = None
        self.results_subfolder: Optional[str] = None
        # Timestamped export if one was written, else rolling snapshot.
        # Consumed by the post-run inspect prompt. In sqlite mode this is
        # the `.db` path and `last_saved_run_id` identifies the row.
        self.last_saved_path: Optional[Path] = None
        self.last_saved_run_id: Optional[int] = None
        self.stream: Optional[TestRunStream] = None
        # Set when the run was stopped before it finished, e.g. by Ctrl+C.
        self.interrupted = False
        # When this run started, in local time; names a run sent to
        # Confident AI without an identifier.
        self.started_at: Optional[datetime] = None

    def reset(self, keep_stream: bool = False):
        """Start over for a new run. ``keep_stream`` keeps the open stream for
        an evaluation of the conversations simulated into it (see
        ``continues_stream``); that evaluation now owns ending the run."""
        self.test_run = None
        self.temp_file_path = TEMP_FILE_PATH
        self.save_to_disk = False
        self.disable_request = False
        self.results_folder = None
        self.results_subfolder = None
        self.last_saved_path = None
        self.last_saved_run_id = None
        self.interrupted = False
        if keep_stream and self.stream is not None:
            self.stream.cancel_on_exit = False
            return
        self.started_at = None
        # A stream still open here belongs to a run that never wrapped up.
        if self.stream is not None:
            self.stream.cancel_in_background()
            self.stream = None

    def start_stream(
        self,
        identifier: Optional[str] = None,
        test_file: Optional[str] = None,
        conversational: Optional[bool] = None,
    ) -> bool:
        """Stream this run to Confident AI while it runs. Returns whether a
        new stream was started, so the caller knows it owns ending it."""
        if (
            self.stream is not None
            or self.disable_request
            or not is_confident()
            or get_settings().CONFIDENT_TEST_RUN_STREAMING is False
        ):
            return False
        try:
            self.stream = TestRunStream.start(
                identifier=self._confident_identifier(identifier),
                test_file=test_file,
                official=get_test_run_official(),
                conversational=conversational,
                on_started=_announce_streamed_test_run,
            )
        except Exception:
            return False
        return True

    def _confident_identifier(self, identifier: Optional[str]) -> str:
        """The identifier a run is sent to Confident AI with: the one given,
        or a name from when the run started. Only uploads use it; local
        results keep the identifier as given."""
        if identifier:
            return identifier
        if self.started_at is None:
            self.started_at = datetime.now()
        return default_test_run_identifier(self.started_at)

    def start_simulation_stream(self) -> bool:
        """Stream a conversation simulation into a run, so its turns show up
        live. Joins the run already open (e.g. under ``deepeval test run``),
        or starts one. Returns whether this call started it; a run started
        here is cancelled at exit unless an evaluation takes it over."""
        if not self.start_stream(conversational=True):
            return False
        self.stream.cancel_on_exit = True
        return True

    def stream_simulated_conversation(
        self, test_case_uuid: str, golden: Any, index: int
    ):
        if self.stream is None:
            return
        try:
            self.stream.conversation_simulating(test_case_uuid, golden, index)
        except Exception as e:
            logger.debug("Could not stream a simulated conversation: %s", e)

    def stream_simulated_turns(self, test_case_uuid: str, turns: List[Any]):
        if self.stream is None:
            return
        try:
            self.stream.conversation_turns(test_case_uuid, turns)
        except Exception as e:
            logger.debug("Could not stream simulated turns: %s", e)

    def continues_stream(self, test_cases: List[Any]) -> bool:
        """Whether these test cases were simulated into the open stream, so
        evaluating them continues that run instead of starting another."""
        if self.stream is None:
            return False
        return any(
            getattr(test_case, "_stream_uuid", None) in self.stream.simulated
            for test_case in test_cases
        )

    def wait_for_stream(self) -> Optional[str]:
        """The streamed run's id once Confident AI has created it, or None
        when this run is not being streamed."""
        if self.stream is None:
            return None
        return self.stream.wait_until_started()

    def attach_stream(self, test_run_id: str):
        """Join a stream another process started, as xdist workers do."""
        if self.stream is not None or not is_confident():
            return
        try:
            self.stream = TestRunStream.attach(test_run_id)
        except Exception:
            self.stream = None

    def close_stream(self):
        """Send what this process queued, without ending the run."""
        if self.stream is not None:
            self.stream.close()
            self.stream = None

    def cancel_stream(self):
        """End a run this process owns that stopped before wrapping up."""
        if self.stream is not None:
            self.stream.cancel()
            self.stream = None

    def end_interrupted_stream(self, error: BaseException):
        """End a run this process owns that ``error`` stopped before it
        finished, and say where its results so far are. An exception ends it
        as errored. Ctrl+C, SIGTERM and leaving an ``evals_iterator`` loop
        early raise base exceptions that are not ``Exception``, and cancel
        it."""
        stream, self.stream = self.stream, None
        if stream is not None:
            self._stop_with_progress(
                stream, errored=isinstance(error, Exception)
            )

    def _stop_with_progress(
        self, stream: TestRunStream, errored: bool = False
    ) -> Optional[Tuple[str, str]]:
        # Stopping sends what is still queued first, which can take a few
        # seconds; saying so keeps a Ctrl+C from cutting it short.
        if stream.test_run_id is not None:
            if errored:
                console.print(
                    "[yellow]Marking this test run as errored on Confident "
                    "AI...[/yellow] (press Ctrl+C to stop waiting)"
                )
            else:
                console.print(
                    "[yellow]Cancelling this test run on Confident AI..."
                    "[/yellow] (press Ctrl+C again to stop waiting)"
                )
        stopped = stream.fail() if errored else stream.cancel()
        if stopped is None:
            return None
        link, test_run_id = stopped
        if link:
            outcome = "marked as errored" if errored else "cancelled"
            console.print(
                f"[yellow]Test run {outcome}.[/yellow] Results so far on "
                f"[link={link}]{link}[/link]"
            )
        return link, test_run_id

    def start_streamed_test_case(
        self,
        api_test_case: Union[LLMApiTestCase, ConversationalApiTestCase],
        metrics: Optional[List[Any]] = None,
    ):
        if self.stream is None:
            return
        try:
            self.stream.test_case_started(api_test_case, metrics or [])
        except Exception as e:
            logger.debug("Could not stream a started test case: %s", e)

    def stream_metric(
        self,
        api_test_case: Union[LLMApiTestCase, ConversationalApiTestCase],
        metric: Any,
        metric_data: Optional[MetricData] = None,
    ):
        """Report one finished metric. Pass ``metric_data`` when the result
        came from the cache rather than from ``metric`` itself."""
        if self.stream is None:
            return
        try:
            self.stream.metric_completed(api_test_case, metric, metric_data)
        except Exception as e:
            logger.debug("Could not stream a metric result: %s", e)

    def configure_local_store(
        self,
        results_folder: Optional[str] = None,
        results_subfolder: Optional[str] = None,
    ):
        """Configure where `save_test_run_locally` writes the full TestRun JSON.

        Values set here take precedence over the `DEEPEVAL_RESULTS_FOLDER`
        env var. Intended to be called from `evaluate()` / `evals_iterator()`
        right before `wrap_up_test_run()`.
        """
        self.results_folder = results_folder
        self.results_subfolder = results_subfolder
        # The manager is a long-lived singleton, so a previous run's path
        # could linger and mislead the inspect prompt into offering a stale
        # file. Clear it whenever a new run configures its local store.
        self.last_saved_path = None
        self.last_saved_run_id = None

    def set_test_run(self, test_run: TestRun):
        self.test_run = test_run

    def create_test_run(
        self,
        identifier: Optional[str] = None,
        file_name: Optional[str] = None,
        disable_request: Optional[bool] = False,
    ):
        self.disable_request = disable_request
        if self.started_at is None:
            self.started_at = datetime.now()
        test_run = TestRun(
            identifier=identifier,
            testFile=file_name,
            testCases=[],
            metricsScores=[],
            hyperparameters=None,
            testPassed=None,
            testFailed=None,
        )
        self.set_test_run(test_run)

        if self.save_to_disk:
            self.save_test_run(self.temp_file_path)

    def get_test_run(self, identifier: Optional[str] = None):
        if self.test_run is None:
            self.create_test_run(identifier=identifier)

        if portalocker and self.save_to_disk:
            try:
                with portalocker.Lock(
                    self.temp_file_path,
                    mode="r",
                    flags=portalocker.LOCK_SH | portalocker.LOCK_NB,
                ) as file:
                    loaded = self.test_run.load(file)
                    # only overwrite if loading actually worked
                    self.test_run = loaded
            except (
                FileNotFoundError,
                json.JSONDecodeError,
                portalocker.exceptions.LockException,
            ) as e:
                print(
                    f"Warning: Could not load test run from disk: {e}",
                    file=sys.stderr,
                )

        return self.test_run

    def save_test_run(self, path: str, save_under_key: Optional[str] = None):
        if portalocker and self.save_to_disk:
            try:
                # ensure parent directory exists
                parent = os.path.dirname(path)
                if parent:
                    os.makedirs(parent, exist_ok=True)

                with portalocker.Lock(path, mode="w") as file:
                    if save_under_key:
                        try:
                            test_run_data = self.test_run.model_dump(
                                by_alias=True, exclude_none=True
                            )
                        except AttributeError:
                            # Pydantic version below 2.0
                            test_run_data = self.test_run.dict(
                                by_alias=True, exclude_none=True
                            )
                        wrapper_data = {save_under_key: test_run_data}
                        json.dump(wrapper_data, file, cls=TestRunEncoder)
                        file.flush()
                        os.fsync(file.fileno())
                    else:
                        self.test_run.save(file)
            except portalocker.exceptions.LockException:
                pass

    def save_final_test_run_link(self, link: str):
        if portalocker:
            try:
                with portalocker.Lock(
                    LATEST_TEST_RUN_FILE_PATH, mode="w"
                ) as file:
                    json.dump({LATEST_TEST_RUN_LINK_KEY: link}, file)
                    file.flush()
                    os.fsync(file.fileno())
            except portalocker.exceptions.LockException:
                pass

    def update_test_run(
        self,
        api_test_case: Union[LLMApiTestCase, ConversationalApiTestCase],
        test_case: Union[LLMTestCase, ConversationalTestCase],
    ):
        # A case with no metric data, classifications or trace has nothing to
        # add to the (uploadable) test run.
        if (
            api_test_case.metrics_data is not None
            and len(api_test_case.metrics_data) == 0
            and not api_test_case.classifications
            and getattr(api_test_case, "trace", None) is None
        ):
            return

        if portalocker and self.save_to_disk:
            try:
                with portalocker.Lock(
                    self.temp_file_path,
                    mode="r+",
                    flags=portalocker.LOCK_EX,
                ) as file:
                    file.seek(0)
                    self.test_run = self.test_run.load(file)

                    # Update the test run object
                    self.test_run.add_test_case(api_test_case)
                    self.test_run.set_dataset_properties(test_case)

                    # Save the updated test run back to the file
                    file.seek(0)
                    file.truncate()
                    self.test_run.save(file)
            except (
                FileNotFoundError,
                json.JSONDecodeError,
                portalocker.exceptions.LockException,
            ) as e:
                print(
                    f"Warning: Could not update test run on disk: {e}",
                    file=sys.stderr,
                )
                if self.test_run is None:
                    # guarantee a valid in-memory run so the update can proceed.
                    # never destroy in-memory state on I/O failure.
                    self.create_test_run()
                self.test_run.add_test_case(api_test_case)
                self.test_run.set_dataset_properties(test_case)
        else:
            if self.test_run is None:
                self.create_test_run()

            self.test_run.add_test_case(api_test_case)
            self.test_run.set_dataset_properties(test_case)

        if self.stream is not None:
            try:
                self.stream.test_case_completed(api_test_case)
            except Exception as e:
                logger.debug("Could not stream a completed test case: %s", e)

    def clear_test_run(self):
        self.test_run = None

    @staticmethod
    def _calculate_success_rate(pass_count: int, fail_count: int) -> str:
        """Calculate success rate percentage or return error message."""
        total = pass_count + fail_count
        if total > 0:
            return str(round((100 * pass_count) / total, 2))
        return "Cannot display metrics for component-level evals, please run 'deepeval view' to see results on Confident AI."

    @staticmethod
    def _get_metric_status(
        metric_data: Union[MetricData, Classification],
    ) -> str:
        """Get formatted status string for a metric or classification."""
        if metric_data.error:
            return "[red]ERRORED[/red]"
        elif metric_data.success is None:
            # No threshold or expected label: no pass/fail verdict
            return "[dim]NONE[/dim]"
        elif metric_data.success:
            return "[green]PASSED[/green]"
        return "[red]FAILED[/red]"

    @staticmethod
    def _format_metric_score(metric_data: MetricData) -> str:
        """Format metric score with evaluation details."""
        evaluation_model = metric_data.evaluation_model or "n/a"
        metric_score = (
            round(metric_data.score, 2)
            if metric_data.score is not None
            else None
        )

        return (
            f"{metric_score} "
            f"(threshold={metric_data.threshold}, "
            f"evaluation model={evaluation_model}, "
            f"reason={metric_data.reason}, "
            f"error={metric_data.error})"
        )

    @staticmethod
    def _should_skip_test_case(
        test_case, display: TestRunResultDisplay
    ) -> bool:
        """Determine if test case should be skipped based on display filter."""
        if (
            display == TestRunResultDisplay.PASSING
            and test_case.success is not True
        ):
            return True
        elif (
            display == TestRunResultDisplay.FAILING
            and test_case.success is not False
        ):
            return True
        return False

    @staticmethod
    def _count_metric_results(
        metrics_data: List[Union[MetricData, Classification]],
    ) -> tuple[int, int, int, int]:
        """Count passing and failing metrics and classifications, with flaky
        sub-counts.

        Flaky metrics are included in pass/fail, and additionally counted
        in the flaky sub-count of their verdict. Results without a verdict
        (success=None, e.g. no threshold or no expected label) are excluded
        from all counts.
        """
        pass_count = 0
        fail_count = 0
        flaky_pass_count = 0
        flaky_fail_count = 0
        for metric_data in metrics_data:
            if metric_data.success is None:
                continue
            flaky = getattr(metric_data, "flaky", False)
            if metric_data.success:
                pass_count += 1
                if flaky:
                    flaky_pass_count += 1
            else:
                fail_count += 1
                if flaky:
                    flaky_fail_count += 1
        return pass_count, fail_count, flaky_pass_count, flaky_fail_count

    @staticmethod
    def _classifier_verdicts(
        classifications: List[Classification],
    ) -> List[Classification]:
        """One classification per classifier: a classifier's labels share
        its verdict, so it counts once however many labels it assigned."""
        return list(
            {
                classification.name: classification
                for classification in classifications
            }.values()
        )

    @staticmethod
    def _format_verdict_counts(
        pass_count: int,
        fail_count: int,
        flaky_pass_count: int,
        flaky_fail_count: int,
    ) -> str:
        """Format pass/fail counts, each with its own flaky sub-count."""
        passed = f"passed={pass_count}"
        if flaky_pass_count > 0:
            passed += f" (flaky={flaky_pass_count})"
        failed = f"failed={fail_count}"
        if flaky_fail_count > 0:
            failed += f" (flaky={flaky_fail_count})"
        return f"{passed} | {failed}"

    def _add_test_case_header_row(
        self,
        table: Table,
        test_case_name: str,
        pass_count: int,
        fail_count: int,
        flaky_pass_count: int = 0,
        flaky_fail_count: int = 0,
    ):
        """Add test case header row with name and success rate."""
        success_rate = self._calculate_success_rate(pass_count, fail_count)
        rate_str = f"{success_rate}% | " + self._format_verdict_counts(
            pass_count, fail_count, flaky_pass_count, flaky_fail_count
        )
        table.add_row(
            test_case_name,
            *[""] * 3,
            rate_str,
        )

    def _add_metric_rows(self, table: Table, metrics_data: List[MetricData]):
        """Add metric detail rows to the table."""
        for metric_data in metrics_data:
            status = self._get_metric_status(metric_data)
            formatted_score = self._format_metric_score(metric_data)

            table.add_row(
                "",
                str(metric_data.name),
                formatted_score,
                status,
                "",
            )

    def _add_classification_rows(
        self, table: Table, classifications: List[Classification]
    ):
        """Add classification detail rows to the table."""
        for classification in classifications:
            evaluation_model = classification.evaluation_model or "n/a"
            table.add_row(
                "",
                str(classification.name),
                f"{classification.label} "
                f"(expected={classification.expected_label}, "
                f"evaluation model={evaluation_model}, "
                f"reason={classification.reason}, "
                f"error={classification.error})",
                self._get_metric_status(classification),
                "",
            )

    def _add_separator_row(self, table: Table):
        """Add empty separator row between test cases."""
        table.add_row(*[""] * len(table.columns))

    def display_results_table(
        self, test_run: TestRun, display: TestRunResultDisplay
    ):
        """Display test results in a formatted table."""

        table = Table(title="Test Results")
        column_config = dict(justify="left")
        column_names = [
            "Test case",
            "Metric",
            "Score",
            "Status",
            "Overall Success Rate",
        ]

        for name in column_names:
            table.add_column(name, **column_config)

        # Process regular test cases
        for index, test_case in enumerate(test_run.test_cases):
            if test_case.metrics_data is None or self._should_skip_test_case(
                test_case, display
            ):
                continue
            classifications = test_case.classifications or []
            pass_count, fail_count, flaky_pass_count, flaky_fail_count = (
                self._count_metric_results(
                    [
                        *test_case.metrics_data,
                        *self._classifier_verdicts(classifications),
                    ]
                )
            )
            self._add_test_case_header_row(
                table,
                test_case.name,
                pass_count,
                fail_count,
                flaky_pass_count,
                flaky_fail_count,
            )
            self._add_metric_rows(table, test_case.metrics_data)
            self._add_classification_rows(table, classifications)

            if index < len(test_run.test_cases) - 1:
                self._add_separator_row(table)

        # Process conversational test cases
        for index, conversational_test_case in enumerate(
            test_run.conversational_test_cases
        ):
            if self._should_skip_test_case(conversational_test_case, display):
                continue

            conversational_test_case_name = conversational_test_case.name

            if conversational_test_case.turns:
                turns_table = Table(
                    title=f"Conversation - {conversational_test_case_name}",
                    show_header=True,
                    header_style="bold",
                )
                turns_table.add_column("#", justify="right", width=3)
                turns_table.add_column("Role", justify="left", width=10)

                # subtract fixed widths + borders and padding.
                # ~20 as a safe buffer
                details_max_width = max(
                    48, min(120, console.width - 3 - 10 - 20)
                )
                turns_table.add_column(
                    "Details",
                    justify="left",
                    overflow="fold",
                    max_width=details_max_width,
                )

                # truncate when too long
                tools_max_width = min(60, max(24, console.width // 3))
                turns_table.add_column(
                    "Tools",
                    justify="left",
                    no_wrap=True,
                    overflow="ellipsis",
                    max_width=tools_max_width,
                )

                sorted_turns = sorted(
                    conversational_test_case.turns, key=lambda t: t.order
                )

                for t in sorted_turns:
                    tools = t.tools_called or []
                    tool_names = ", ".join(tc.name for tc in tools)

                    # omit order, role and tools since we show them in a separate columns.
                    details = format_turn(
                        t,
                        include_tools_in_header=False,
                        include_order_role_in_header=False,
                    )

                    turns_table.add_row(
                        str(t.order),
                        t.role,
                        details,
                        shorten(tool_names, len_short()),
                    )

                console.print(turns_table)
            else:
                console.print(
                    f"[dim]No turns recorded for {conversational_test_case_name}.[/dim]"
                )
            if conversational_test_case.metrics_data is not None:
                classifications = conversational_test_case.classifications or []
                pass_count, fail_count, flaky_pass_count, flaky_fail_count = (
                    self._count_metric_results(
                        [
                            *conversational_test_case.metrics_data,
                            *self._classifier_verdicts(classifications),
                        ]
                    )
                )
                self._add_test_case_header_row(
                    table,
                    conversational_test_case.name,
                    pass_count,
                    fail_count,
                    flaky_pass_count,
                    flaky_fail_count,
                )
                self._add_metric_rows(
                    table, conversational_test_case.metrics_data
                )
                self._add_classification_rows(table, classifications)

            if index < len(test_run.conversational_test_cases) - 1:
                self._add_separator_row(table)

            if index < len(test_run.test_cases) - 1:
                self._add_separator_row(table)

        table.add_row(
            "[bold red]Note: Use Confident AI with DeepEval to analyze failed test cases for more details[/bold red]",
            *[""] * (len(table.columns) - 1),
        )
        print(table)

    def post_test_run(self, test_run: TestRun) -> Optional[Tuple[str, str]]:
        if (
            len(test_run.test_cases) == 0
            and len(test_run.conversational_test_cases) == 0
        ):
            print("No test cases found, unable to upload to Confident AI.")
            return

        api = Api()

        is_conversational_run = len(test_run.conversational_test_cases) > 0
        all_test_cases_to_process = (
            test_run.conversational_test_cases
            if is_conversational_run
            else test_run.test_cases
        )

        custom_batch_size = os.getenv(CONFIDENT_TEST_CASE_BATCH_SIZE)
        if custom_batch_size and custom_batch_size.isdigit():
            BATCH_SIZE = int(custom_batch_size)
        else:
            BATCH_SIZE = 20 if is_conversational_run else 40

        initial_batch = all_test_cases_to_process[:BATCH_SIZE]
        remaining_test_cases_to_process = all_test_cases_to_process[BATCH_SIZE:]

        if len(remaining_test_cases_to_process) > 0:
            console.print(
                "Sending a large test run to Confident, this might take a bit longer than usual..."
            )

        ####################
        ### POST REQUEST ###
        ####################
        if is_conversational_run:
            test_run.conversational_test_cases = initial_batch
        else:
            test_run.test_cases = initial_batch

        try:
            test_run.prompts = None
            body = test_run.model_dump(
                by_alias=True,
                exclude_none=True,
                exclude=UPLOAD_EXCLUDED_TEST_CASE_FIELDS,
            )
        except AttributeError:
            # Pydantic version below 2.0
            body = test_run.dict(
                by_alias=True,
                exclude_none=True,
                exclude=UPLOAD_EXCLUDED_TEST_CASE_FIELDS,
            )

        json_str = json.dumps(body, cls=TestRunEncoder)
        body = json.loads(json_str)
        body["identifier"] = self._confident_identifier(body.get("identifier"))

        data, link = api.send_request(
            method=HttpMethods.POST,
            endpoint=Endpoints.TEST_RUN_ENDPOINT,
            body=body,
        )

        if not isinstance(data, dict) or "id" not in data:
            # try to show helpful details
            detail = None
            if isinstance(data, dict):
                detail = (
                    data.get("detail")
                    or data.get("message")
                    or data.get("error")
                )
            # fall back to repr for visibility
            raise RuntimeError(
                f"Confident API response missing 'id'. "
                f"detail={detail!r} raw={type(data).__name__}:{repr(data)[:500]}"
            )

        res = TestRunHttpResponse(
            id=data["id"],
        )

        ################################################
        ### Send the remaining test cases in batches ###
        ################################################
        total_remaining = len(remaining_test_cases_to_process)
        num_remaining_batches = (
            (total_remaining + BATCH_SIZE - 1) // BATCH_SIZE
            if total_remaining > 0
            else 0
        )

        for i in range(num_remaining_batches):
            start_index = i * BATCH_SIZE
            batch = remaining_test_cases_to_process[
                start_index : start_index + BATCH_SIZE
            ]

            if len(batch) == 0:
                break  # Should not happen with correct num_remaining_batches, but as a safeguard

            # Create RemainingTestRun with the correct list populated
            if is_conversational_run:
                remaining_test_run = RemainingTestRun(
                    testRunId=res.id,
                    testCases=[],  # This will be empty
                    conversationalTestCases=batch,
                )
            else:
                remaining_test_run = RemainingTestRun(
                    testRunId=res.id,
                    testCases=batch,
                    conversationalTestCases=[],  # This will be empty
                )

            body = None
            try:
                body = remaining_test_run.model_dump(
                    by_alias=True,
                    exclude_none=True,
                    exclude=UPLOAD_EXCLUDED_TEST_CASE_FIELDS,
                )
            except AttributeError:
                # Pydantic version below 2.0
                body = remaining_test_run.dict(
                    by_alias=True,
                    exclude_none=True,
                    exclude=UPLOAD_EXCLUDED_TEST_CASE_FIELDS,
                )

            try:
                _, _ = api.send_request(
                    method=HttpMethods.PUT,
                    endpoint=Endpoints.TEST_RUN_ENDPOINT,
                    body=body,
                )
            except Exception as e:
                message = f"Unexpected error when sending some test cases. Incomplete test run available at {link}"
                raise Exception(message) from e

        self._announce_uploaded_test_run(link)
        open_browser(link)
        return link, res.id

    def _announce_uploaded_test_run(self, link: str):
        """A streamed run's page was already opened when it started, so only
        the old upload opens the browser here."""
        console.print(
            "[rgb(5,245,141)]✓[/rgb(5,245,141)] Done 🎉! View results on "
            f"[link={link}]{link}[/link]"
        )
        self.save_final_test_run_link(link)

    def _finish_stream(self, test_run: TestRun) -> Optional[Tuple[str, str]]:
        """End the streamed run: cancelled if the run was interrupted,
        completed otherwise. Returns None when the run must be uploaded the
        old way instead."""
        stream, self.stream = self.stream, None
        if stream is None:
            return None

        if self.interrupted:
            cancelled = self._stop_with_progress(stream)
            if cancelled is None:
                return None
            link, test_run_id = cancelled
            if link:
                self.save_final_test_run_link(link)
            return link, test_run_id

        summary = test_run.model_dump(
            by_alias=True,
            exclude_none=True,
            exclude={"test_cases", "conversational_test_cases", "prompts"},
        )
        summary["identifier"] = self._confident_identifier(test_run.identifier)
        completed = stream.complete(
            summary,
            [*test_run.test_cases, *test_run.conversational_test_cases],
        )
        if completed is None:
            stream.cancel()
            return None
        link, test_run_id = completed
        self._announce_uploaded_test_run(link)
        return link, test_run_id

    def save_test_run_locally(self):
        """Persist the current TestRun to disk.

        `DEEPEVAL_LOCAL_STORE=json` (default):
            Always writes a rolling snapshot to `.deepeval/.latest_run_full.json`.
            Additionally writes a timestamped `test_run_<YYYYMMDD_HHMMSS>.json`
            to `results_folder` (or `DEEPEVAL_RESULTS_FOLDER`) when set.

        `DEEPEVAL_LOCAL_STORE=sqlite`:
            Inserts the run (test cases, traces, spans, metrics) into
            `deepeval.db` under `results_folder` / `DEEPEVAL_RESULTS_FOLDER`,
            falling back to the hidden cache dir. No JSON files are written.
        """
        if self.test_run is None:
            return

        from deepeval.evaluate.local_store import (
            LOCAL_STORE_SQLITE,
            resolve_local_store_mode,
            resolve_target_dir,
            write_rolling_test_run,
            write_test_run,
        )

        if resolve_local_store_mode() == LOCAL_STORE_SQLITE:
            self._save_test_run_to_sqlite()
            return

        rolling_path = write_rolling_test_run(self.test_run)
        if rolling_path is not None:
            self.last_saved_path = rolling_path

        target_dir = resolve_target_dir(
            results_folder=self.results_folder,
            results_subfolder=self.results_subfolder,
        )
        if target_dir is None:
            return

        if target_dir.exists() and target_dir.is_file():
            print(
                f"❌ Error: results_folder={target_dir} already exists and is a file.\n"
                "Detailed results won't be saved. Please specify a folder or an available path."
            )
            return

        try:
            path = write_test_run(target_dir, self.test_run)
            self.last_saved_path = path
            print(f"Test run saved at {path}")
        except Exception as e:
            print(
                f"Warning: failed to save test run to {target_dir}: {e}",
                file=sys.stderr,
            )

    def _save_test_run_to_sqlite(self):
        """SQLite branch of `save_test_run_locally`.

        Any storage failure (read-only FS, locked DB on Windows, network
        mount refusing locks, schema from a newer deepeval, ...) is reported
        as a warning: the evaluation already finished and its results were
        printed, so persistence must never turn into an exception.
        """
        if is_read_only_env():
            return

        from deepeval import sqlite_store

        db_path = sqlite_store.resolve_db_path(
            results_folder=self.results_folder,
            results_subfolder=self.results_subfolder,
        )
        try:
            run_id = sqlite_store.write_test_run(self.test_run, db_path)
        except Exception as e:
            print(
                f"Warning: failed to save test run to {db_path}: {e}",
                file=sys.stderr,
            )
            return

        self.last_saved_path = db_path
        self.last_saved_run_id = run_id
        print(f"Test run saved to {db_path} (run id {run_id})")

    def _record_confident_test_run_id(
        self, confident_test_run_id: Optional[str]
    ) -> None:
        """SQLite mode only: stamp the row written by `save_test_run_locally`
        with the id Confident AI assigned, so local and cloud runs can be
        matched later. Never raises; the upload already succeeded."""
        if not confident_test_run_id or self.last_saved_run_id is None:
            return
        if self.last_saved_path is None:
            return
        try:
            from deepeval import sqlite_store

            sqlite_store.set_confident_test_run_id(
                self.last_saved_path,
                self.last_saved_run_id,
                confident_test_run_id,
            )
        except Exception as e:
            print(
                f"Warning: could not record Confident AI test run id in "
                f"{self.last_saved_path}: {e}",
                file=sys.stderr,
            )

    def wrap_up_test_run(
        self,
        runDuration: float,
        display_table: bool = True,
        display: Optional[TestRunResultDisplay] = TestRunResultDisplay.ALL,
    ) -> Optional[Tuple[str, str]]:
        test_run = self.get_test_run()
        if test_run is None:
            print("Test Run is empty, please try again.")
            delete_file_if_exists(self.temp_file_path)
            self.cancel_stream()
            return
        elif (
            len(test_run.test_cases) == 0
            and len(test_run.conversational_test_cases) == 0
        ):
            print("No test cases found, please try again.")
            delete_file_if_exists(self.temp_file_path)
            self.cancel_stream()
            return

        # Mark the run as the official if requested via the `--official` CLI flag or `evaluate(official=True)`.
        # Set here, in the main process right before upload, so it rides along in the test run
        # creation payload (and survives any xdist worker disk round-trips).
        if get_test_run_official():
            test_run.official = True

        # Don't block the post when all metrics errored — the spans still
        # carry the underlying error info (populated by ``Observer.__exit__``)
        # which the dashboard can render. Just warn so it's not mistaken
        # for a successful run.
        valid_scores = test_run.construct_metrics_scores()
        if valid_scores == 0 and test_run.has_metrics_data():
            console.print(
                "\n[bold yellow]⚠ WARNING:[/bold yellow] All metrics errored "
                "across every test case — no metric scores were recorded. "
                "Posting the run anyway so you can inspect the trace + span "
                "errors on the Confident AI dashboard.\n"
            )
        test_run.run_duration = runDuration
        test_run.calculate_test_passes_and_fails()
        test_run.sort_test_cases()

        if global_test_run_cache_manager.disable_write_cache is None:
            global_test_run_cache_manager.disable_write_cache = not bool(
                get_is_running_deepeval()
            )
        global_test_run_cache_manager.wrap_up_cached_test_run()

        if display_table:
            self.display_results_table(test_run, display)

        if test_run.hyperparameters is None:
            console.print(
                "\n[bold yellow]⚠ WARNING:[/bold yellow] No hyperparameters logged.\n"
                "» [bold blue][link=https://deepeval.com/docs/evaluation-prompts]Log hyperparameters[/link][/bold blue] to attribute prompts and models to your test runs.\n\n"
                + "=" * 80
            )
        else:
            if not test_run.prompts:
                console.print(
                    "\n[bold yellow]⚠ WARNING:[/bold yellow] No prompts logged.\n"
                    "» [bold blue][link=https://deepeval.com/docs/evaluation-prompts]Log prompts[/link][/bold blue] to evaluate and optimize your prompt templates and models.\n\n"
                    + "=" * 80
                )
            else:
                console.print("\n[bold green]✓ Prompts Logged[/bold green]\n")
                self._render_prompts_panels(prompts=test_run.prompts)

        self.save_test_run_locally()
        delete_file_if_exists(self.temp_file_path)
        confident_enabled = is_confident()
        if confident_enabled and self.disable_request is False:
            streamed = self._finish_stream(test_run)
            if streamed is not None:
                link, confident_test_run_id = streamed
            else:
                link, confident_test_run_id = self.post_test_run(test_run)
            self._record_confident_test_run_id(confident_test_run_id)
            return link, confident_test_run_id
        else:
            self.cancel_stream()
            self.save_test_run(
                LATEST_TEST_RUN_FILE_PATH,
                save_under_key=LATEST_TEST_RUN_DATA_KEY,
            )
            token_cost = (
                f"{test_run.evaluation_cost} USD"
                if test_run.evaluation_cost
                else "None"
            )
            judged_tests = test_run.test_passed + test_run.test_failed
            # Test cases with no verdict (e.g. classifiers without expected
            # labels) count toward neither, so there may be nothing to rate.
            pass_rate = (
                f"{round((test_run.test_passed / judged_tests) * 100, 2)}%"
                if judged_tests
                else "N/A"
            )
            capture_login_prompt_shown(LoginPromptSurface.POST_EVAL)
            console.print(
                f"\n\n[rgb(5,245,141)]✓[/rgb(5,245,141)] Evaluation completed 🎉! (time taken: {round(runDuration, 2)}s | token cost: {token_cost})\n"
                f"» Test Results ({judged_tests} total tests):\n",
                f"  » Pass Rate: {pass_rate} | Passed: [bold green]{test_run.test_passed}[/bold green] | Failed: [bold red]{test_run.test_failed}[/bold red]\n\n",
                "=" * 80,
                "\n\n» Want to share evals with your team, or a place for your test cases to live? ❤️ 🏡\n"
                "  » Run [bold]'deepeval view'[/bold] to analyze and save testing results on [rgb(106,0,255)]Confident AI[/rgb(106,0,255)].\n\n",
            )

    def get_latest_test_run_data(self) -> Optional[TestRun]:
        try:
            if os.path.exists(LATEST_TEST_RUN_FILE_PATH):
                with open(LATEST_TEST_RUN_FILE_PATH, "r") as file:
                    data = json.load(file)
                    return TestRun.model_validate(
                        data[LATEST_TEST_RUN_DATA_KEY]
                    )
        except (FileNotFoundError, json.JSONDecodeError, Exception):
            pass
        return None

    def get_latest_test_run_link(self) -> Optional[str]:
        try:
            if os.path.exists(LATEST_TEST_RUN_FILE_PATH):
                with open(LATEST_TEST_RUN_FILE_PATH, "r") as file:
                    data = json.load(file)
                    return data[LATEST_TEST_RUN_LINK_KEY]
        except (FileNotFoundError, json.JSONDecodeError, Exception):
            pass
        return None

    def _render_prompts_panels(self, prompts: List[PromptData]) -> None:

        def format_string(
            v, default="[dim]None[/dim]", color: Optional[str] = None
        ):
            formatted_string = str(v) if v not in (None, "", []) else default
            return (
                f"{formatted_string}"
                if color is None or v in (None, "", [])
                else f"[{color}]{formatted_string}[/]"
            )

        panels = []
        for prompt in prompts:
            lines = []
            p_type = (
                "messages"
                if prompt.messages_template
                else ("text" if prompt.text_template else "—")
            )
            if p_type:
                lines.append(f"type: {format_string(p_type, color='blue')}")
            if prompt.output_type:
                lines.append(
                    f"output_type: {format_string(prompt.output_type, color='blue')}"
                )
            if prompt.interpolation_type:
                lines.append(
                    f"interpolation_type: {format_string(prompt.interpolation_type, color='blue')}"
                )
            if prompt.model_settings:
                ms = prompt.model_settings
                settings_lines = [
                    "Model Settings:",
                    f"  – provider: {format_string(ms.provider, color='green')}",
                    f"  – name: {format_string(ms.name, color='green')}",
                    f"  – temperature: {format_string(ms.temperature, color='green')}",
                    f"  – max_tokens: {format_string(ms.max_tokens, color='green')}",
                    f"  – top_p: {format_string(ms.top_p, color='green')}",
                    f"  – frequency_penalty: {format_string(ms.frequency_penalty, color='green')}",
                    f"  – presence_penalty: {format_string(ms.presence_penalty, color='green')}",
                    f"  – stop_sequence: {format_string(ms.stop_sequence, color='green')}",
                    f"  – reasoning_effort: {format_string(ms.reasoning_effort, color='green')}",
                    f"  – verbosity: {format_string(ms.verbosity, color='green')}",
                ]
                lines.append("")
                lines.extend(settings_lines)
            title = f"{format_string(prompt.alias)}"
            if prompt.hash:
                title += f" ({prompt.hash})"
            body = "\n".join(lines)
            panel = Panel(
                body,
                title=title,
                title_align="left",
                expand=False,
                padding=(1, 6, 1, 2),
            )
            panels.append(panel)

        if panels:
            console.print(Columns(panels, equal=False, expand=False))


global_test_run_manager = TestRunManager()
