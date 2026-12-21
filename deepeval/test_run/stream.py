"""Stream a test run to Confident AI while it runs.

The run is created on Confident AI when evaluation starts. Each test case is
sent when it starts, each metric when it finishes, and each test case again
with its full results when it completes, so the run's page fills in live. When
the run ends it is completed, or cancelled, from what was streamed.

Streaming never blocks evaluation and never decides whether results reach
Confident AI: whenever a stream cannot finish a run, the caller uploads the
whole run at the end, as it would without streaming.
"""

import atexit
import json
import logging
import queue
import threading
import time
import uuid
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

import requests

from deepeval.confident.api import Api, Endpoints, HttpMethods
from deepeval.confident.types import ConfidentApiError
from deepeval.test_run.api import (
    ConversationalApiTestCase,
    LLMApiTestCase,
    MetricData,
)

logger = logging.getLogger(__name__)

TEST_RUN_STREAM_ID_ENV_VAR = "DEEPEVAL_TEST_RUN_STREAM_ID"

HEARTBEAT_INTERVAL_SECONDS = 30.0
BATCH_WINDOW_SECONDS = 0.5
MAX_EVENTS_PER_REQUEST = 25
REQUEST_TIMEOUT_SECONDS = 30.0
START_TIMEOUT_SECONDS = 10.0
CANCEL_TIMEOUT_SECONDS = 3.0
COMPLETE_TIMEOUT_SECONDS = 300.0
FLUSH_TIMEOUT_SECONDS = 60.0
CANCEL_FLUSH_TIMEOUT_SECONDS = 3.0
STOP_TIMEOUT_SECONDS = 1.0
MAX_SEND_ATTEMPTS = 3
MAX_CONSECUTIVE_REJECTIONS = 3
MAX_REPAIR_ROUNDS = 2

ApiTestCase = Union[LLMApiTestCase, ConversationalApiTestCase]


class TestRunStreamEventType(str, Enum):
    TEST_CASE_STARTED = "TEST_CASE_STARTED"
    CONVERSATIONAL_TEST_CASE_STARTED = "CONVERSATIONAL_TEST_CASE_STARTED"
    CONVERSATIONAL_TEST_CASE_TURNS = "CONVERSATIONAL_TEST_CASE_TURNS"
    METRIC_COMPLETED = "METRIC_COMPLETED"
    TEST_CASE_COMPLETED = "TEST_CASE_COMPLETED"
    CONVERSATIONAL_TEST_CASE_COMPLETED = "CONVERSATIONAL_TEST_CASE_COMPLETED"


# What Confident AI shows for a test case before it has results.
STARTED_TEST_CASE_FIELDS = {
    "name",
    "input",
    "actual_output",
    "expected_output",
    "context",
    "retrieval_context",
    "tools_called",
    "expected_tools",
    "input_token_count",
    "output_token_count",
    "token_cost",
    "tags",
    "flaky",
    "metadata",
}
STARTED_CONVERSATIONAL_TEST_CASE_FIELDS = {
    "name",
    "scenario",
    "expected_outcome",
    "user_description",
    "expected_tools",
    "context",
    "turns",
    "tags",
    "flaky",
    "metadata",
}
# Server-assigned, or only meaningful on this machine.
COMPLETED_TEST_CASE_EXCLUDED_FIELDS = {"order", "stream_uuid"}


class _Flush:
    def __init__(self):
        self.done = threading.Event()


_STOP = object()

QueuedEvent = Union[Dict[str, Any], Callable[[], Dict[str, Any]]]


def _to_json(payload: Any) -> Any:
    from deepeval.test_run.test_run import TestRunEncoder

    return json.loads(json.dumps(payload, cls=TestRunEncoder))


def _is_expectation_evaluator(metric: Any) -> bool:
    from deepeval.evaluate.expectations import _ExpectationEvaluator

    return isinstance(metric, _ExpectationEvaluator)


def _completed_event(api_test_case: ApiTestCase) -> Dict[str, Any]:
    payload = _to_json(
        api_test_case.model_dump(
            by_alias=True,
            exclude_none=True,
            exclude=COMPLETED_TEST_CASE_EXCLUDED_FIELDS,
        )
    )
    if isinstance(api_test_case, ConversationalApiTestCase):
        return {
            "type": TestRunStreamEventType.CONVERSATIONAL_TEST_CASE_COMPLETED.value,
            "testCaseUuid": api_test_case.stream_uuid,
            "conversationalTestCase": payload,
        }
    return {
        "type": TestRunStreamEventType.TEST_CASE_COMPLETED.value,
        "testCaseUuid": api_test_case.stream_uuid,
        "testCase": payload,
    }


class TestRunStream:
    """One test run streamed to Confident AI by this process.

    A background thread sends what the evaluation reports, in order, batched
    over a short window, plus a heartbeat while nothing else is sent, so
    Confident AI can tell a run that is still going from one whose process
    died. Calls from the evaluation only enqueue.
    """

    def __init__(self, api: Api, test_run_id: Optional[str]):
        self.test_run_id = test_run_id
        self.link: Optional[str] = None
        self._api = api
        self._queue: "queue.Queue[Any]" = queue.Queue()
        self._ready = threading.Event()
        self._rejections = 0
        self._metric_uuids: Dict[str, Dict[int, str]] = {}
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._on_started: Optional[Callable[[str], None]] = None
        # Test cases a simulator streamed into this run before evaluation.
        self.simulated: Set[str] = set()
        self._claimed_simulations: Set[str] = set()
        # A run a simulator started is cancelled at exit unless an
        # evaluation took it over, so it doesn't stay in progress.
        self.cancel_on_exit = False

    @classmethod
    def start(
        cls,
        identifier: Optional[str] = None,
        test_file: Optional[str] = None,
        official: bool = False,
        conversational: Optional[bool] = None,
        on_started: Optional[Callable[[str], None]] = None,
    ) -> "TestRunStream":
        """Create the run on Confident AI in the background. ``on_started``
        is called with the run's link as soon as it exists, from the
        background thread, without holding up evaluation."""
        stream = cls(Api(), None)
        stream._on_started = on_started
        body = {
            "identifier": identifier,
            "testFile": test_file,
            "official": official,
            "conversational": conversational,
        }
        stream._launch({k: v for k, v in body.items() if v is not None})
        return stream

    @classmethod
    def attach(cls, test_run_id: str) -> "TestRunStream":
        stream = cls(Api(), test_run_id)
        stream._launch(None)
        return stream

    @property
    def active(self) -> bool:
        return (
            self.test_run_id is not None
            and self._rejections < MAX_CONSECUTIVE_REJECTIONS
        )

    def wait_until_started(
        self, timeout: float = START_TIMEOUT_SECONDS
    ) -> Optional[str]:
        self._ready.wait(timeout)
        return self.test_run_id

    def test_case_started(
        self, api_test_case: ApiTestCase, metrics: List[Any]
    ) -> None:
        if self._ready.is_set() and not self.active:
            return
        metric_uuids: Dict[int, str] = {}
        placeholders = []
        for metric in metrics:
            if _is_expectation_evaluator(metric):
                continue
            metric_uuid = str(uuid.uuid4())
            metric_uuids[id(metric)] = metric_uuid
            placeholders.append(
                {
                    "metricUuid": metric_uuid,
                    "name": metric.__name__,
                    "threshold": getattr(metric, "threshold", None),
                    "strictMode": bool(getattr(metric, "strict_mode", False)),
                    "flaky": bool(getattr(metric, "flaky", False)),
                }
            )
        with self._lock:
            # Only the first evaluation continues the simulator's row.
            # Repeats need their own row even after the first one finishes.
            if api_test_case.stream_uuid is not None:
                if api_test_case.stream_uuid in self._claimed_simulations:
                    api_test_case.stream_uuid = None
                else:
                    self._claimed_simulations.add(api_test_case.stream_uuid)
            test_case_uuid = self._ensure_uuid(api_test_case)
            self._metric_uuids[test_case_uuid] = metric_uuids

        if isinstance(api_test_case, ConversationalApiTestCase):
            event = {
                "type": TestRunStreamEventType.CONVERSATIONAL_TEST_CASE_STARTED.value,
                "testCaseUuid": test_case_uuid,
                "conversationalTestCase": _to_json(
                    api_test_case.model_dump(
                        by_alias=True,
                        exclude_none=True,
                        include=STARTED_CONVERSATIONAL_TEST_CASE_FIELDS,
                    )
                ),
                "metrics": placeholders,
            }
        else:
            event = {
                "type": TestRunStreamEventType.TEST_CASE_STARTED.value,
                "testCaseUuid": test_case_uuid,
                "testCase": _to_json(
                    api_test_case.model_dump(
                        by_alias=True,
                        exclude_none=True,
                        include=STARTED_TEST_CASE_FIELDS,
                    )
                ),
                "metrics": placeholders,
            }
        self._queue.put(event)

    def metric_completed(
        self,
        api_test_case: ApiTestCase,
        metric: Any,
        metric_data: Optional[MetricData] = None,
    ) -> None:
        test_case_uuid = api_test_case.stream_uuid
        if test_case_uuid is None or getattr(metric, "skipped", False):
            return
        with self._lock:
            metric_uuid = self._metric_uuids.get(test_case_uuid, {}).get(
                id(metric)
            )
        if metric_uuid is None:
            return

        if metric_data is None:
            from deepeval.evaluate.utils import create_metric_data

            metric_data = create_metric_data(metric)
        self._queue.put(
            {
                "type": TestRunStreamEventType.METRIC_COMPLETED.value,
                "testCaseUuid": test_case_uuid,
                "metricUuid": metric_uuid,
                "metricData": _to_json(
                    metric_data.model_dump(
                        by_alias=True,
                        exclude_none=True,
                        exclude={"expectations_data"},
                    )
                ),
            }
        )

    def conversation_simulating(
        self, test_case_uuid: str, golden: Any, index: int
    ) -> None:
        """A simulator started a conversation: show its row, marked as
        generating, before any metric exists for it."""
        if self._ready.is_set() and not self.active:
            return
        with self._lock:
            self.simulated.add(test_case_uuid)

        from deepeval.test_case.api import create_api_turn

        conversation = {
            "name": golden.name or f"conversational_test_case_{index}",
            "scenario": golden.scenario,
            "expectedOutcome": golden.expected_outcome,
            "userDescription": golden.user_description,
            "context": golden.context,
            "expectedTools": golden.expected_tools,
            "metadata": golden.additional_metadata,
            "turns": [
                create_api_turn(turn, i).model_dump(
                    by_alias=True, exclude_none=True
                )
                for i, turn in enumerate(golden.turns or [])
            ],
        }
        self._queue.put(
            {
                "type": TestRunStreamEventType.CONVERSATIONAL_TEST_CASE_STARTED.value,
                "testCaseUuid": test_case_uuid,
                "conversationalTestCase": _to_json(
                    {k: v for k, v in conversation.items() if v is not None}
                ),
                "metrics": [],
                "simulating": True,
            }
        )

    def conversation_turns(self, test_case_uuid: str, turns: List[Any]) -> None:
        """The conversation so far, sent after every simulated turn."""
        if self._ready.is_set() and not self.active:
            return

        from deepeval.test_case.api import create_api_turn

        self._queue.put(
            {
                "type": TestRunStreamEventType.CONVERSATIONAL_TEST_CASE_TURNS.value,
                "testCaseUuid": test_case_uuid,
                "turns": _to_json(
                    [
                        create_api_turn(turn, i).model_dump(
                            by_alias=True, exclude_none=True
                        )
                        for i, turn in enumerate(turns)
                    ]
                ),
            }
        )

    def test_case_completed(self, api_test_case: ApiTestCase) -> None:
        if self._ready.is_set() and not self.active:
            return
        test_case_uuid = self._ensure_uuid(api_test_case)
        with self._lock:
            self._metric_uuids.pop(test_case_uuid, None)
        self._queue.put(lambda: _completed_event(api_test_case))

    def flush(self, timeout: float = FLUSH_TIMEOUT_SECONDS) -> bool:
        if self._thread is None or not self._thread.is_alive():
            return True
        marker = _Flush()
        self._queue.put(marker)
        return marker.done.wait(timeout)

    def close(self, timeout: float = FLUSH_TIMEOUT_SECONDS) -> None:
        """Send what is queued and stop the background thread, without
        ending the run. Workers close; the process that owns the run
        completes or cancels it."""
        if self._thread is None or not self._thread.is_alive():
            return
        self.flush(timeout)
        self._queue.put(_STOP)
        self._thread.join(STOP_TIMEOUT_SECONDS)

    def cancel(self) -> Optional[Tuple[Optional[str], str]]:
        """End the run as cancelled, keeping what was streamed. Returns the
        run's link and id once Confident AI has the request, or None when it
        never got it."""
        return self._stop_early(Endpoints.TEST_RUN_STREAM_CANCEL_ENDPOINT)

    def fail(self) -> Optional[Tuple[Optional[str], str]]:
        """End the run as errored, keeping what was streamed. Returns what
        ``cancel`` does."""
        return self._stop_early(Endpoints.TEST_RUN_STREAM_FAIL_ENDPOINT)

    def _stop_early(
        self, endpoint: Endpoints
    ) -> Optional[Tuple[Optional[str], str]]:
        """Saving a stopped run's test cases can outlast the timeout. A read
        timeout means the request arrived, and Confident AI finishes it
        whether or not this process waits, so it counts as stopped.

        A run still being created is waited for first; otherwise it would
        have no id to stop and would be created after this returned."""
        self.cancel_on_exit = False
        self._ready.wait(START_TIMEOUT_SECONDS)
        self.close(CANCEL_FLUSH_TIMEOUT_SECONDS)
        if self.test_run_id is None:
            return None
        try:
            _, link = self._api.send_request(
                method=HttpMethods.POST,
                endpoint=endpoint,
                body={},
                url_params={"testRunId": self.test_run_id},
                timeout=CANCEL_TIMEOUT_SECONDS,
            )
        except requests.exceptions.ReadTimeout:
            return self.link, self.test_run_id
        except Exception as e:
            logger.debug("Could not stop streamed test run: %s", e)
            return None
        return link or self.link, self.test_run_id

    def cancel_in_background(self) -> None:
        threading.Thread(
            target=self.cancel,
            daemon=True,
            name="deepeval-test-run-stream-cancel",
        ).start()

    def complete(
        self, summary: Dict[str, Any], api_test_cases: List[ApiTestCase]
    ) -> Optional[Tuple[Optional[str], str]]:
        """End the run as completed. ``summary`` is the run's upload body
        without its test cases. Test cases Confident AI is missing are sent
        again before completing. Returns the run's link and id, or None when
        the run must be uploaded the old way."""
        self.cancel_on_exit = False
        self.close()
        if not self.active:
            return None

        unsent = [case for case in api_test_cases if case.stream_uuid is None]
        for api_test_case in unsent:
            self._ensure_uuid(api_test_case)
        by_uuid = {case.stream_uuid: case for case in api_test_cases}
        # Separate workers may have claimed the same row. Fall back to the
        # full upload rather than completing a run with fewer results.
        if len(by_uuid) != len(api_test_cases):
            return None
        body = {**_to_json(summary), "testCaseUuids": list(by_uuid)}

        try:
            self._send_completed_now(unsent)
            for _ in range(MAX_REPAIR_ROUNDS + 1):
                data, link = self._api.send_request(
                    method=HttpMethods.POST,
                    endpoint=Endpoints.TEST_RUN_STREAM_COMPLETE_ENDPOINT,
                    body=body,
                    url_params={"testRunId": self.test_run_id},
                    timeout=COMPLETE_TIMEOUT_SECONDS,
                )
                missing = (data or {}).get("missingTestCaseUuids") or []
                if not missing:
                    return link or self.link, self.test_run_id
                self._send_completed_now(
                    [by_uuid[u] for u in missing if u in by_uuid]
                )
        except Exception as e:
            logger.debug("Could not complete streamed test run: %s", e)
        return None

    def _ensure_uuid(self, api_test_case: ApiTestCase) -> str:
        if api_test_case.stream_uuid is None:
            api_test_case.stream_uuid = str(uuid.uuid4())
        return api_test_case.stream_uuid

    def _launch(self, start_body: Optional[Dict[str, Any]]) -> None:
        self._thread = threading.Thread(
            target=self._run,
            args=(start_body,),
            daemon=True,
            name="deepeval-test-run-stream",
        )
        self._thread.start()
        atexit.register(self._at_exit)

    def _at_exit(self) -> None:
        if self.cancel_on_exit:
            self.cancel()
        else:
            self.close(CANCEL_FLUSH_TIMEOUT_SECONDS)

    def _run(self, start_body: Optional[Dict[str, Any]]) -> None:
        if start_body is not None:
            self._start(start_body)
        self._ready.set()

        last_sent = time.monotonic()
        while True:
            wait = HEARTBEAT_INTERVAL_SECONDS - (time.monotonic() - last_sent)
            try:
                first = self._queue.get(timeout=max(wait, 0.0))
            except queue.Empty:
                if self.active:
                    self._post_events([])
                last_sent = time.monotonic()
                continue

            events, markers, stop = self._collect(first)
            if events and self.active:
                self._post_events(events)
                last_sent = time.monotonic()
            for marker in markers:
                marker.done.set()
            if stop:
                return

    def _start(self, body: Dict[str, Any]) -> None:
        try:
            data, link = self._api.send_request(
                method=HttpMethods.POST,
                endpoint=Endpoints.TEST_RUN_STREAM_ENDPOINT,
                body=body,
                timeout=START_TIMEOUT_SECONDS,
            )
        except Exception as e:
            logger.debug("Test run streaming unavailable: %s", e)
            return
        if isinstance(data, dict) and data.get("id"):
            self.test_run_id = data["id"]
            self.link = link
        if self.link and self._on_started is not None:
            try:
                self._on_started(self.link)
            except Exception as e:
                logger.debug("Could not announce the streamed test run: %s", e)

    def _collect(
        self, first: Any
    ) -> Tuple[List[Dict[str, Any]], List[_Flush], bool]:
        """Take the events queued over the batch window, stopping early at a
        flush or stop marker so everything queued before it is sent first."""
        events: List[Dict[str, Any]] = []
        markers: List[_Flush] = []
        deadline = time.monotonic() + BATCH_WINDOW_SECONDS
        item = first
        while True:
            if item is _STOP:
                return events, markers, True
            if isinstance(item, _Flush):
                markers.append(item)
                return events, markers, False
            event = self._materialize(item)
            if event is not None:
                events.append(event)
            if len(events) >= MAX_EVENTS_PER_REQUEST:
                return events, markers, False
            try:
                item = self._queue.get(
                    timeout=max(deadline - time.monotonic(), 0.0)
                )
            except queue.Empty:
                return events, markers, False

    def _materialize(self, item: QueuedEvent) -> Optional[Dict[str, Any]]:
        if not callable(item):
            return item
        try:
            return item()
        except Exception as e:
            logger.debug("Could not serialize a streamed test case: %s", e)
            return None

    def _post_events(self, events: List[Dict[str, Any]]) -> bool:
        for attempt in range(MAX_SEND_ATTEMPTS):
            try:
                self._api.send_request(
                    method=HttpMethods.POST,
                    endpoint=Endpoints.TEST_RUN_STREAM_EVENTS_ENDPOINT,
                    body={"events": events},
                    url_params={"testRunId": self.test_run_id},
                    timeout=REQUEST_TIMEOUT_SECONDS,
                )
                self._rejections = 0
                return True
            except ConfidentApiError as e:
                self._rejections += 1
                logger.debug("Confident AI rejected streamed events: %s", e)
                return False
            except Exception as e:
                logger.debug("Could not stream events: %s", e)
                if attempt < MAX_SEND_ATTEMPTS - 1:
                    time.sleep(2**attempt)
        return False

    def _send_completed_now(self, api_test_cases: List[ApiTestCase]) -> None:
        events = [_completed_event(case) for case in api_test_cases]
        for start in range(0, len(events), MAX_EVENTS_PER_REQUEST):
            self._post_events(events[start : start + MAX_EVENTS_PER_REQUEST])
