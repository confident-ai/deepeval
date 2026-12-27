"""A test run streamed to Confident AI: what is sent while it runs, how it is
completed or cancelled, and when the caller must upload the run the old way
instead."""

import asyncio
import threading
from datetime import datetime
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest
import requests

import deepeval.test_run.stream as stream_mod
import deepeval.test_run.test_run as tr_mod
from deepeval.confident.api import Endpoints
from deepeval.confident.types import ConfidentApiError
from deepeval.metrics import BaseMetric
from deepeval.metrics.indicator import measure_metrics_with_indicator
from deepeval.test_case import LLMTestCase
from deepeval.test_case.api import create_api_test_case
from deepeval.test_run.stream import TestRunStream, TestRunStreamEventType
from deepeval.test_run.test_run import (
    TestRun,
    TestRunManager,
    default_test_run_identifier,
)

RUN_ID = "streamed-run"
RUN_LINK = "https://app.confident-ai.com/project/p/test-runs/streamed-run"


class FakeApi:
    """Records every request and answers from per-endpoint handlers."""

    def __init__(self, handlers: Optional[Dict[Endpoints, Any]] = None):
        self.requests: List[Dict[str, Any]] = []
        self.handlers = handlers or {}
        self.lock = threading.Lock()

    def send_request(
        self,
        method,
        endpoint,
        body=None,
        params=None,
        url_params=None,
        timeout=None,
    ):
        with self.lock:
            self.requests.append(
                {"endpoint": endpoint, "body": body, "url_params": url_params}
            )
        handler = self.handlers.get(endpoint)
        if handler is not None:
            return handler(body)
        if endpoint == Endpoints.TEST_RUN_STREAM_ENDPOINT:
            return {"id": RUN_ID}, RUN_LINK
        if endpoint == Endpoints.TEST_RUN_STREAM_COMPLETE_ENDPOINT:
            return {"id": RUN_ID, "missingTestCaseUuids": []}, RUN_LINK
        return {"id": RUN_ID}, RUN_LINK

    def bodies(self, endpoint: Endpoints) -> List[Any]:
        with self.lock:
            return [
                r["body"] for r in self.requests if r["endpoint"] == endpoint
            ]

    def streamed_events(self) -> List[Dict[str, Any]]:
        return [
            event
            for body in self.bodies(Endpoints.TEST_RUN_STREAM_EVENTS_ENDPOINT)
            for event in body["events"]
        ]


class Relevancy(BaseMetric):
    threshold = 0.5

    @property
    def __name__(self):
        return "Relevancy"

    def measure(self, test_case, **kwargs):
        self.score = 0.9
        self.reason = "on topic"
        self.success = True
        return self.score

    async def a_measure(self, test_case, **kwargs):
        return self.measure(test_case)

    def is_successful(self):
        return bool(self.success)


@pytest.fixture
def fake_api(monkeypatch):
    api = FakeApi()
    monkeypatch.setattr(stream_mod, "Api", lambda: api)
    return api


def api_test_case(name: str = "case"):
    return create_api_test_case(
        LLMTestCase(input="question", actual_output="answer", name=name),
        index=0,
    )


def started_stream() -> TestRunStream:
    stream = TestRunStream.start(identifier="nightly")
    assert stream.wait_until_started() == RUN_ID
    return stream


def test_streams_each_step_of_a_test_case_in_order(fake_api):
    stream = started_stream()
    case = api_test_case()
    metric = Relevancy()

    stream.test_case_started(case, [metric])
    metric.measure(None)
    stream.metric_completed(case, metric)
    stream.test_case_completed(case)
    assert stream.flush()

    start_body = fake_api.bodies(Endpoints.TEST_RUN_STREAM_ENDPOINT)[0]
    assert start_body == {"identifier": "nightly", "official": False}

    started, metric_done, completed = fake_api.streamed_events()
    assert [started["type"], metric_done["type"], completed["type"]] == [
        TestRunStreamEventType.TEST_CASE_STARTED.value,
        TestRunStreamEventType.METRIC_COMPLETED.value,
        TestRunStreamEventType.TEST_CASE_COMPLETED.value,
    ]
    assert (
        started["testCaseUuid"]
        == metric_done["testCaseUuid"]
        == completed["testCaseUuid"]
        == case.stream_uuid
    )
    assert started["testCase"] == {
        "name": "case",
        "input": "question",
        "actualOutput": "answer",
        "flaky": False,
    }
    [placeholder] = started["metrics"]
    assert placeholder["name"] == "Relevancy"
    assert metric_done["metricUuid"] == placeholder["metricUuid"]
    assert metric_done["metricData"]["score"] == 0.9
    assert "order" not in completed["testCase"]
    assert "streamUuid" not in completed["testCase"]
    stream.close()


def test_repeated_evaluations_continue_the_simulated_row_only_once(fake_api):
    from deepeval.test_case import ConversationalTestCase, Turn

    simulated = ConversationalTestCase(
        turns=[Turn(role="user", content="I want a refund")]
    )
    simulated._stream_uuid = "simulated-case"
    first, second, third = [
        create_api_test_case(simulated, index=i) for i in range(3)
    ]
    stream = started_stream()
    metric = Relevancy()

    # The second evaluation overlaps the first. The third starts after both.
    stream.test_case_started(first, [metric])
    stream.test_case_started(second, [metric])
    metric.measure(None)
    stream.metric_completed(first, metric)
    stream.test_case_completed(first)
    stream.metric_completed(second, metric)
    stream.test_case_completed(second)
    stream.test_case_started(third, [])
    stream.test_case_completed(third)
    assert stream.complete({}, [first, second, third]) == (RUN_LINK, RUN_ID)

    [body] = fake_api.bodies(Endpoints.TEST_RUN_STREAM_COMPLETE_ENDPOINT)
    assert first.stream_uuid == simulated._stream_uuid == "simulated-case"
    ids = [first.stream_uuid, second.stream_uuid, third.stream_uuid]
    assert len(set(ids)) == 3
    assert body["testCaseUuids"] == ids
    events = fake_api.streamed_events()
    for event_type, expected in [
        ("CONVERSATIONAL_TEST_CASE_STARTED", ids),
        ("METRIC_COMPLETED", ids[:2]),
        ("CONVERSATIONAL_TEST_CASE_COMPLETED", ids),
    ]:
        assert [
            e["testCaseUuid"] for e in events if e["type"] == event_type
        ] == expected


def test_duplicate_ids_from_separate_workers_require_a_full_upload(fake_api):
    stream = started_stream()
    first, second = api_test_case("first"), api_test_case("second")
    first.stream_uuid = second.stream_uuid = "shared"

    assert stream.complete({}, [first, second]) is None
    assert fake_api.bodies(Endpoints.TEST_RUN_STREAM_COMPLETE_ENDPOINT) == []


def test_a_started_test_case_is_only_ever_sent_to_its_own_run(fake_api):
    stream = started_stream()
    stream.test_case_started(api_test_case(), [])
    assert stream.flush()

    assert all(
        request["url_params"] == {"testRunId": RUN_ID}
        for request in fake_api.requests
        if request["endpoint"] == Endpoints.TEST_RUN_STREAM_EVENTS_ENDPOINT
    )
    stream.close()


def test_a_run_that_could_not_start_is_never_streamed_or_completed(
    monkeypatch,
):
    def refuse(body):
        raise ConfidentApiError("Not found")

    api = FakeApi({Endpoints.TEST_RUN_STREAM_ENDPOINT: refuse})
    monkeypatch.setattr(stream_mod, "Api", lambda: api)

    stream = TestRunStream.start()
    assert stream.wait_until_started() is None
    case = api_test_case()
    stream.test_case_started(case, [])
    stream.test_case_completed(case)

    assert stream.complete({}, [case]) is None
    assert api.bodies(Endpoints.TEST_RUN_STREAM_EVENTS_ENDPOINT) == []
    assert api.bodies(Endpoints.TEST_RUN_STREAM_COMPLETE_ENDPOINT) == []


def test_completing_resends_the_test_cases_confident_ai_is_missing(fake_api):
    answers = iter(
        [
            {"id": RUN_ID, "missingTestCaseUuids": ["missing"]},
            {"id": RUN_ID, "missingTestCaseUuids": []},
        ]
    )
    fake_api.handlers[Endpoints.TEST_RUN_STREAM_COMPLETE_ENDPOINT] = lambda b: (
        next(answers),
        RUN_LINK,
    )
    stream = started_stream()
    sent, lost = api_test_case("sent"), api_test_case("lost")
    stream.test_case_completed(sent)
    lost.stream_uuid = "missing"

    result = stream.complete({"runDuration": 1.0}, [sent, lost])

    assert result == (RUN_LINK, RUN_ID)
    resent = [
        event
        for event in fake_api.streamed_events()
        if event["testCaseUuid"] == "missing"
    ]
    assert [event["testCase"]["name"] for event in resent] == ["lost"]
    first_body = fake_api.bodies(Endpoints.TEST_RUN_STREAM_COMPLETE_ENDPOINT)[0]
    assert first_body["runDuration"] == 1.0
    assert sorted(first_body["testCaseUuids"]) == sorted(
        [sent.stream_uuid, "missing"]
    )


def test_completing_sends_test_cases_that_were_never_streamed(fake_api):
    stream = started_stream()
    never_streamed = api_test_case("never streamed")

    assert stream.complete({}, [never_streamed]) == (RUN_LINK, RUN_ID)
    assert never_streamed.stream_uuid is not None
    assert [
        event["testCase"]["name"] for event in fake_api.streamed_events()
    ] == ["never streamed"]


def test_completing_gives_up_when_test_cases_stay_missing(fake_api):
    fake_api.handlers[Endpoints.TEST_RUN_STREAM_COMPLETE_ENDPOINT] = lambda b: (
        {"id": RUN_ID, "missingTestCaseUuids": ["gone"]},
        RUN_LINK,
    )
    stream = started_stream()

    assert stream.complete({}, [api_test_case()]) is None
    assert len(
        fake_api.bodies(Endpoints.TEST_RUN_STREAM_COMPLETE_ENDPOINT)
    ) == (stream_mod.MAX_REPAIR_ROUNDS + 1)


def test_cancelling_sends_what_is_queued_then_cancels_the_run(fake_api):
    stream = started_stream()
    case = api_test_case()
    stream.test_case_completed(case)

    assert stream.cancel() == (RUN_LINK, RUN_ID)
    assert [event["testCaseUuid"] for event in fake_api.streamed_events()] == [
        case.stream_uuid
    ]
    assert fake_api.bodies(Endpoints.TEST_RUN_STREAM_CANCEL_ENDPOINT) == [{}]


def test_failing_sends_what_is_queued_then_ends_the_run_as_errored(fake_api):
    stream = started_stream()
    case = api_test_case()
    stream.test_case_completed(case)

    assert stream.fail() == (RUN_LINK, RUN_ID)
    assert [event["testCaseUuid"] for event in fake_api.streamed_events()] == [
        case.stream_uuid
    ]
    assert fake_api.bodies(Endpoints.TEST_RUN_STREAM_FAIL_ENDPOINT) == [{}]
    assert fake_api.bodies(Endpoints.TEST_RUN_STREAM_CANCEL_ENDPOINT) == []


def test_stopping_a_run_still_being_created_waits_for_it_then_stops_it(
    monkeypatch, fake_api
):
    created = threading.Event()

    def slow_start(body):
        created.wait(5)
        return {"id": RUN_ID}, RUN_LINK

    fake_api.handlers[Endpoints.TEST_RUN_STREAM_ENDPOINT] = slow_start
    monkeypatch.setattr(stream_mod, "CANCEL_FLUSH_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(stream_mod, "STOP_TIMEOUT_SECONDS", 0.05)
    stream = TestRunStream.start(identifier="nightly")
    threading.Timer(0.3, created.set).start()

    assert stream.cancel() == (RUN_LINK, RUN_ID)
    assert fake_api.bodies(Endpoints.TEST_RUN_STREAM_CANCEL_ENDPOINT) == [{}]


def test_a_cancel_that_outlasts_the_timeout_still_counts_as_cancelled(
    fake_api,
):
    def slow_cancel(body):
        raise requests.exceptions.ReadTimeout("read timed out")

    fake_api.handlers[Endpoints.TEST_RUN_STREAM_CANCEL_ENDPOINT] = slow_cancel
    stream = started_stream()

    assert stream.cancel() == (RUN_LINK, RUN_ID)


def test_a_cancel_that_never_reaches_confident_ai_is_not_reported_as_cancelled(
    fake_api,
):
    def unreachable(body):
        raise requests.exceptions.ConnectionError("connection refused")

    fake_api.handlers[Endpoints.TEST_RUN_STREAM_CANCEL_ENDPOINT] = unreachable
    stream = started_stream()

    assert stream.cancel() is None


def test_streaming_stops_after_confident_ai_keeps_rejecting_events(fake_api):
    def reject(body):
        raise ConfidentApiError(
            "Test run is no longer accepting streamed results."
        )

    fake_api.handlers[Endpoints.TEST_RUN_STREAM_EVENTS_ENDPOINT] = reject
    stream = started_stream()
    for _ in range(stream_mod.MAX_CONSECUTIVE_REJECTIONS):
        stream.test_case_started(api_test_case(), [])
        assert stream.flush()

    assert not stream.active
    assert stream.complete({}, []) is None


class RecordingStream:
    def __init__(self, completed=None, cancelled=None):
        self.test_run_id = RUN_ID
        self.completed = completed
        self.cancelled = cancelled
        self.calls: List[str] = []

    def complete(self, summary, api_test_cases):
        self.calls.append("complete")
        self.summary = summary
        return self.completed

    def cancel(self):
        self.calls.append("cancel")
        return self.cancelled


def streamed_test_run() -> TestRun:
    test_run = TestRun(identifier="nightly")
    test_run.add_test_case(api_test_case())
    return test_run


def test_an_interrupted_run_is_cancelled_instead_of_completed(monkeypatch):
    monkeypatch.setattr(tr_mod, "open_browser", lambda link: None)
    manager = TestRunManager()
    manager.stream = RecordingStream(cancelled=(RUN_LINK, RUN_ID))
    manager.interrupted = True

    assert manager._finish_stream(streamed_test_run()) == (RUN_LINK, RUN_ID)
    assert manager.stream is None


def test_a_run_whose_stream_cannot_complete_is_cancelled_and_uploaded_the_old_way(
    monkeypatch,
):
    stream = RecordingStream(completed=None)
    manager = TestRunManager()
    manager.stream = stream

    assert manager._finish_stream(streamed_test_run()) is None
    assert stream.calls == ["complete", "cancel"]


def test_the_old_upload_never_sends_the_stream_identifier(monkeypatch):
    api = FakeApi(
        {Endpoints.TEST_RUN_ENDPOINT: lambda b: ({"id": "x"}, "link")}
    )
    monkeypatch.setattr(tr_mod, "Api", lambda: api)
    monkeypatch.setattr(tr_mod, "open_browser", lambda link: None)
    test_run = streamed_test_run()
    test_run.test_cases[0].stream_uuid = "streamed"

    TestRunManager().post_test_run(test_run)

    [body] = api.bodies(Endpoints.TEST_RUN_ENDPOINT)
    assert "streamUuid" not in body["testCases"][0]


def test_streaming_can_be_turned_off(monkeypatch):
    monkeypatch.setattr(tr_mod, "is_confident", lambda: True)
    monkeypatch.setattr(
        tr_mod,
        "get_settings",
        lambda: SimpleNamespace(CONFIDENT_TEST_RUN_STREAMING=False),
    )
    manager = TestRunManager()

    assert manager.start_stream() is False
    assert manager.stream is None


def printed_lines(monkeypatch) -> List[str]:
    lines: List[str] = []
    monkeypatch.setattr(
        tr_mod,
        "custom_console",
        SimpleNamespace(
            print=lambda *args, **kwargs: lines.append(" ".join(map(str, args)))
        ),
    )
    return lines


def test_starting_a_stream_shows_the_link_to_watch_it_live(
    monkeypatch, fake_api
):
    monkeypatch.setattr(tr_mod, "is_confident", lambda: True)
    lines = printed_lines(monkeypatch)
    manager = TestRunManager()

    assert manager.start_stream() is True
    assert manager.wait_for_stream() == RUN_ID
    assert any(RUN_LINK in line for line in lines)
    manager.cancel_stream()


def test_a_slow_run_creation_never_holds_up_evaluation(monkeypatch):
    release = threading.Event()

    def slow_start(body):
        release.wait(5)
        return {"id": RUN_ID}, RUN_LINK

    api = FakeApi({Endpoints.TEST_RUN_STREAM_ENDPOINT: slow_start})
    monkeypatch.setattr(stream_mod, "Api", lambda: api)
    monkeypatch.setattr(tr_mod, "is_confident", lambda: True)
    lines = printed_lines(monkeypatch)
    manager = TestRunManager()

    assert manager.start_stream() is True
    assert lines == []

    release.set()
    assert manager.wait_for_stream() == RUN_ID
    assert any(RUN_LINK in line for line in lines)
    manager.cancel_stream()


def test_no_link_is_shown_when_the_run_could_not_be_created(monkeypatch):
    def refuse(body):
        raise ConfidentApiError("Not found")

    api = FakeApi({Endpoints.TEST_RUN_STREAM_ENDPOINT: refuse})
    monkeypatch.setattr(stream_mod, "Api", lambda: api)
    monkeypatch.setattr(tr_mod, "is_confident", lambda: True)
    lines = printed_lines(monkeypatch)
    manager = TestRunManager()

    manager.start_stream()

    assert manager.wait_for_stream() is None
    assert lines == []
    manager.cancel_stream()


@pytest.mark.parametrize(
    "error, endpoint, announcement",
    [
        (
            KeyboardInterrupt(),
            Endpoints.TEST_RUN_STREAM_CANCEL_ENDPOINT,
            "Cancelling",
        ),
        (
            GeneratorExit(),
            Endpoints.TEST_RUN_STREAM_CANCEL_ENDPOINT,
            "Cancelling",
        ),
        (
            TimeoutError("metric timed out"),
            Endpoints.TEST_RUN_STREAM_FAIL_ENDPOINT,
            "errored",
        ),
        (
            ValueError("bad test case"),
            Endpoints.TEST_RUN_STREAM_FAIL_ENDPOINT,
            "errored",
        ),
    ],
)
def test_a_stopped_run_is_cancelled_for_ctrl_c_and_errored_for_an_exception(
    monkeypatch, fake_api, error, endpoint, announcement
):
    lines: List[str] = []
    monkeypatch.setattr(
        tr_mod,
        "console",
        SimpleNamespace(
            print=lambda *args, **kwargs: lines.append(" ".join(map(str, args)))
        ),
    )
    manager = TestRunManager()
    manager.stream = started_stream()

    manager.end_interrupted_stream(error)

    other_endpoint = (
        Endpoints.TEST_RUN_STREAM_FAIL_ENDPOINT
        if endpoint == Endpoints.TEST_RUN_STREAM_CANCEL_ENDPOINT
        else Endpoints.TEST_RUN_STREAM_CANCEL_ENDPOINT
    )
    assert manager.stream is None
    assert announcement in lines[0]
    assert RUN_LINK in lines[1]
    assert fake_api.bodies(endpoint) == [{}]
    assert fake_api.bodies(other_endpoint) == []


@pytest.mark.parametrize(
    "started_at, name",
    [
        (datetime(2026, 12, 11, 14, 5), "Deepeval Run Dec 11 2:05 pm"),
        (datetime(2026, 1, 3, 0, 30), "Deepeval Run Jan 3 12:30 am"),
        (datetime(2026, 6, 1, 12, 0), "Deepeval Run Jun 1 12:00 pm"),
        (datetime(2026, 9, 21, 9, 7), "Deepeval Run Sep 21 9:07 am"),
    ],
)
def test_an_unnamed_run_is_named_after_when_it_started(started_at, name):
    assert default_test_run_identifier(started_at) == name


def test_a_streamed_run_without_an_identifier_gets_the_default_name(
    monkeypatch, fake_api
):
    monkeypatch.setattr(tr_mod, "is_confident", lambda: True)
    manager = TestRunManager()
    manager.started_at = datetime(2026, 12, 11, 14, 5)

    manager.start_stream()
    manager.wait_for_stream()

    [start_body] = fake_api.bodies(Endpoints.TEST_RUN_STREAM_ENDPOINT)
    assert start_body["identifier"] == "Deepeval Run Dec 11 2:05 pm"
    manager.cancel_stream()


def test_a_given_identifier_is_never_replaced(monkeypatch, fake_api):
    monkeypatch.setattr(tr_mod, "is_confident", lambda: True)
    manager = TestRunManager()

    manager.start_stream(identifier="nightly")
    manager.wait_for_stream()

    [start_body] = fake_api.bodies(Endpoints.TEST_RUN_STREAM_ENDPOINT)
    assert start_body["identifier"] == "nightly"
    manager.cancel_stream()


def test_a_completed_run_keeps_the_name_it_started_with(monkeypatch):
    monkeypatch.setattr(tr_mod, "open_browser", lambda link: None)
    stream = RecordingStream(completed=(RUN_LINK, RUN_ID))
    manager = TestRunManager()
    manager.started_at = datetime(2026, 12, 11, 14, 5)
    manager.stream = stream
    test_run = streamed_test_run()
    test_run.identifier = None

    manager._finish_stream(test_run)

    assert stream.summary["identifier"] == "Deepeval Run Dec 11 2:05 pm"


def test_the_old_upload_names_an_unnamed_run_too(monkeypatch):
    api = FakeApi(
        {Endpoints.TEST_RUN_ENDPOINT: lambda b: ({"id": "x"}, "link")}
    )
    monkeypatch.setattr(tr_mod, "Api", lambda: api)
    monkeypatch.setattr(tr_mod, "open_browser", lambda link: None)
    manager = TestRunManager()
    manager.started_at = datetime(2026, 12, 11, 14, 5)
    test_run = streamed_test_run()
    test_run.identifier = None

    manager.post_test_run(test_run)

    [body] = api.bodies(Endpoints.TEST_RUN_ENDPOINT)
    assert body["identifier"] == "Deepeval Run Dec 11 2:05 pm"


def test_the_live_link_opens_in_the_browser_when_the_run_starts(monkeypatch):
    opened: List[str] = []
    monkeypatch.setattr(tr_mod, "open_browser", opened.append)
    monkeypatch.setattr(
        tr_mod, "custom_console", SimpleNamespace(print=lambda *a, **k: None)
    )

    tr_mod._announce_streamed_test_run(RUN_LINK)

    assert opened == [RUN_LINK]


def test_a_completed_streamed_run_does_not_open_the_browser_again(
    monkeypatch,
):
    opened: List[str] = []
    monkeypatch.setattr(tr_mod, "open_browser", opened.append)
    manager = TestRunManager()
    manager.stream = RecordingStream(completed=(RUN_LINK, RUN_ID))

    assert manager._finish_stream(streamed_test_run()) == (RUN_LINK, RUN_ID)
    assert opened == []


def test_the_old_upload_still_opens_the_browser_at_the_end(monkeypatch):
    api = FakeApi(
        {Endpoints.TEST_RUN_ENDPOINT: lambda b: ({"id": "x"}, "link")}
    )
    monkeypatch.setattr(tr_mod, "Api", lambda: api)
    opened: List[str] = []
    monkeypatch.setattr(tr_mod, "open_browser", opened.append)

    TestRunManager().post_test_run(streamed_test_run())

    assert opened == ["link"]


def test_evals_iterator_under_deepeval_test_run_keeps_the_cli_run_open(
    monkeypatch, fake_api
):
    import deepeval.dataset.dataset as dataset_mod
    from deepeval.dataset import EvaluationDataset, Golden
    from deepeval.evaluate.configs import AsyncConfig

    monkeypatch.setattr(dataset_mod, "get_is_running_deepeval", lambda: True)
    monkeypatch.setattr(tr_mod, "is_confident", lambda: True)
    manager = TestRunManager()
    monkeypatch.setattr(dataset_mod, "global_test_run_manager", manager)
    cli_stream = started_stream()
    manager.stream = cli_stream

    goldens = EvaluationDataset(goldens=[Golden(input="q")]).evals_iterator(
        metrics=[Relevancy()], async_config=AsyncConfig(run_async=False)
    )
    next(goldens)
    goldens.close()

    assert manager.stream is cli_stream
    assert len(fake_api.bodies(Endpoints.TEST_RUN_STREAM_ENDPOINT)) == 1
    assert fake_api.bodies(Endpoints.TEST_RUN_STREAM_CANCEL_ENDPOINT) == []
    manager.cancel_stream()


def test_a_run_is_not_streamed_without_confident_ai(monkeypatch):
    monkeypatch.setattr(tr_mod, "is_confident", lambda: False)
    manager = TestRunManager()

    assert manager.start_stream() is False


def test_each_metric_is_reported_as_soon_as_it_is_measured():
    reported: List[str] = []
    metrics = [Relevancy(), Relevancy()]

    asyncio.run(
        measure_metrics_with_indicator(
            metrics=metrics,
            test_case=LLMTestCase(input="question", actual_output="answer"),
            cached_test_case=None,
            ignore_errors=False,
            skip_on_missing_params=False,
            show_indicator=False,
            on_metric_measured=lambda metric: reported.append(id(metric)),
        )
    )

    assert sorted(reported) == sorted(id(metric) for metric in metrics)


def simulation_manager(monkeypatch) -> TestRunManager:
    import deepeval.simulator.conversation_simulator as sim_mod

    monkeypatch.setattr(tr_mod, "is_confident", lambda: True)
    manager = TestRunManager()
    monkeypatch.setattr(sim_mod, "global_test_run_manager", manager)
    return manager


def test_a_simulated_conversation_streams_its_row_then_every_turn(
    monkeypatch, fake_api
):
    from deepeval.dataset import ConversationalGolden
    from deepeval.simulator.conversation_simulator import (
        _stream_simulation_hooks,
    )
    from deepeval.test_case import Turn

    manager = simulation_manager(monkeypatch)
    assert manager.start_simulation_stream() is True
    assert manager.wait_for_stream() == RUN_ID
    seen_turns: List[int] = []
    on_turn, _ = _stream_simulation_hooks(
        [ConversationalGolden(scenario="Wants a refund", name="refund")],
        lambda turns, index: seen_turns.append(len(turns)),
        None,
    )
    first = [Turn(role="user", content="I want a refund")]
    on_turn(first, 0)
    on_turn([*first, Turn(role="assistant", content="Sure.")], 0)
    assert manager.stream.flush()

    started, first_turns, second_turns = fake_api.streamed_events()
    assert started["type"] == "CONVERSATIONAL_TEST_CASE_STARTED"
    assert started["simulating"] is True
    assert started["metrics"] == []
    assert started["conversationalTestCase"]["scenario"] == "Wants a refund"
    assert [first_turns["type"], second_turns["type"]] == [
        "CONVERSATIONAL_TEST_CASE_TURNS",
        "CONVERSATIONAL_TEST_CASE_TURNS",
    ]
    assert [len(first_turns["turns"]), len(second_turns["turns"])] == [1, 2]
    assert seen_turns == [1, 2]
    manager.cancel_stream()


def test_a_finished_simulation_carries_its_stream_id_into_evaluation(
    monkeypatch,
):
    from deepeval.dataset import ConversationalGolden
    from deepeval.simulator.conversation_simulator import (
        _stream_simulation_hooks,
    )
    from deepeval.test_case import ConversationalTestCase, Turn

    simulation_manager(monkeypatch)
    finished: List[int] = []
    _, on_complete = _stream_simulation_hooks(
        [ConversationalGolden(scenario="Wants a refund")],
        None,
        lambda test_case, index: finished.append(index),
    )
    test_case = ConversationalTestCase(
        turns=[Turn(role="user", content="I want a refund")]
    )

    on_complete(test_case, 0)

    assert finished == [0]
    assert test_case._stream_uuid is not None
    assert (
        create_api_test_case(test_case, index=0).stream_uuid
        == test_case._stream_uuid
    )


def test_evaluating_simulated_conversations_continues_their_run(
    monkeypatch, fake_api
):
    from deepeval.test_case import ConversationalTestCase, Turn

    manager = simulation_manager(monkeypatch)
    manager.start_simulation_stream()
    manager.wait_for_stream()
    stream, started_at = manager.stream, manager.started_at
    stream.simulated.add("simulated-case")
    simulated = ConversationalTestCase(
        turns=[Turn(role="user", content="I want a refund")]
    )
    simulated._stream_uuid = "simulated-case"

    assert manager.continues_stream([simulated]) is True
    manager.reset(keep_stream=True)

    assert manager.stream is stream
    assert manager.started_at == started_at
    assert stream.cancel_on_exit is False
    manager.cancel_stream()


def test_unrelated_test_cases_do_not_continue_a_simulated_run(
    monkeypatch, fake_api
):
    manager = simulation_manager(monkeypatch)
    manager.start_simulation_stream()
    manager.wait_for_stream()
    manager.stream.simulated.add("simulated-case")

    assert manager.continues_stream([LLMTestCase(input="q")]) is False
    manager.cancel_stream()


def simulate_offline(**simulate_kwargs):
    from deepeval.dataset import ConversationalGolden
    from deepeval.simulator import ConversationSimulator
    from tests.test_core.test_simulator.helpers import (
        StaticSimulatorModel,
        static_callback,
    )

    simulator = ConversationSimulator(
        model_callback=static_callback,
        simulator_model=StaticSimulatorModel(),
        async_mode=False,
    )
    golden = ConversationalGolden(scenario="Wants a refund")
    return simulator.simulate(
        [golden], max_user_simulations=1, **simulate_kwargs
    )


def test_simulate_streams_its_conversations_by_default(monkeypatch, fake_api):
    manager = simulation_manager(monkeypatch)

    [test_case] = simulate_offline()

    assert manager.stream.flush()
    assert fake_api.bodies(Endpoints.TEST_RUN_STREAM_ENDPOINT) != []
    assert fake_api.streamed_events()[0]["type"] == (
        "CONVERSATIONAL_TEST_CASE_STARTED"
    )
    assert test_case._stream_uuid is not None
    manager.cancel_stream()


def test_simulate_with_stream_off_sends_nothing(monkeypatch, fake_api):
    manager = simulation_manager(monkeypatch)

    [test_case] = simulate_offline(stream=False)

    assert manager.stream is None
    assert fake_api.requests == []
    assert test_case._stream_uuid is None


def test_simulate_with_stream_off_stays_out_of_an_open_run(
    monkeypatch, fake_api
):
    manager = simulation_manager(monkeypatch)
    manager.stream = started_stream()

    [test_case] = simulate_offline(stream=False)

    assert manager.stream.flush()
    assert fake_api.streamed_events() == []
    assert test_case._stream_uuid is None
    manager.cancel_stream()


def test_a_simulated_run_that_is_never_evaluated_is_cancelled_at_exit(
    monkeypatch, fake_api
):
    manager = simulation_manager(monkeypatch)
    manager.start_simulation_stream()
    manager.wait_for_stream()

    manager.stream._at_exit()

    assert fake_api.bodies(Endpoints.TEST_RUN_STREAM_CANCEL_ENDPOINT) == [{}]


def test_other_runs_are_only_closed_at_exit_not_cancelled(fake_api):
    stream = started_stream()

    stream._at_exit()

    assert fake_api.bodies(Endpoints.TEST_RUN_STREAM_CANCEL_ENDPOINT) == []
