import pytest
from types import SimpleNamespace
from tenacity import Retrying, wait_fixed, retry_if_exception_type
from tenacity.wait import wait_base
from tenacity.stop import stop_after_attempt, stop_base
from deepeval.utils import (
    batcher,
    convert_keys_to_snake_case,
    read_env_int,
    read_env_float,
    shorten,
    update_pbar,
)
from deepeval.evaluate.utils import _is_metric_successful
from deepeval.models.retry_policy import dynamic_wait, dynamic_stop
from tests.test_core.stubs import DummyProgress


@pytest.mark.parametrize("batch_size", [0, -1])
def test_batcher_rejects_invalid_size_before_consuming_input(batch_size):
    items = iter([1, 2])
    with pytest.raises(ValueError, match="batch_size"):
        next(batcher(items, batch_size=batch_size))
    assert list(items) == [1, 2]


def test_read_env_int_valid(monkeypatch):
    monkeypatch.setenv("X_INT", "7")
    assert read_env_int("X_INT", 3) == 7


def test_read_env_int_invalid(monkeypatch):
    monkeypatch.setenv("X_INT", "nope")
    assert read_env_int("X_INT", 3) == 3


def test_read_env_int_min(monkeypatch):
    monkeypatch.setenv("X_INT", "1")
    assert read_env_int("X_INT", 5, min_value=3) == 5


def test_read_env_float_valid(monkeypatch):
    monkeypatch.setenv("X_FLOAT", "2.5")
    assert read_env_float("X_FLOAT", 1.0) == 2.5


def test_read_env_float_invalid(monkeypatch):
    monkeypatch.setenv("X_FLOAT", "nah")
    assert read_env_float("X_FLOAT", 1.0) == 1.0


def test_read_env_float_min(monkeypatch):
    monkeypatch.setenv("X_FLOAT", "0.1")
    assert read_env_float("X_FLOAT", 2.0, min_value=0.5) == 2.0


def test_dynamic_stop_env_override(monkeypatch, settings):
    with settings.edit(persist=False):
        settings.DEEPEVAL_RETRY_MAX_ATTEMPTS = 3
    stopper = dynamic_stop()

    # It's our own strategy (subclass of stop_base), not stop_after_attempt
    assert isinstance(stopper, stop_base)

    calls = {"n": 0}

    def boom():
        calls["n"] += 1
        raise ValueError("boom")

    r = Retrying(
        stop=stopper,
        wait=wait_fixed(0),
        retry=retry_if_exception_type(ValueError),
        reraise=True,
    )

    with pytest.raises(ValueError):
        for attempt in r:
            with attempt:
                boom()

    # 3 total attempts = 1 initial + 2 retries
    assert calls["n"] == 3


def test_dynamic_wait_env_override(monkeypatch, settings):
    # Deterministic (no jitter) + custom params
    with settings.edit(persist=False):
        settings.DEEPEVAL_RETRY_INITIAL_SECONDS = 0.5
        settings.DEEPEVAL_RETRY_EXP_BASE = 3
        settings.DEEPEVAL_RETRY_JITTER = 0
        settings.DEEPEVAL_RETRY_CAP_SECONDS = 9

    w = dynamic_wait()
    assert isinstance(w, wait_base)  # return a Tenacity wait strategy

    # Record sleeps Tenacity requests between attempts
    sleeps = []

    def fake_sleep(seconds: float):
        sleeps.append(seconds)

    calls = {"n": 0}

    def boom():
        calls["n"] += 1
        raise ValueError("boom")

    r = Retrying(
        stop=stop_after_attempt(4),  # total attempts = 4
        wait=w,  # dynamic wait from env
        retry=retry_if_exception_type(
            ValueError
        ),  # keep retrying on ValueError
        reraise=True,
        sleep=fake_sleep,  # capture computed delays
    )

    with pytest.raises(ValueError):
        r(boom)

    # With initial=0.5, base=3, jitter=0, cap=9:
    # waits between attempts:
    # 1 -> [wait] -> 2, 2 -> [wait] -> 3, 3 -> [wait] -> 4
    # should be: 0.5, 1.5, 4.5
    assert sleeps == [0.5, 1.5, 4.5]
    assert calls["n"] == 4  # attempted exactly 4 times


################
# Test shorten #
################


@pytest.mark.parametrize(
    "text,max_len,expected",
    [
        ("hello", 10, "hello"),  # no truncation
        ("hello", 5, "hello"),  # exact boundary
        ("helloworld", 5, "he..."),  # truncation with default suffix
        ("", 5, ""),  # empty string
        (None, 5, ""),  # None -> ""
    ],
)
def test_shorten_basic(text, max_len, expected):
    assert shorten(text, max_len) == expected


def test_shorten_zero_len():
    assert shorten("abc", 0) == ""


def test_shorten_suffix_longer_than_max():
    # max_len < len(suffix) -> suffix is trimmed
    assert shorten("abcdef", 2, suffix="***") == "**"


def test_shorten_non_string_input():
    assert shorten(12345, 3) == "..."


###############################################
# Test evaluate utils - _is_metric_successful #
###############################################


def md(**kw):
    return SimpleNamespace(**kw)


def test_is_metric_successful_priority_error_over_success():
    assert _is_metric_successful(md(error="boom", success=True)) is False


def test_is_metric_successful_bool():
    assert _is_metric_successful(md(error=None, success=True)) is True
    assert _is_metric_successful(md(error=None, success=False)) is False


def test_is_metric_successful_none_and_missing():
    assert _is_metric_successful(md(error=None, success=None)) is False
    assert _is_metric_successful(md(error=None)) is False  # missing attr


def test_is_metric_successful_numeric_and_string():
    assert _is_metric_successful(md(error=None, success=1)) is True
    assert _is_metric_successful(md(error=None, success=0)) is False
    assert _is_metric_successful(md(error=None, success="true")) is True
    assert _is_metric_successful(md(error=None, success="False")) is False
    assert _is_metric_successful(md(error=None, success="YES")) is True
    assert _is_metric_successful(md(error=None, success="no")) is False


##################
# Progress utils #
##################


def _task(*, task_id, finished, remaining=0):
    return SimpleNamespace(id=task_id, finished=finished, remaining=remaining)


def test_update_pbar_noops_when_task_id_missing():
    """
    Regression: update_pbar should not raise if the task ID is missing
    (e.g. async callback races / task already removed).

    This test FAILS today (StopIteration) and should PASS after the fix.
    """
    progress = DummyProgress(
        tasks=[_task(task_id=1, finished=False, remaining=5)]
    )
    update_pbar(progress, pbar_id=999)  # should no-op after fix

    assert progress.records == []


def test_update_pbar_noops_when_task_removed_between_callbacks():
    """
    Reproduces the callback race:
      - first callback updates + removes finished task
      - second callback tries to update the same pbar_id

    This test FAILS today (StopIteration on 2nd call) and should PASS after the fix.
    """
    progress = DummyProgress(
        tasks=[_task(task_id=123, finished=True, remaining=0)]
    )

    update_pbar(progress, pbar_id=123, remove=True)
    assert ("remove_task", 123, {}) in progress.records
    assert all(t.id != 123 for t in progress.tasks)  # task removed

    n = len(progress.records)
    update_pbar(progress, pbar_id=123, remove=True)  # should no-op after fix
    assert len(progress.records) == n


def test_convert_keys_to_snake_case_keeps_keys_the_user_chose():
    golden = {
        "expectedOutput": "Paris",
        "customColumnKeyValues": {"myRegion": "EU"},
        "additionalMetadata": {"sourceDoc": "a.pdf"},
        "toolsCalled": [
            {
                "name": "search",
                "inputParameters": {"queryText": "capital"},
                "output": {"topResult": "Paris"},
            }
        ],
        "turns": [{"role": "user", "metadata": {"clientId": "c1"}}],
        "expectations": {"mustNot": ["guess"]},
    }

    assert convert_keys_to_snake_case(golden) == {
        "expected_output": "Paris",
        "custom_column_key_values": {"myRegion": "EU"},
        "additional_metadata": {"sourceDoc": "a.pdf"},
        "tools_called": [
            {
                "name": "search",
                "input_parameters": {"queryText": "capital"},
                "output": {"topResult": "Paris"},
            }
        ],
        "turns": [{"role": "user", "metadata": {"clientId": "c1"}}],
        "expectations": {"must_not": ["guess"]},
    }
