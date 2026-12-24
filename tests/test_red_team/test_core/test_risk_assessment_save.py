import datetime
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from deepeval.red_team.red_teamer import risk_assessment
from deepeval.red_team.red_teamer.risk_assessment import (
    RedTeamingOverview,
    RiskAssessment,
)


@pytest.fixture(autouse=True)
def fixed_timestamp(monkeypatch):
    class FrozenDatetime(datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 1, 2, 3, 4, 5, tzinfo=tz)

    monkeypatch.setattr(
        risk_assessment, "datetime", SimpleNamespace(datetime=FrozenDatetime)
    )


def _assessment(duration):
    return RiskAssessment(
        overview=RedTeamingOverview(
            vulnerability_type_results=[],
            attack_method_results=[],
            errored=0,
            run_duration=duration,
        ),
        test_cases=[],
    )


def test_first_save_keeps_existing_filename_and_json(tmp_path):
    assessment = _assessment(1)
    path = Path(assessment.save(str(tmp_path / "reports")))
    assert path == tmp_path / "reports" / "20260102_030405.json"
    assert json.loads(path.read_text()) == assessment.model_dump(by_alias=True)


def test_same_second_saves_preserve_each_assessment(tmp_path):
    first = _assessment(1)
    second = _assessment(2)
    third = _assessment(3)
    paths = [
        Path(assessment.save(str(tmp_path)))
        for assessment in (first, second, third)
    ]

    assert [path.name for path in paths] == [
        "20260102_030405.json",
        "20260102_030405_2.json",
        "20260102_030405_3.json",
    ]
    assert [json.loads(path.read_text()) for path in paths] == [
        assessment.model_dump(by_alias=True)
        for assessment in (first, second, third)
    ]


@pytest.mark.parametrize("create_directory", [False, True])
def test_concurrent_same_second_saves_are_unique(tmp_path, create_directory):
    target = tmp_path / "new" / "reports"
    if create_directory:
        target.mkdir(parents=True)
    workers = 6
    barrier = threading.Barrier(workers)

    def save(duration):
        barrier.wait(timeout=10)
        return Path(_assessment(duration).save(str(target)))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        paths = list(pool.map(save, range(workers)))

    assert len(set(paths)) == workers
    assert {path.name for path in paths} == {"20260102_030405.json"} | {
        f"20260102_030405_{i}.json" for i in range(2, workers + 1)
    }
    assert [
        json.loads(path.read_text())["overview"]["run_duration"]
        for path in paths
    ] == list(range(workers))


def test_noncollision_write_error_is_not_retried(tmp_path, monkeypatch):
    calls = []

    def denied(path, mode):
        calls.append(path)
        raise PermissionError("permission denied")

    monkeypatch.setattr(risk_assessment, "open", denied, raising=False)
    with pytest.raises(OSError, match="permission denied"):
        _assessment(1).save(str(tmp_path))
    assert len(calls) == 1


def test_collision_retry_limit_does_not_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr(risk_assessment, "_MAX_SAVE_ATTEMPTS", 2, raising=False)
    first = tmp_path / "20260102_030405.json"
    second = tmp_path / "20260102_030405_2.json"
    first.write_text("first assessment")
    second.write_text("second assessment")

    with pytest.raises(OSError, match="unused risk assessment filename"):
        _assessment(3).save(str(tmp_path))

    assert first.read_text() == "first assessment"
    assert second.read_text() == "second assessment"
