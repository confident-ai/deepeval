import json
from unittest.mock import Mock

import pytest

from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, SingleTurnParams
from examples.evaluation.export_geval_json import OfflineJudge, export_results


@pytest.mark.parametrize("async_mode", [False, True])
def test_export_keeps_each_cases_score_reason_and_logs(
    tmp_path, async_mode, monkeypatch
):
    judge = OfflineJudge()
    replies = Mock(
        side_effect=[
            '{"score": 0, "reason": "Incorrect."}',
            '{"score": 10, "reason": "正确。"}',
        ]
    )
    monkeypatch.setattr(judge, "generate", replies)
    metric = GEval(
        name="Correctness",
        evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT],
        evaluation_steps=["Check the answer."],
        model=judge,
        async_mode=async_mode,
        verbose_mode=False,
    )
    path = tmp_path / "results.json"
    cases = [
        LLMTestCase(name="first", input="q", actual_output="a"),
        LLMTestCase(name="second", input="q", actual_output="b"),
    ]

    export_results(metric, cases, path)

    first, second = json.loads(path.read_text(encoding="utf-8"))
    assert (first["name"], first["score"], first["reason"]) == (
        "first",
        0,
        "Incorrect.",
    )
    assert (second["name"], second["score"], second["reason"]) == (
        "second",
        1,
        "正确。",
    )
    assert "Score: 0.0" in first["verbose_logs"]
    assert "Score: 1.0" in second["verbose_logs"]
