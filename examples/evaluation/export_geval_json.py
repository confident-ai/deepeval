"""Save G-Eval scores, reasons and verbose logs to a local JSON file.

Run `python examples/evaluation/export_geval_json.py` for an offline example.
Replace the scripted judge with your evaluation model to score real answers.
"""

import json
from pathlib import Path
from typing import Iterable

from deepeval.metrics import GEval
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, SingleTurnParams


def export_results(
    metric: GEval, cases: Iterable[LLMTestCase], path: Path
) -> None:
    records = []
    for case in cases:
        # measure() returns a number. Read the details from the metric before
        # the next call replaces them, even when verbose_mode is off.
        score = metric.measure(case)
        records.append(
            {
                "name": case.name,
                "score": score,
                "reason": metric.reason,
                "verbose_logs": metric.verbose_logs,
            }
        )
    path.write_text(
        json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8"
    )


class OfflineJudge(DeepEvalBaseLLM):
    def load_model(self):
        return self

    def get_model_name(self):
        return "offline"

    def supports_log_probs(self):
        return False

    def generate(self, prompt):
        return '{"score": 10, "reason": "The answer matches the reference."}'

    async def a_generate(self, prompt):
        return self.generate(prompt)


if __name__ == "__main__":
    metric = GEval(
        name="Correctness",
        evaluation_steps=["Compare the answer with the reference."],
        evaluation_params=[
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        model=OfflineJudge(),
        verbose_mode=False,
    )
    case = LLMTestCase(
        name="capital",
        input="What is the capital of France?",
        actual_output="Paris",
        expected_output="Paris",
    )
    export_results(metric, [case], Path("geval_results.json"))
