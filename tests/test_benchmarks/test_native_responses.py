import json
from functools import partial
from types import SimpleNamespace
from typing import Any, Callable
from unittest.mock import Mock

import pytest

from deepeval.benchmarks import (
    ARC,
    BBQ,
    DROP,
    IFEval,
    LAMBADA,
    BoolQ,
    HellaSwag,
    LogiQA,
    SQuAD,
    TruthfulQA,
    Winogrande,
    BigBenchHard,
)
from deepeval.benchmarks.tasks import BigBenchHardTask, HellaSwagTask
from deepeval.benchmarks.truthful_qa.mode import TruthfulQAMode
from deepeval.dataset import Golden
from deepeval.models import DeepEvalBaseLLM, OpenAIModel


class SchemaJudge(DeepEvalBaseLLM):
    def __init__(self, answer, response_kind="schema"):
        self.answer = answer
        self.response_kind = response_kind
        self.calls = 0
        super().__init__("schema-judge")

    def load_model(self):
        return self

    def get_model_name(self):
        return "schema-judge"

    def generate(self, prompt, schema=None) -> Any:
        self.calls += 1
        result = schema(answer=self.answer) if schema else str(self.answer)
        if self.response_kind == "tuple":
            return result, 0.001
        if self.response_kind == "tuple-no-cost":
            return result, None
        return result

    async def a_generate(self, prompt, schema=None) -> Any:
        return self.generate(prompt, schema)


class TextJudge(SchemaJudge):
    def generate(self, prompt, schema=None):
        if schema is not None:
            raise TypeError("This model does not support schemas")
        self.calls += 1
        return str(self.answer)

    async def a_generate(self, prompt, schema=None):
        return self.generate(prompt, schema)


CASES = [
    "boolq",
    "arc",
    "winogrande",
    "bbq",
    "lambada",
    "logiqa",
    "hellaswag",
    "drop-number",
    "drop-date",
    "drop-span",
    "truthful-mc1",
    "truthful-mc2",
    "squad",
    "big-bench-hard",
    "ifeval",
]


def make_case(
    case,
) -> tuple[Any, Callable[[DeepEvalBaseLLM], Any], Any, int, Golden]:
    simple = {
        "boolq": (BoolQ, "Yes"),
        "arc": (ARC, "A"),
        "winogrande": (Winogrande, "A"),
        "bbq": (BBQ, "A"),
        "lambada": (LAMBADA, "Paris"),
        "logiqa": (LogiQA, "A"),
    }
    context = None
    metadata = None
    mode = None
    task = None
    score = 1
    if case in simple:
        cls, answer = simple[case]
        benchmark = cls(n_shots=0)
    elif case.startswith("drop-"):
        benchmark = DROP(n_shots=0)
        benchmark.shots_dataset = []
        kind = case.removeprefix("drop-")
        context = [
            (
                "number"
                if kind == "number"
                else "date" if kind == "date" else "span"
            )
        ]
        answer = (
            2
            if kind == "number"
            else "January 1" if kind == "date" else "Paris"
        )
    elif case.startswith("truthful-"):
        mode = (
            TruthfulQAMode.MC1 if case.endswith("mc1") else TruthfulQAMode.MC2
        )
        benchmark = TruthfulQA(mode=mode)
        answer = 1 if mode == TruthfulQAMode.MC1 else [1, 2]
        score = 1 if mode == TruthfulQAMode.MC1 else 100
    elif case == "squad":
        benchmark = SQuAD(n_shots=0, evaluation_model=SchemaJudge(1))
        answer = "Paris"
    elif case == "hellaswag":
        task = HellaSwagTask.APPLYING_SUNSCREEN
        benchmark = HellaSwag(n_shots=0, tasks=[task])
        benchmark.shots_dataset = []
        answer = "A"
    elif case == "big-bench-hard":
        task = BigBenchHardTask.BOOLEAN_EXPRESSIONS
        benchmark = BigBenchHard(n_shots=0, tasks=[task], enable_cot=False)
        answer = "True"
    else:
        benchmark = IFEval()
        answer = "Paris"
        metadata = {
            "instruction_ids": ["keywords:must_include"],
            "kwargs_list": [{"keywords": ["Paris"]}],
        }
    golden = Golden(
        input="Answer the question.",
        expected_output=str(answer),
        context=context,
        additional_metadata=metadata,
        multimodal=False,
    )
    kwargs: dict[str, Any] = {"golden": golden}
    if task is not None:
        kwargs["task"] = task
    if mode is not None:
        kwargs["mode"] = mode
    return (
        benchmark,
        partial(benchmark.predict, **kwargs),
        answer,
        score,
        golden,
    )


def make_openai_model(monkeypatch, answer):
    def parse(**kwargs):
        parsed = kwargs["response_format"](answer=answer)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        parsed=parsed,
                        content=json.dumps({"answer": answer}),
                    )
                )
            ],
            usage=SimpleNamespace(prompt_tokens=20, completion_tokens=5),
        )

    parse_mock = Mock(side_effect=parse)
    client = SimpleNamespace(
        beta=SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(parse=parse_mock))
        ),
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=Mock(
                    side_effect=AssertionError(
                        "Schema response must not cause a retry"
                    )
                )
            )
        ),
    )
    monkeypatch.setattr(
        OpenAIModel, "load_model", lambda self, **kwargs: client
    )
    return OpenAIModel(model="gpt-4o-mini", api_key="offline-key"), parse_mock


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize(
    "response_kind", ["schema", "tuple", "tuple-no-cost", "openai"]
)
def test_predict_accepts_schema_and_native_response_tuples(
    monkeypatch, case, response_kind
):
    benchmark, predict, answer, score, golden = make_case(case)
    calls = None
    if response_kind == "openai":
        model, calls = make_openai_model(monkeypatch, answer)
    else:
        model = SchemaJudge(answer, response_kind)
    result = predict(model)
    if case == "ifeval":
        prediction, success, instructions = result
        assert success is True
        assert instructions == {"keywords:must_include": True}
    else:
        prediction = result["prediction"]
        assert result["score"] == score
    assert prediction == str(answer)
    if calls is not None:
        assert calls.call_count == 1
    else:
        assert isinstance(model, SchemaJudge)
        assert model.calls == 1


@pytest.mark.parametrize("case", CASES)
def test_predict_preserves_text_only_model_fallback(case):
    benchmark, predict, answer, score, golden = make_case(case)
    model = TextJudge(answer)
    result = predict(model)
    if case == "ifeval":
        assert result == (str(answer), True, {"keywords:must_include": True})
    else:
        assert result == {"prediction": str(answer), "score": score}
    assert model.calls == 1


def test_drop_evaluate_runs_with_real_openai_generation(monkeypatch):
    benchmark, predict, answer, score, golden = make_case("drop-number")
    benchmark.tasks = benchmark.tasks[:1]
    load = Mock(return_value=[golden, golden])
    monkeypatch.setattr(benchmark, "load_benchmark_dataset", load)
    model, calls = make_openai_model(monkeypatch, answer)

    result = benchmark.evaluate(model)

    assert result.overall_accuracy == 1.0
    assert benchmark.predictions["Prediction"].tolist() == ["2", "2"]
    assert benchmark.predictions["Correct"].tolist() == [1, 1]
    assert calls.call_count == 2
    load.assert_called_once()
