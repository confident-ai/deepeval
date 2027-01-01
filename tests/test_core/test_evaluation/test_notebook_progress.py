import asyncio
from importlib import import_module
from io import StringIO

import pytest
from rich import get_console
from rich.console import Console

from deepeval import assert_test, evaluate
from deepeval.evaluate.configs import AsyncConfig, CacheConfig, DisplayConfig
from deepeval.evaluate.execute import e2e
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ArenaGEval,
    ExactMatchMetric,
    FaithfulnessMetric,
    indicator,
)
from deepeval.test_case import (
    ArenaTestCase,
    Contestant,
    LLMTestCase,
    SingleTurnParams,
)
from tests.test_metrics.system_one_fakes import (
    ExplodingLLM,
    FakeSystemOneModel,
    ScriptedLLM,
    answer_everything,
)


@pytest.fixture
def notebook_display(monkeypatch):
    console = Console(force_jupyter=True)
    monkeypatch.setattr(indicator, "Console", lambda **kwargs: console)
    monkeypatch.setattr(get_console(), "is_jupyter", True)
    monkeypatch.setattr(e2e, "custom_console", console)
    # Exercise Rich's real stream redirection without requiring ipywidgets.
    monkeypatch.setattr("rich.live.Live.refresh", lambda self: None)

    publishing = False

    def publish(segments, text):
        # IPython's plain text publisher writes the display back to stdout.
        # Fail on reentry instead of waiting for Python's recursion limit.
        nonlocal publishing
        assert not publishing, "notebook display recursed through stdout"
        publishing = True
        try:
            print(text)
        finally:
            publishing = False

    monkeypatch.setattr("rich.jupyter.display", publish)
    return console


@pytest.mark.parametrize("mode", ["single", "grouped", "sync", "async"])
def test_verbose_metric_does_not_reenter_notebook_display(
    notebook_display, capsys, tmp_path, mode
):
    case = LLMTestCase(input="question", actual_output="A", expected_output="A")
    metric = ExactMatchMetric(verbose_mode=True)
    if mode == "grouped":
        asyncio.run(
            indicator.measure_metrics_with_indicator(
                [metric],
                case,
                cached_test_case=None,
                ignore_errors=False,
                skip_on_missing_params=False,
                show_indicator=True,
            )
        )
    elif mode == "single":
        metric.measure(case)
    else:
        result = evaluate(
            test_cases=[case],
            metrics=[metric],
            async_config=AsyncConfig(run_async=mode == "async"),
            display_config=DisplayConfig(
                show_indicator=True,
                print_results=False,
                results_folder=str(tmp_path),
            ),
            cache_config=CacheConfig(use_cache=False, write_cache=False),
        )
        assert result.test_results[0].success

    assert capsys.readouterr().out.count("Exact Match Verbose Logs") == 1


def test_verbose_sync_assertion_batches_metrics_in_notebook(
    notebook_display, capsys, monkeypatch, settings
):
    monkeypatch.setattr(settings, "DEEPEVAL_VERBOSE_MODE", True)
    judge = FakeSystemOneModel(answer_fn=answer_everything())
    metrics = [
        metric(
            model=ExplodingLLM(), system_one_model=judge, eval_mode="system_one"
        )
        for metric in (AnswerRelevancyMetric, FaithfulnessMetric)
    ]
    case = LLMTestCase(
        input="Where is the Eiffel Tower?",
        actual_output="Paris.",
        retrieval_context=["The Eiffel Tower stands in Paris."],
    )

    assert_test(test_case=case, metrics=metrics, run_async=False)

    assert len(judge.calls) == 1
    logs = capsys.readouterr().out
    for metric in metrics:
        assert logs.count(f"{metric.__name__} Verbose Logs") == 1


@pytest.mark.parametrize("run_async", [False, True])
def test_verbose_comparison_in_notebook(
    notebook_display, capsys, monkeypatch, run_async
):
    compare = import_module("deepeval.evaluate.compare")
    monkeypatch.setattr(compare, "custom_console", notebook_display)
    monkeypatch.setattr(compare, "wrap_up_experiment", lambda **kwargs: None)
    # Fix the otherwise random contestant names for the local judge.
    monkeypatch.setattr(
        "deepeval.metrics.arena_g_eval.arena_g_eval.format_arena_test_case",
        lambda *_: ("A versus B", {"A": "Bot A", "B": "Bot B"}),
    )
    metric = ArenaGEval(
        name="Quality",
        evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT],
        evaluation_steps=["Choose one contestant."],
        model=ScriptedLLM(
            [
                '{"winner":"A","reason":"chosen"}',
                '{"rewritten_reason":"Bot A wins"}',
            ]
        ),
        verbose_mode=True,
    )
    case = ArenaTestCase(
        contestants=[
            Contestant(
                name=f"Bot {answer}",
                test_case=LLMTestCase(input="question", actual_output=answer),
            )
            for answer in ("A", "B")
        ]
    )

    results = compare.compare(
        test_cases=[case],
        metric=metric,
        async_config=AsyncConfig(run_async=run_async),
        display_config=DisplayConfig(show_indicator=True),
    )

    assert results == {"Bot A": 1}
    assert capsys.readouterr().out.count(f"{metric.__name__} Verbose Logs") == 1


def test_terminal_progress_still_redirects_verbose_output(monkeypatch):
    stream = StringIO()
    console = Console(file=stream, force_terminal=True, force_jupyter=False)
    monkeypatch.setattr(indicator, "Console", lambda **kwargs: console)
    metric = ExactMatchMetric(verbose_mode=True)
    case = LLMTestCase(input="question", actual_output="A", expected_output="A")

    assert metric.measure(case) == 1.0
    assert "Exact Match Verbose Logs" in stream.getvalue()
