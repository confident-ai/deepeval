import asyncio
from io import StringIO

import pytest
from rich import get_console
from rich.console import Console

from deepeval import evaluate
from deepeval.evaluate.configs import AsyncConfig, CacheConfig, DisplayConfig
from deepeval.evaluate.execute import e2e
from deepeval.metrics import ExactMatchMetric, indicator
from deepeval.test_case import LLMTestCase


@pytest.mark.parametrize("mode", ["single", "grouped", "sync", "async"])
def test_verbose_metric_does_not_reenter_notebook_display(
    monkeypatch, capsys, mode
):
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
                show_indicator=True, print_results=False
            ),
            cache_config=CacheConfig(use_cache=False, write_cache=False),
        )
        assert result.test_results[0].success

    assert capsys.readouterr().out.count("Exact Match Verbose Logs") == 1


def test_terminal_progress_still_redirects_verbose_output(monkeypatch):
    stream = StringIO()
    console = Console(file=stream, force_terminal=True, force_jupyter=False)
    monkeypatch.setattr(indicator, "Console", lambda **kwargs: console)
    metric = ExactMatchMetric(verbose_mode=True)
    case = LLMTestCase(input="question", actual_output="A", expected_output="A")

    assert metric.measure(case) == 1.0
    assert "Exact Match Verbose Logs" in stream.getvalue()
