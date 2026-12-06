from pathlib import Path
from unittest.mock import patch

import pytest

from bencheval import evaluate
from bencheval.dataset import EvaluationDataset, Golden
from bencheval.evaluate import AsyncConfig, CacheConfig, DisplayConfig
from bencheval.evaluate.console_report import EvaluationConsoleReport
from bencheval.metrics import ExactMatchMetric
from bencheval.test_case import LLMTestCase
from bencheval.test_run.test_run import TestRunResultDisplay as RunResultDisplay
from bencheval.tracing import observe, update_current_trace


def _run_evaluate(display_config: DisplayConfig, run_async: bool = False):
    evaluate(
        test_cases=[
            LLMTestCase(
                input="Capital of France?",
                actual_output="Paris",
                expected_output="Paris",
            )
        ],
        metrics=[ExactMatchMetric()],
        async_config=AsyncConfig(run_async=run_async),
        display_config=display_config,
    )


def _run_evals_iterator(display_config: DisplayConfig):
    @observe()
    def app(value):
        update_current_trace(
            input=value, output="Paris", expected_output="Paris"
        )
        return "Paris"

    dataset = EvaluationDataset(
        goldens=[Golden(input="Capital of France?", expected_output="Paris")]
    )
    for golden in dataset.evals_iterator(
        metrics=[ExactMatchMetric()],
        display_config=display_config,
        cache_config=CacheConfig(write_cache=False, use_cache=False),
    ):
        app(golden.input)


@pytest.mark.parametrize(
    "run",
    [
        _run_evaluate,
        lambda config: _run_evaluate(config, run_async=True),
        _run_evals_iterator,
    ],
    ids=["evaluate", "evaluate-async", "evals_iterator"],
)
@pytest.mark.parametrize("file_type", ["md", "html"])
def test_report_export_does_not_depend_on_print_results(
    tmp_path: Path, file_type: str, run
):
    run(
        DisplayConfig(
            print_results=False,
            show_indicator=False,
            file_type=file_type,
            file_output_dir=str(tmp_path),
        )
    )

    assert len(list(tmp_path.glob(f"*.{file_type}"))) == 1


@pytest.mark.parametrize(
    "run",
    [_run_evaluate, _run_evals_iterator],
    ids=["evaluate", "evals_iterator"],
)
def test_terminal_report_uses_display_option(run):
    with patch.object(
        EvaluationConsoleReport, "render_to_terminal", autospec=True
    ) as render:
        run(
            DisplayConfig(
                show_indicator=False,
                display_option=RunResultDisplay.FAILING,
            )
        )

    render.assert_called_once()
    assert render.call_args.kwargs["display_option"] == RunResultDisplay.FAILING
