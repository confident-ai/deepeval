import pytest

from deepeval.benchmarks.big_bench_hard.template import BigBenchHardTemplate
from deepeval.benchmarks.tasks import BigBenchHardTask


@pytest.mark.parametrize("enable_cot", [False, True])
@pytest.mark.parametrize("n_shots", range(4))
def test_snarks_preserves_both_description_paragraphs_and_shot_count(
    enable_cot, n_shots
):
    prompt = BigBenchHardTemplate.generate_output(
        input="Held-out question",
        task=BigBenchHardTask.SNARKS,
        n_shots=n_shots,
        enable_cot=enable_cot,
    )

    description, *questions = prompt.split("\n\nQ: ")
    assert "According to Cambridge University Dictionary" in description
    assert len(questions) == n_shots + 1
    assert questions[-1] == "Held-out question\nA: "
