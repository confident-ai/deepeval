import json

import pytest

from deepeval.dataset import ConversationalGolden, EvaluationDataset, Golden


@pytest.mark.parametrize("initial_kind", ["empty", "single", "conversation"])
@pytest.mark.parametrize("file_type", ["json", "jsonl"])
def test_failed_goldens_replacement_preserves_dataset(
    initial_kind, file_type, tmp_path
):
    if initial_kind == "single":
        original = [Golden.model_validate({"input": "Original"})]
    elif initial_kind == "conversation":
        original = [
            ConversationalGolden.model_validate({"scenario": "Original"})
        ]
    else:
        original = []
    dataset = EvaluationDataset(goldens=original)
    original_goldens = dataset.goldens
    original_mode = dataset._multi_turn

    with pytest.raises(TypeError, match="Your goldens must be instances"):
        setattr(
            dataset,
            "goldens",
            [
                ConversationalGolden.model_validate(
                    {"scenario": "Replacement"}
                ),
                object(),
            ],
        )

    assert dataset._multi_turn is original_mode
    assert dataset.goldens is original_goldens
    assert dataset.goldens == original
    added = (
        ConversationalGolden.model_validate({"scenario": "Added"})
        if original_mode
        else Golden.model_validate({"input": "Added"})
    )
    dataset.add_golden(added)
    assert dataset.goldens == [*original, added]

    path = dataset.save_as(file_type, str(tmp_path), file_name="goldens")
    with open(path, encoding="utf-8") as saved:
        rows = (
            json.load(saved)
            if file_type == "json"
            else [json.loads(line) for line in saved]
        )
    field = "scenario" if original_mode else "input"
    assert [row[field] for row in rows] == [
        getattr(golden, field) for golden in dataset.goldens
    ]
