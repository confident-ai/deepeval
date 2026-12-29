import json
from pathlib import Path

import pytest

from deepeval.cli.generate.utils import load_contexts_file, load_goldens_file

# Windows PowerShell 5.1 and some editors start UTF-8 files with a BOM.


def test_load_contexts_file_accepts_utf8_bom(tmp_path: Path):
    contexts_file = tmp_path / "contexts.json"
    contexts_file.write_text(json.dumps([["café"]]), encoding="utf-8-sig")

    assert load_contexts_file(contexts_file) == [["café"]]


@pytest.mark.parametrize(
    "file_name, text",
    [
        ("goldens.json", '[{"input": "café"}]'),
        ("goldens.jsonl", '{"input": "café"}\n'),
    ],
)
def test_load_goldens_file_accepts_utf8_bom(
    tmp_path: Path, file_name: str, text: str
):
    goldens_file = tmp_path / file_name
    goldens_file.write_text(text, encoding="utf-8-sig")

    goldens = load_goldens_file(goldens_file)

    assert [golden.input for golden in goldens] == ["café"]
