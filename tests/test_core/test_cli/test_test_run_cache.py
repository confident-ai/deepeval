"""Regression test for CLI cache preservation on invalid path.

Bug: `deepeval test run <invalid_path>` deleted temp cache files before
validating the path, destroying cached state even though pytest never ran.

Fix: Validate path first, then delete temp files.
"""
from __future__ import annotations

import json
from pathlib import Path
from typer.testing import CliRunner

from deepeval.cli.main import app as cli_app
from deepeval.test_run.test_run import TEMP_FILE_PATH
from deepeval.test_run.cache import TEMP_CACHE_FILE_NAME


def _write_temp_files(hidden_dir: Path, run_data: dict = None, cache_data: dict = None):
    """Write temp files with test data to simulate existing cached state."""
    run_file = hidden_dir / ".temp_test_run_data.json"
    cache_file = hidden_dir / ".temp-deepeval-cache.json"

    if run_data is None:
        run_data = {"test_run_id": "test-123", "some_data": "preserved"}
    if cache_data is None:
        cache_data = {"cached_key": "cached_value"}

    run_file.write_text(json.dumps(run_data), encoding="utf-8")
    cache_file.write_text(json.dumps(cache_data), encoding="utf-8")

    return run_file, cache_file


def _read_temp_files(hidden_dir: Path):
    """Read temp files and return their content."""
    run_file = hidden_dir / ".temp_test_run_data.json"
    cache_file = hidden_dir / ".temp-deepeval-cache.json"

    run_content = None
    cache_content = None

    if run_file.exists():
        run_content = json.loads(run_file.read_text(encoding="utf-8"))
    if cache_file.exists():
        cache_content = json.loads(cache_file.read_text(encoding="utf-8"))

    return run_content, cache_content


def test_invalid_path_preserves_temp_cache_files(tmp_path, hidden_store_dir):
    """Invalid test path should NOT delete temp cache files."""
    runner = CliRunner()

    # Setup: write temp files simulating existing cached state
    _write_temp_files(hidden_store_dir)

    # Verify files exist before test
    run_content, cache_content = _read_temp_files(hidden_store_dir)
    assert run_content is not None
    assert cache_content is not None

    # Run CLI with invalid path
    result = runner.invoke(
        cli_app,
        ["test", "run", "nonexistent_file.py"],
    )

    # Should exit with error (path validation failed)
    assert result.exit_code != 0

    # Temp files should STILL exist (not deleted)
    run_content_after, cache_content_after = _read_temp_files(hidden_store_dir)
    assert run_content_after is not None, "Temp run file should be preserved"
    assert cache_content_after is not None, "Temp cache file should be preserved"

    # Content should be unchanged
    assert run_content_after == run_content
    assert cache_content_after == cache_content


def test_valid_path_cleans_temp_files(tmp_path, hidden_store_dir):
    """Valid test path should delete temp files before running pytest."""
    runner = CliRunner()

    # Create a valid test file
    test_file = tmp_path / "valid_test.py"
    test_file.write_text("def test_pass():\n    assert True\n", encoding="utf-8")

    # Setup: write temp files
    _write_temp_files(hidden_store_dir)

    # Run CLI with valid path - use --ignore-errors to avoid pytest failures
    # We just need to verify temp files are deleted, not that pytest succeeds
    result = runner.invoke(
        cli_app,
        ["test", "run", str(test_file), "--ignore-errors"],
    )

    # Temp files should be deleted (cleaned up before pytest runs)
    run_content, cache_content = _read_temp_files(hidden_store_dir)
    # Files should not exist after valid path triggers cleanup
    assert run_content is None, "Temp run file should be deleted for valid path"
    assert cache_content is None, "Temp cache file should be deleted for valid path"