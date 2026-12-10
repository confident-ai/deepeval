import json

import pytest
from typer.testing import CliRunner

import deepeval.cli.red_team.scan as scan_cli
from deepeval.cli.main import app
import deepeval.red_team.code_scanner.code_scanner as cs_module
from deepeval.red_team.code_scanner import CodeFinding, CodeFindingsList


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def scan_dir(tmp_path):
    (tmp_path / "agent.py").write_text("x = eval(resp)\n")
    return str(tmp_path)


@pytest.fixture(autouse=True)
def mock_llm(monkeypatch):
    # No real model, no real LLM call.
    monkeypatch.setattr(scan_cli, "load_model", lambda spec: object())
    monkeypatch.setattr(cs_module, "initialize_model", lambda m: (m, False))
    monkeypatch.setattr(
        cs_module,
        "generate",
        lambda *a, **k: CodeFindingsList(
            findings=[
                CodeFinding(
                    filePath="agent.py",
                    lineStart=2,
                    vulnerability="Unexpected Code Execution",
                    vulnerabilityType="eval_usage",
                    severity="high",
                    reason="eval on input",
                    recommendation="use ast.literal_eval",
                )
            ]
        ),
    )


class TestScanCli:
    def test_json_and_exit_code(self, runner, scan_dir):
        r = runner.invoke(
            app, ["red-team", "--scan", scan_dir, "--format", "json"]
        )
        assert r.exit_code == 1  # findings present -> CI-failing
        assert json.loads(r.stdout)[0]["vulnerabilityType"] == "eval_usage"

    def test_markdown_default(self, runner, scan_dir):
        r = runner.invoke(app, ["red-team", "--scan", scan_dir])
        assert "DeepTeam Code" in r.stdout

    def test_min_severity_filters(self, runner, scan_dir):
        r = runner.invoke(
            app,
            [
                "red-team",
                "--scan",
                scan_dir,
                "--min-severity",
                "critical",
                "--format",
                "json",
            ],
        )
        assert r.exit_code == 0
        assert json.loads(r.stdout) == []

    def test_no_fail_flag(self, runner, scan_dir):
        r = runner.invoke(
            app, ["red-team", "--scan", scan_dir, "--no-fail-on-findings"]
        )
        assert r.exit_code == 0

    def test_output_file(self, runner, scan_dir, tmp_path):
        out = str(tmp_path / "out.sarif")
        runner.invoke(
            app,
            [
                "red-team",
                "--scan",
                scan_dir,
                "--format",
                "sarif",
                "--output",
                out,
            ],
        )
        with open(out) as f:
            assert json.load(f)["version"] == "2.1.0"

    def test_bad_format(self, runner, scan_dir):
        r = runner.invoke(
            app, ["red-team", "--scan", scan_dir, "--format", "xml"]
        )
        assert r.exit_code != 0

    def test_comment_flag_posts_findings(self, runner, scan_dir, monkeypatch):
        import deepeval.red_team.code_scanner as pkg

        calls = []
        monkeypatch.setattr(
            pkg,
            "post_pr_comments",
            lambda findings, **_: calls.append(findings),
        )
        r = runner.invoke(
            app,
            [
                "red-team",
                "--scan",
                scan_dir,
                "--comment",
                "--no-fail-on-findings",
            ],
        )
        assert r.exit_code == 0
        assert len(calls) == 1 and len(calls[0]) == 1

    def test_scan_fails_when_every_batch_errors(
        self, runner, scan_dir, monkeypatch
    ):
        def boom(*a, **k):
            raise RuntimeError("401 invalid api key")

        monkeypatch.setattr(cs_module, "generate", boom)
        r = runner.invoke(
            app,
            ["red-team", "--scan", scan_dir, "--no-fail-on-findings"],
        )
        # Nothing was scanned, so this must not read as a clean pass.
        assert r.exit_code == 1
        assert "No vulnerabilities found" not in r.stdout
        assert "401 invalid api key" in r.stderr

    @pytest.mark.parametrize(
        "flags, exit_code",
        [([], 1), (["--no-fail-on-findings"], 0)],
    )
    def test_partly_failed_scan_with_no_findings(
        self, runner, tmp_path, monkeypatch, flags, exit_code
    ):
        (tmp_path / "a.py").write_text("a = 1\n")
        (tmp_path / "b.py").write_text("b = 2\n")
        # One batch per file, so one can fail while the other finds nothing.
        monkeypatch.setattr(
            cs_module.CodeScanner,
            "_make_batches",
            lambda self, chunks: [[c] for c in chunks],
        )
        calls = {"n": 0}

        def first_fails(*a, **k):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("429 rate limited")
            return CodeFindingsList(findings=[])

        monkeypatch.setattr(cs_module, "generate", first_fails)
        r = runner.invoke(app, ["red-team", "--scan", str(tmp_path), *flags])
        assert calls["n"] == 2
        assert "1 of 2 batch(es) failed" in r.stderr
        # The report for the part that was scanned is still written.
        assert "No vulnerabilities found" in r.stdout
        # Under the default CI gate an incomplete scan must not pass.
        assert r.exit_code == exit_code

    def test_empty_scan_still_passes(self, runner, tmp_path):
        r = runner.invoke(app, ["red-team", "--scan", str(tmp_path)])
        assert r.exit_code == 0
        assert "No vulnerabilities found" in r.stdout
