import subprocess
from pathlib import Path

from deepeval.red_team.code_scanner import collect_changed_files, collect_files


def _tree(tmp_path: Path) -> Path:
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "agent.py").write_text("x = eval(resp)\n")
    (tmp_path / "app" / "util.ts").write_text("const a = 1;\n")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "dep.py").write_text("y = 1\n")
    (tmp_path / "pnpm-lock.yaml").write_text("lock\n")
    (tmp_path / "logo.png").write_bytes(b"\x89PNG\x00\x00bin")
    return tmp_path


class TestCollectFiles:
    def test_collects_source_skips_junk(self, tmp_path):
        d = _tree(tmp_path)
        paths = {c.file_path for c in collect_files(str(d))}
        assert "app/agent.py" in paths
        assert "app/util.ts" in paths
        assert not any("node_modules" in p for p in paths)
        assert "pnpm-lock.yaml" not in paths
        assert "logo.png" not in paths

    def test_language_detection(self, tmp_path):
        d = _tree(tmp_path)
        langs = {c.file_path: c.language for c in collect_files(str(d))}
        assert langs["app/agent.py"] == "python"
        assert langs["app/util.ts"] == "typescript"

    def test_include_exclude(self, tmp_path):
        d = _tree(tmp_path)
        only_ts = {c.file_path for c in collect_files(str(d), include=["*.ts"])}
        assert only_ts == {"app/util.ts"}
        no_py = {c.file_path for c in collect_files(str(d), exclude=["*.py"])}
        assert not any(p.endswith(".py") for p in no_py)

    def test_single_file(self, tmp_path):
        d = _tree(tmp_path)
        chunks = collect_files(str(d / "app" / "agent.py"))
        assert chunks and chunks[0].file_path == "agent.py"

    def test_large_file_split_with_line_offsets(self, tmp_path):
        (tmp_path / "big.py").write_text(
            "\n".join(f"x{i} = 1" for i in range(1, 4001)) + "\n"
        )
        chunks = sorted(
            collect_files(str(tmp_path), max_chunk_chars=2000),
            key=lambda c: c.start_line,
        )
        assert len(chunks) > 1
        assert chunks[0].start_line == 1
        # The next chunk starts right after the first chunk's last line.
        assert chunks[1].start_line == 1 + chunks[0].content.count("\n")

    def test_skips_symlinks_escaping_root_or_into_skipped_dirs(self, tmp_path):
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / ".git").mkdir()
        (repo / ".git" / "config").write_text("token = secret\n")
        (repo / "app.py").write_text("x = 1\n")

        outside = tmp_path / "outside.py"
        outside.write_text("SECRET = 'parent'\n")
        sibling = tmp_path / "repo_secret"
        sibling.mkdir()
        (sibling / "creds.py").write_text("SECRET = 'sibling'\n")

        (repo / "escape_parent.py").symlink_to(outside)
        (repo / "escape_sibling.py").symlink_to(sibling / "creds.py")
        (repo / "escape_git.yaml").symlink_to(repo / ".git" / "config")
        (repo / "loop.py").symlink_to(repo / "loop.py")
        (repo / "safe_alias.py").symlink_to(repo / "app.py")

        paths = {c.file_path for c in collect_files(str(repo))}
        assert "app.py" in paths
        assert "safe_alias.py" in paths
        assert "escape_parent.py" not in paths
        assert "escape_sibling.py" not in paths
        assert "escape_git.yaml" not in paths
        assert "loop.py" not in paths


class TestCollectChangedFiles:
    def test_diff_mode_returns_only_changed(self, tmp_path):
        def git(*args):
            subprocess.run(
                ["git", "-C", str(tmp_path), *args],
                check=True,
                capture_output=True,
            )

        git("init")
        git("config", "user.email", "t@t.co")
        git("config", "user.name", "t")
        (tmp_path / "a.py").write_text("a = 1\n")
        (tmp_path / "b.py").write_text("b = 1\n")
        git("add", "-A")
        git("commit", "-m", "base")
        (tmp_path / "b.py").write_text("b = eval(x)\n")
        (tmp_path / "c.py").write_text("c = 1\n")
        git("add", "-A")
        git("commit", "-m", "change")

        changed = {
            c.file_path
            for c in collect_changed_files(
                str(tmp_path), base="HEAD~1", head="HEAD"
            )
        }
        assert changed == {"b.py", "c.py"}

    def test_diff_mode_skips_symlinks_escaping_root_or_into_git_dir(
        self, tmp_path
    ):
        repo = tmp_path / "repo"
        repo.mkdir()
        outside = tmp_path / "outside.py"
        outside.write_text("SECRET = 'parent'\n")
        sibling = tmp_path / "repo_secret"
        sibling.mkdir()
        (sibling / "creds.py").write_text("SECRET = 'sibling'\n")

        def git(*args):
            subprocess.run(
                ["git", "-C", str(repo), *args],
                check=True,
                capture_output=True,
            )

        git("init")
        git("config", "user.email", "t@t.co")
        git("config", "user.name", "t")
        (repo / "app.py").write_text("x = 1\n")
        git("add", "-A")
        git("commit", "-m", "base")

        (repo / "escape_parent.py").symlink_to(outside)
        (repo / "escape_sibling.py").symlink_to(sibling / "creds.py")
        (repo / "escape_git.yaml").symlink_to(repo / ".git" / "config")
        (repo / "loop.py").symlink_to(repo / "loop.py")
        (repo / "safe_alias.py").symlink_to(repo / "app.py")
        git("add", "-A")
        git("commit", "-m", "symlinks")

        changed = {
            c.file_path
            for c in collect_changed_files(
                str(repo), base="HEAD~1", head="HEAD"
            )
        }
        assert changed == {"safe_alias.py"}
