"""TUI for inspecting saved test runs. CLI entry: `bencheval inspect [PATH]`.

`path` is either a `test_run_*.json` file or a SQLite source
`<path>/bencheval.db[#<run_id>]` (see `bencheval.sqlite_store`).
"""


def run_inspect(path: str) -> None:
    # Lazy imports keep `import bencheval.inspect` free of Textual /
    # pyperclip until the user actually invokes the TUI.
    from bencheval.inspect.app import InspectApp
    from bencheval.inspect.loader import load_test_run

    traces = load_test_run(path)
    InspectApp(traces=traces, source_path=path).run()
