# Experimental features

These features run only with `DEEPEVAL_MODE=experimental` (or after `deepeval set-mode experimental`), and may change or break between releases. They are gated with `is_experimental()` from `deepeval/config/mode.py`; see [DeepEval mode](https://deepeval.com/docs/environment-variables#deepeval-mode).

| Feature | Where | Docs |
| --- | --- | --- |
| `panel_independence()`: how many independent judges a panel of metrics holds, against what the test cases alone explain; with expected verdicts, how often the judges are wrong together | `deepeval/evaluate/panel_independence.py` | [Panel Independence](https://deepeval.com/docs/evaluation-panel-independence) |
