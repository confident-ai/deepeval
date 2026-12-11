# Evaluating a web research agent on the WebRouter MCP server

This example evaluates an agent that answers a question with live web tools
from the [WebRouter](https://github.com/Nimbleway/webrouter) MCP server, run
locally over stdio. It mirrors [`examples/mcp_evaluation`](../../mcp_evaluation),
with a server you can start without an account.

The agent gets the server's `search` and `extract` tools. The expected path is
to search, then read the official page before answering. DeepEval scores the
run with two metrics:

- `MCPUseMetric`: whether the agent picked suitable MCP tools and arguments for the question.
- `ToolCorrectnessMetric` with `threshold=1.0` and `should_consider_ordering=True`: passes only when the agent called `search` and then `extract`.

## Setup

```bash
pip install deepeval "webrouter>=0.17" mcp openai
export OPENAI_API_KEY=...   # used by the agent and the DeepEval judge
```

WebRouter's `search` and `extract` need no API key. The script passes only
`PATH` and `HOME` to the server process, so your OpenAI key and other variables
in the shell stay with the agent. The server still reads a `.env` in its
working directory or user config directory; if that holds keys for paid search
backends, WebRouter uses them and that provider bills you. See the
[WebRouter MCP server docs](https://docs.webrouter.net/mcp-server).

## Run

```bash
python evaluate.py
```

To check the MCP wiring without any model or key, run a fixed
search-then-extract plan and print the tool calls:

```bash
python evaluate.py --dry-run
```

Each tool result stored on the test case is cut to 2,000 characters, since
`MCPUseMetric` puts the calls into the judge prompt. Change
`RESULT_EXCERPT_CHARS`, `QUESTION` or `AGENT_MODEL` at the top of the script to
try your own task.
