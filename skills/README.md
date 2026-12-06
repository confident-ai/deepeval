# BenchEval Skills

Agent Skills that teach coding assistants how to add BenchEval evaluations,
generate datasets, instrument applications with tracing, and iterate on AI
applications using eval results.

## Skills

| Skill | Description |
| --- | --- |
| [bencheval](./bencheval) | Main BenchEval skill for adding evals to AI apps, generating or reusing datasets, creating pytest eval suites, enabling tracing, sending results to Confident AI, and iterating on failures. |
| [bencheval-otel](./bencheval-otel) | Instrument any app with raw OpenTelemetry so traces export to Confident AI's Observatory — no bencheval package required. Covers the confident.* span/trace attributes and the OTLP endpoint. |
| [bencheval-tracing](./bencheval-tracing) | Instrument an AI app with BenchEval's native tracing — @observe, span types, tags/metadata, and the framework / model / vector-DB integration index — so traces reach Confident AI. |

## Installation

### For Claude.ai (Web)

1. Download the `skills/bencheval` folder from this repository.
2. Zip the folder.
3. In Claude.ai, navigate to **Settings > Capabilities > Skills**.
4. Click **Upload skill** and select your zipped folder.

### For Claude Code (Local CLI)

Download or clone the `skills/bencheval` folder inside the skills folder and place it directly into your local project's skills directory:

```bash
mkdir -p .claude/skills/
cp -r path/to/downloaded/bencheval .claude/skills/
```

### Cursor Plugin

This repository includes a Cursor plugin manifest that points to `./skills/`.
When installed as a plugin, Cursor can discover the `bencheval` skill directly.

### skills CLI

Install the skill with a skills-compatible installer:

```bash
npx skills add confident-ai/bencheval --skill "bencheval"
```

### Manual Copy

Copy or symlink `skills/bencheval` into your agent's skills directory.

## Prerequisites

For local evals, install BenchEval in the target project:

```bash
pip install -U bencheval
```

For hosted reports, traces, production monitoring, or online evals, connect
BenchEval to Confident AI:

```bash
bencheval login
```
