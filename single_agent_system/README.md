# Single-Agent System

A small, runnable Python project for learning the Week 7 single-agent concepts:
tool calling, a bounded reason-act-observe loop, local knowledge retrieval,
safe calculation, persistent SQLite memory, and human approval for side effects.

The project uses only the Python standard library. The model endpoint is
OpenAI-compatible; set an API key and model before starting the CLI.
For clarity, the agent loop is implemented directly rather than with LangGraph;
MCP integration is not included in this starter project.

## Requirements

- Python 3.11 or newer
- An API key for an OpenAI-compatible chat-completions endpoint
- Network access to that endpoint

## Quick start (PowerShell)

From `C:\ANSAR_7\single_agent_system`:

```powershell
$env:PYTHONPATH = "$PWD\src"
$env:OPENAI_API_KEY = "your-key"
$env:OPENAI_MODEL = "gpt-4o-mini"
python -m single_agent
```

`OPENAI_BASE_URL` defaults to `https://api.openai.com/v1`. To use another
compatible service, set the base URL, model, and API key provided by that
service. Do not put credentials in source files or commit them.

Ask questions at the `You:` prompt. Type `exit` or `quit` to end the session.
Agent state is local to each conversation; approved memories persist in
`data\memory.sqlite3`. Approved reports are written under `reports\`.

## Example

```text
You: Search the knowledge base for tool safety and calculate 17 * 23.
Agent: The knowledge base recommends validating each tool call ... 17 * 23 = 391.
```

For an action that needs approval, the CLI displays the exact tool and arguments.
Only entering `y` or `yes` executes that exact action. Any other response denies
it. The approval check is enforced by the application, not by the model.

## Tools

| Tool | Purpose | Approval |
|---|---|---|
| `search_knowledge` | Keyword-search local Markdown files in `knowledge\`. | No |
| `calculate` | Evaluate bounded arithmetic without Python `eval`. | No |
| `recall_memory` | Retrieve relevant notes for the current local user. | No |
| `save_memory` | Save a user-provided note in SQLite. | Yes |
| `forget_memory` | Delete all saved notes for the current local user. | Yes |
| `create_report` | Write a Markdown report under `reports\`. | Yes |

Memory and reports are local to this project by default. This is a learning
implementation, not a production security boundary. Production deployments
should add authentication, tenant isolation, secret management, audit logging,
rate limits, durable approval records, stronger retrieval, and operational
monitoring.

## Project layout

```text
single_agent_system/
  knowledge/       Sample local reference material
  reports/         Destination for approved generated reports
  src/single_agent/
    agent.py       Bounded model/tool loop and approval gate
    config.py      Environment-based endpoint configuration
    llm.py         OpenAI-compatible HTTP client
    memory.py      Persistent, user-scoped SQLite memory
    tools.py       Tool schemas, validation, and implementations
  tests/           Offline unit tests (no API key required)
```

## Run tests

```powershell
$env:PYTHONPATH = "$PWD\src"
python -m unittest discover -s tests -v
```

Alternatively, install the project in editable mode with `python -m pip install
-e .` and run the commands without setting `PYTHONPATH`.


## Configuration

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | Required | Secret key for the model endpoint. |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | API root, without `/chat/completions`. |
| `OPENAI_MODEL` | `gpt-4o-mini` | Chat model that supports function/tool calling. |
| `AGENT_MAX_STEPS` | `8` | Maximum model turns per user request (1-20). |
| `AGENT_USER_ID` | `local-user` | Local memory scope for this CLI profile. |

## Design notes

- The model proposes tool calls; the application validates and executes them.
- Tool calls, model turns, and input sizes are bounded.
- Tool output and retrieved documents are untrusted data, not policy.
- Local memory retrieval is keyword-based and scoped by user ID; it is not a
  vector database.
- Save, forget, and report-writing actions require an explicit interactive
  approval. Approval is tied to the exact displayed arguments.
- The calculator parses a restricted arithmetic AST and never calls `eval`.
- No conversation transcript is persisted by default.
