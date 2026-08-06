# Obsidian Agent

A local, AI-powered assistant for your [Obsidian](https://obsidian.md) vault.
It builds a searchable vector index of your markdown notes and lets you chat
with a **ReAct agent** that can search, create, edit, rename, and manage notes —
all through natural language.

Everything runs **locally** against [LM Studio](https://lmstudio.ai) as the LLM
and embedding backend. No data leaves your machine.

---

## Features

- **Semantic search** over your vault using a Chroma vector index.
- **Conversational agent** (`ReActAgent` from LlamaIndex) grounded in your notes.
- **Note tools**: search, create, edit, rename (with `[[wikilink]]` updates),
  soft-delete, and daily notes.
- **Configurable providers** for the LLM and embeddings (LM Studio, Hugging Face,
  OpenAI).
- **Optional tracing** to [Langfuse](https://langfuse.com) for observability.
- **File watcher** that refreshes the index when notes change.

---

## Architecture

```mermaid
flowchart LR
    U[You / CLI] --> A[agent.py<br/>ReActAgent]
    A --> T[tools.py<br/>note operations]
    A --> L[LM Studio LLM]
    T --> V[(Obsidian vault)]
    U --> I[indexing.py<br/>vector index]
    I --> C[(Chroma)]
    C --> A
    L -.embeddings.-> I
    L -.response.-> U
```

- **`agent.py`** — CLI chat loop: builds the agent and runs a REPL.
- **`indexing.py`** — builds/loads the Chroma-backed vector index of your vault.
- **`models.py`** — wires the configured LLM and embedding model into LlamaIndex.
- **`lmstudio_api.py`** — LM Studio–compatible LLM and embedding clients.
- **`tools.py`** — the note-manipulation tools exposed to the agent.
- **`settings.py`** — typed configuration loader for `config.yaml`.
- **`setup_langfuse.py`** — optional Langfuse/debug tracing wiring.
- **`watcher.py`** — rebuilds the index when notes are modified.

---

## Requirements

- **Python 3.10+** (developed on 3.12)
- **LM Studio** running with the OpenAI-compatible server enabled on
  `localhost:1234` (model + embedding model loaded).

---

## Installation

```bash
# 1. Create and activate a virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Configure Langfuse tracing
cp .env.example .env   # then fill in your credentials
```

---

## Configuration

All configuration lives in **`config.yaml`**:

| Section      | Key                | Description                                        |
| ------------ | ------------------ | -------------------------------------------------- |
| (root)       | `vault_path`       | Absolute path to your Obsidian vault               |
| (root)       | `index_dir`        | Where the Chroma index is stored                   |
| `model`      | `provider`, `model`| LLM provider + model served by LM Studio           |
| `embeddings` | `provider`, `model_name` | Embedding model                         |
| `retrieval`  | `chunk_tokens`, `overlap_tokens` | Chunking params               |
| `crud`       | `confirm_destructive`, `quarantine_dir` | Note safety      |
| `server`     | `host`, `port`     | (Reserved for an optional API server)              |

---

## Usage

Start the chat interface:

```bash
python agent.py            # normal mode
python agent.py --verbose  # show LlamaIndex step-by-step debug output
```

Once running, you can ask things like:

- *"Find my notes about habit tracking."*
- *"Summarize everything I wrote about Rust this month."*
- *"Create a note called 'Reading List' with a subheading 'Books'."*
- *"Append this idea to my Projects weekly note."*
- *"Rename Projects/weekly to Projects/review."*
- *"Open today's daily note."*

Type `exit` or `quit` to leave.

### Index watcher

To keep the vector index up to date as you edit notes, run:

```bash
python watcher.py
```

---

## Observability

By default tracing is **off**. To enable [Langfuse](https://langfuse.com)
tracing, set the environment variables (see `.env.example`):

```bash
export LANGFUSE_PUBLIC_KEY=...
export LANGFUSE_SECRET_KEY=...
export LANGFUSE_BASE_URL=https://cloud.langfuse.com
```

The tracer degrades gracefully: if credentials are missing, the agent runs
normally and simply skips tracing.

---

## Roadmap

- Incremental index updates in `watcher.py` (currently a full rebuild).
- Optional HTTP server (see `server` config) exposing the agent via an API.
- Support for Obsidian canvas / attachments in the index.

---

## License

Add your preferred license here.