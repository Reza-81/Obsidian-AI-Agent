"""Command-line chat interface for the Obsidian ReAct agent."""

from __future__ import annotations

import asyncio
import sys

from llama_index.core import Settings
from llama_index.core.agent.workflow.react_agent import ReActAgent
from llama_index.core.agent.workflow.workflow_events import AgentOutput
from llama_index.core.memory import ChatMemoryBuffer

from indexing import build_or_load_index
from models import configure_models
from settings import Config, load_config
from setup_langfuse import setup_langfuse
from tools import build_toolkit


def create_agent(cfg: Config, verbose: bool = False) -> ReActAgent:
    """Instantiate a ReAct agent wired to the Obsidian toolset."""
    setup_langfuse()  # optional tracing; no-op without Langfuse credentials
    configure_models(cfg)
    index = build_or_load_index(cfg)

    tools = build_toolkit(index)

    return ReActAgent(
        tools=tools,
        llm=Settings.llm,
        streaming=True,
        verbose=verbose,
    )


def make_memory(cfg: Config) -> ChatMemoryBuffer:
    """Create a chat memory buffer sized from the configuration."""
    memory_tokens = (cfg.model or {}).get("memory_tokens", 3000)
    return ChatMemoryBuffer.from_defaults(token_limit=memory_tokens)


async def chat_loop(agent: ReActAgent, memory: ChatMemoryBuffer) -> None:
    """Async REPL to chat with the agent."""
    ctx = None
    print("Obsidian ReAct agent ready. Type 'exit' to quit.")
    loop = asyncio.get_event_loop()

    while True:
        try:
            user_input = await loop.run_in_executor(None, lambda: input("You> ").strip())
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            return

        if user_input.lower() in {"exit", "quit"}:
            print("Bye.")
            return
        if not user_input:
            continue

        handler = agent.run(user_msg=user_input, memory=memory, ctx=ctx)

        try:
            result: AgentOutput = await handler  # type: ignore[assignment]
        except Exception as exc:  # noqa: BLE001 - surface agent errors to the user
            print(f"Agent> [error] {exc}")
            continue

        ctx = handler.ctx
        message = (result.response.content or "").strip() if result.response else ""
        if not message:
            message = str(result)
        print(f"Agent> {message}")


def main(argv: list[str] | None = None) -> int:
    """Entry point for the CLI."""
    args = list(argv if argv is not None else sys.argv[1:])
    cfg = load_config()
    verbose = "--verbose" in args
    agent = create_agent(cfg, verbose=verbose)
    try:
        asyncio.run(chat_loop(agent, make_memory(cfg)))
    except KeyboardInterrupt:
        print("\nBye.")
    return 0


if __name__ == "__main__":
    sys.exit(main())