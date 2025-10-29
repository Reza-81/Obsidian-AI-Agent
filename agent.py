from __future__ import annotations

import asyncio
import sys
from typing import Tuple

from llama_index.core.agent.workflow.react_agent import ReActAgent
from llama_index.core.agent.workflow.workflow_events import AgentOutput
from llama_index.core.memory import ChatMemoryBuffer

from lmstudio_api import LMStudioLLM
from indexing import build_or_load_index
from settings import Config, load_config
from models import configure_models
from tools import build_toolkit


def _build_lmstudio_llm(cfg: Config) -> LMStudioLLM:
    """Create an OpenAI-compatible LLM client targeting LM Studio."""
    model_cfg = cfg.model or {}
    model_name = (
        model_cfg.get("model")
        or model_cfg.get("llm")
        or "lmstudio"
    )
    api_base = model_cfg.get("api_base") or "http://localhost:1234/v1"
    api_key = model_cfg.get("api_key") or "lm-studio"
    temperature = model_cfg.get("temperature", 0.2)
    context_window = model_cfg.get("context_window", 8192)
    fallback_model = model_cfg.get("fallback_model", "gpt-3.5-turbo")

    return LMStudioLLM(
        model=model_name,
        base_url=api_base,
        api_key=api_key,
        temperature=temperature,
        context_window=context_window,
        fallback_model=fallback_model,
    )


def create_agent(verbose: bool = False) -> Tuple[ReActAgent, ChatMemoryBuffer]:
    """Instantiate a ReAct agent wired to the Obsidian toolset."""
    cfg = load_config()
    configure_models(cfg)
    index = build_or_load_index(cfg)
    llm = _build_lmstudio_llm(cfg)
    tools = build_toolkit(index)

    memory_tokens = cfg.model.get("memory_tokens", 3000)
    memory = ChatMemoryBuffer.from_defaults(token_limit=memory_tokens)

    agent = ReActAgent(
        tools=tools,
        llm=llm,
        streaming=True,
        verbose=verbose,
    )
    return agent, memory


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
        except Exception as exc:
            print(f"Agent> [error] {exc}")
            continue

        ctx = handler.ctx
        message = (result.response.content or "").strip() if result.response else ""
        if not message:
            message = str(result)
        print(f"Agent> {message}")


def main(argv: list[str] | None = None) -> int:
    """Entry point for the CLI."""
    _ = argv or sys.argv[1:]
    agent, memory = create_agent(verbose=True)
    try:
        asyncio.run(chat_loop(agent, memory))
    except KeyboardInterrupt:
        print("\nBye.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
