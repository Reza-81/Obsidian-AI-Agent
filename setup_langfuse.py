"""Optional Langfuse + debug tracing setup.

Importing this module wires LlamaIndex's global ``Settings`` with a
Langfuse callback handler and a debug trace printer. It is designed to
fail gracefully: if the Langfuse credentials are not present in the
environment, tracing is simply skipped instead of crashing the process.

Required environment variables (see ``.env.example``):

    LANGFUSE_PUBLIC_KEY
    LANGFUSE_SECRET_KEY
    LANGFUSE_BASE_URL         (optional, defaults to the Langfuse cloud)
"""

import logging
import os

from llama_index.core import Settings
from llama_index.core.callbacks import CallbackManager, LlamaDebugHandler
from llama_index.core.callbacks.base_handler import BaseCallbackHandler

logger = logging.getLogger(__name__)


def setup_langfuse() -> None:
    """Wire Langfuse (and optional debug) callbacks into global Settings."""
    public_key = os.environ.get("LANGFUSE_PUBLIC_KEY")
    secret_key = os.environ.get("LANGFUSE_SECRET_KEY")

    if not public_key or not secret_key:
        logger.info(
            "Langfuse credentials not found; tracing disabled. "
            "Set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY to enable."
        )
        return

    try:
        from langfuse.llama_index import LlamaIndexCallbackHandler

        langfuse_handler = LlamaIndexCallbackHandler(
            public_key=public_key,
            secret_key=secret_key,
            host=os.environ.get("LANGFUSE_BASE_URL", "https://cloud.langfuse.com"),
        )
    except ImportError:  # pragma: no cover - depends on optional extra
        logger.warning("langfuse is not installed; tracing disabled.")
        return

    handlers: list[BaseCallbackHandler] = [langfuse_handler]

    if os.environ.get("LANGFUSE_VERBOSE") or os.environ.get("LLAMA_DEBUG"):
        debug_handler = LlamaDebugHandler(print_trace_on_end=True)
        handlers.append(debug_handler)

    Settings.callback_manager = CallbackManager(handlers)
    logger.info("Langfuse tracing initialized")