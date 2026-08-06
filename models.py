"""Configure LlamaIndex global Settings (embed model + LLM) from config."""

from llama_index.core import Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.embeddings.openai.base import OpenAIEmbeddingModelType
from llama_index.llms.ollama import Ollama
from llama_index.llms.openai import OpenAI

from lmstudio_api import LMStudioEmbedding, LMStudioLLM
from settings import Config

DEFAULT_API_BASE = "http://localhost:1234/v1"
DEFAULT_API_KEY = "lm-studio"

_SUPPORTED_EMBEDDING_PROVIDERS = ("huggingface", "lmstudio", "openai")


def _configure_embed_model(cfg: Config) -> None:
    """Set ``Settings.embed_model`` based on ``cfg.embeddings``."""
    embeddings_cfg = cfg.embeddings or {}
    provider = embeddings_cfg.get("provider", "huggingface")
    embed_batch_size = embeddings_cfg.get("embed_batch_size", 8)
    model_name = embeddings_cfg["model_name"]

    if provider == "huggingface":
        Settings.embed_model = HuggingFaceEmbedding(model_name=model_name)

    elif provider == "lmstudio":
        Settings.embed_model = LMStudioEmbedding(
            model=model_name,
            base_url=embeddings_cfg.get("api_base", DEFAULT_API_BASE),
            api_key=embeddings_cfg.get("api_key", DEFAULT_API_KEY),
            embed_batch_size=embed_batch_size,
        )

    elif provider == "openai":
        configured_model = embeddings_cfg.get("model", model_name)
        valid_models = {m.value for m in OpenAIEmbeddingModelType}
        if configured_model in valid_models:
            Settings.embed_model = OpenAIEmbedding(
                model=configured_model,
                api_base=embeddings_cfg.get("api_base", DEFAULT_API_BASE),
                api_key=embeddings_cfg.get("api_key", DEFAULT_API_KEY),
                embed_batch_size=embed_batch_size,
            )
        else:
            # Fall back to a known-good embedding model while preserving
            # the configured model_name for the underlying API.
            Settings.embed_model = OpenAIEmbedding(
                model=OpenAIEmbeddingModelType.TEXT_EMBED_ADA_002.value,
                model_name=model_name,
                api_base=embeddings_cfg.get("api_base", DEFAULT_API_BASE),
                api_key=embeddings_cfg.get("api_key", DEFAULT_API_KEY),
                embed_batch_size=embed_batch_size,
            )

    else:
        raise ValueError(
            "Unsupported embeddings provider. Use "
            f"'huggingface', 'lmstudio', or 'openai' (got {provider!r})."
        )


def _configure_llm(cfg: Config) -> None:
    """Set ``Settings.llm`` based on ``cfg.model``."""
    model_cfg = cfg.model or {}
    llm_provider = model_cfg.get("provider", "").lower()
    temperature = model_cfg.get("temperature", 0.2)

    if llm_provider == "lmstudio":
        Settings.llm = LMStudioLLM(
            model=model_cfg.get("model") or model_cfg.get("llm") or "lmstudio",
            base_url=model_cfg.get("api_base", DEFAULT_API_BASE),
            api_key=model_cfg.get("api_key", DEFAULT_API_KEY),
            temperature=temperature,
            context_window=model_cfg.get("context_window", 8192),
            fallback_model=model_cfg.get("fallback_model", "gpt-3.5-turbo"),
        )
        return

    llm_name = model_cfg.get("llm", "ollama:llama3.1:8b")
    if llm_name.startswith("ollama:"):
        Settings.llm = Ollama(model=llm_name.split(":", 1)[1], temperature=temperature)
    elif llm_name.startswith("openai:"):
        Settings.llm = OpenAI(model=llm_name.split(":", 1)[1], temperature=temperature)
    else:
        raise ValueError(
            "Unsupported LLM provider. Use 'ollama:' or 'openai:' prefixes, "
            "or set provider='lmstudio'."
        )


def configure_models(cfg: Config) -> None:
    """Configure LlamaIndex global ``Settings`` from the given config."""
    _configure_embed_model(cfg)
    _configure_llm(cfg)