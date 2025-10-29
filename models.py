from llama_index.core import Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.embeddings.openai.base import OpenAIEmbeddingModelType
from llama_index.llms.ollama import Ollama
from llama_index.llms.openai import OpenAI

from lmstudio_api import LMStudioEmbedding, LMStudioLLM


def configure_models(cfg):
    # Embeddings
    embeddings_cfg = cfg.embeddings or {}
    provider = embeddings_cfg.get("provider", "huggingface")
    embed_batch_size = embeddings_cfg.get("embed_batch_size", 8)

    if provider == "huggingface":
        Settings.embed_model = HuggingFaceEmbedding(
            model_name=embeddings_cfg["model_name"]
        )
    elif provider == "lmstudio":
        Settings.embed_model = LMStudioEmbedding(
            model=embeddings_cfg["model_name"],
            base_url=embeddings_cfg.get("api_base", "http://localhost:1234/v1"),
            api_key=embeddings_cfg.get("api_key", "lm-studio"),
            embed_batch_size=embed_batch_size,
        )
    elif provider == "openai":
        base_model = embeddings_cfg["model_name"]
        configured_model = embeddings_cfg.get("model", base_model)
        valid_models = {m.value for m in OpenAIEmbeddingModelType}

        kwargs = {"embed_batch_size": embed_batch_size}
        selected_model = configured_model
        if configured_model not in valid_models:
            selected_model = OpenAIEmbeddingModelType.TEXT_EMBED_ADA_002.value
            kwargs["model_name"] = base_model

        Settings.embed_model = OpenAIEmbedding(
            model=selected_model,
            api_base=embeddings_cfg.get("api_base", "http://localhost:1234/v1"),
            api_key=embeddings_cfg.get("api_key", "lm-studio"),
            **kwargs,
        )
    else:
        raise ValueError(
            "Unsupported embeddings provider. Use 'huggingface', 'lmstudio', or 'openai'."
        )

    # LLM
    model_cfg = cfg.model or {}
    llm_provider = model_cfg.get("provider", "").lower()
    temp = model_cfg.get("temperature", 0.2)

    if llm_provider == "lmstudio":
        Settings.llm = LMStudioLLM(
            model=model_cfg.get("model") or model_cfg.get("llm") or "lmstudio",
            base_url=model_cfg.get("api_base", "http://localhost:1234/v1"),
            api_key=model_cfg.get("api_key", "lm-studio"),
            temperature=temp,
            context_window=model_cfg.get("context_window", 8192),
            fallback_model=model_cfg.get("fallback_model", "gpt-3.5-turbo"),
        )
    else:
        llm_name = model_cfg.get("llm", "ollama:llama3.1:8b")
        if llm_name.startswith("ollama:"):
            model = llm_name.split(":", 1)[1]
            Settings.llm = Ollama(model=model, temperature=temp)
        elif llm_name.startswith("openai:"):
            model = llm_name.split(":", 1)[1]
            Settings.llm = OpenAI(model=model, temperature=temp)
        else:
            raise ValueError(
                "Unsupported LLM provider. Use 'ollama:' or 'openai:' prefixes, or set provider='lmstudio'."
            )