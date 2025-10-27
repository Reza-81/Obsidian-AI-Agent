from pathlib import Path
import chromadb

from llama_index.core import (
    SimpleDirectoryReader, VectorStoreIndex, StorageContext, Settings
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.embeddings.openai.base import OpenAIEmbeddingModelType
from llama_index.llms.ollama import Ollama
from llama_index.llms.openai import OpenAI
from llama_index.vector_stores.chroma import ChromaVectorStore

from lmstudio_rest_api import LMStudioEmbedding, LMStudioLLM

from settings import load_config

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

def build_or_load_index(cfg):
    configure_models(cfg)

    client = chromadb.PersistentClient(path=str(cfg.index_path))
    collection = client.get_or_create_collection("obsidian")
    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # Only read .md files in the vault; skip .obsidian and trash
    reader = SimpleDirectoryReader(
        input_dir=str(cfg.vault),
        recursive=True,
        required_exts=[".md"],
        filename_as_id=True,
        exclude=[".obsidian", cfg.crud.get("quarantine_dir", "_trash")],
    )
    docs = reader.load_data()

    # Chunking (heading-agnostic but overlap-aware for simplicity)
    splitter = SentenceSplitter(
        chunk_size=cfg.retrieval.get("chunk_tokens", 800),
        chunk_overlap=cfg.retrieval.get("overlap_tokens", 100),
    )
    Settings.node_parser = splitter

    index = VectorStoreIndex.from_documents(
        docs, storage_context=storage_context, show_progress=True
    )
    return index
