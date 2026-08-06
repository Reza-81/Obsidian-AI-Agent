"""Build and load the vector index over the Obsidian vault."""

import chromadb
from llama_index.core import (
    Settings,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore

from settings import Config


def build_or_load_index(cfg: Config) -> VectorStoreIndex:
    """Rebuild (or reuse) a Chroma-backed vector index of the vault notes.

    The vault is scanned for ``.md`` files (skipping ``.obsidian`` and the
    quarantine directory), split into chunks, and embedded into Chroma.
    Because documents are keyed by filename, repeated calls upsert rather
    than duplicate existing notes.
    """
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
        exclude=[".obsidian", (cfg.crud.get("quarantine_dir") or "_trash")],
    )
    docs = reader.load_data()

    # Heading-agnostic, overlap-aware chunking.
    splitter = SentenceSplitter(
        chunk_size=cfg.retrieval.get("chunk_tokens", 800),
        chunk_overlap=cfg.retrieval.get("overlap_tokens", 100),
    )
    Settings.node_parser = splitter

    index = VectorStoreIndex.from_documents(
        docs,
        storage_context=storage_context,
        show_progress=True,
    )
    return index