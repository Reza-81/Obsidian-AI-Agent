import chromadb

from llama_index.core import (
    SimpleDirectoryReader, VectorStoreIndex, StorageContext, Settings
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore


def build_or_load_index(cfg):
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
