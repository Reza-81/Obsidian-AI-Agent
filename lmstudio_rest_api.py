from typing import List, Sequence
import asyncio
from urllib.parse import urlparse

from openai import OpenAI as OpenAIClient
from llama_index.core.embeddings import BaseEmbedding
from llama_index.llms.openai import OpenAI as LlamaOpenAI
from llama_index.core.base.llms.types import LLMMetadata, MessageRole
from pydantic import PrivateAttr


class LMStudioEmbedding(BaseEmbedding):
    model: str = "text-embedding-nomic-embed-text-1.5"
    base_url: str = "http://localhost:1234/v1"
    api_key: str = "lm-studio"
    embed_batch_size: int = 8

    _client: OpenAIClient = PrivateAttr()

    def __init__(self, **data):
        super().__init__(**data)
        self.base_url = self._normalize_base_url(self.base_url)
        self._client = OpenAIClient(base_url=self.base_url, api_key=self.api_key)

    @staticmethod
    def _normalize_base_url(raw: str) -> str:
        """Ensure the LM Studio OpenAI-compatible base URL ends with /v1."""
        if not raw:
            return "http://localhost:1234/v1"
        parsed = urlparse(raw)
        if not parsed.scheme:
            raw = f"http://{raw}"
            parsed = urlparse(raw)

        path = parsed.path.rstrip("/")
        if not path.endswith("/v1"):
            path = f"{path}/v1"
        normalized = parsed._replace(path=path or "/v1").geturl()
        if not normalized.endswith("/v1"):
            normalized = normalized.rstrip("/") + "/v1"
        return normalized

    def _embed_batch(self, texts: Sequence[str]) -> List[List[float]]:
        texts = [t.replace("\n", " ") for t in texts]
        response = self._client.embeddings.create(model=self.model, input=texts)
        return [d.embedding for d in response.data]

    # LlamaIndex hooks
    def _get_query_embedding(self, query: str) -> List[float]:
        return self._embed_batch([query])[0]

    def _get_text_embedding(self, text: str) -> List[float]:
        return self._embed_batch([text])[0]

    def _get_text_embeddings(self, texts: Sequence[str]) -> List[List[float]]:
        out: List[List[float]] = []
        for i in range(0, len(texts), self.embed_batch_size):
            out.extend(self._embed_batch(texts[i:i + self.embed_batch_size]))
        return out

    # Async versions for newer LlamaIndex
    async def _aget_query_embedding(self, query: str) -> List[float]:
        return await asyncio.to_thread(self._get_query_embedding, query)

    async def _aget_text_embedding(self, text: str) -> List[float]:
        return await asyncio.to_thread(self._get_text_embedding, text)

    async def _aget_text_embeddings(self, texts: Sequence[str]) -> List[List[float]]:
        return await asyncio.to_thread(self._get_text_embeddings, texts)


class LMStudioLLM(LlamaOpenAI):
    """OpenAI-compatible LLM wrapper for LM Studio."""

    _actual_model: str = PrivateAttr()
    _context_window: int = PrivateAttr()
    _fallback_model: str = PrivateAttr()

    def __init__(
        self,
        model: str = "lmstudio",
        base_url: str = "http://localhost:1234/v1",
        api_key: str = "lm-studio",
        temperature: float = 0.2,
        context_window: int = 8192,
        fallback_model: str = "gpt-3.5-turbo",
        **kwargs,
    ) -> None:
        self._actual_model = model
        self._context_window = context_window
        self._fallback_model = fallback_model
        normalized_base = LMStudioEmbedding._normalize_base_url(base_url)

        super().__init__(
            model=fallback_model,
            temperature=temperature,
            api_base=normalized_base,
            api_key=api_key,
            **kwargs,
        )

        self._actual_model = model
        self._context_window = context_window
        self._fallback_model = fallback_model

        # After initialization, switch to the real LM Studio model id.
        self.model = self._actual_model
        self.api_base = normalized_base

    def _get_model_name(self) -> str:
        # Ensure parent helpers that expect OpenAI names get a supported fallback.
        return self._fallback_model

    @property
    def _tokenizer(self):  # type: ignore[override]
        # Rely on default token counting when the model is unknown to tiktoken.
        return None

    @property
    def metadata(self) -> LLMMetadata:  # type: ignore[override]
        return LLMMetadata(
            context_window=self._context_window,
            num_output=self.max_tokens or -1,
            is_chat_model=True,
            is_function_calling_model=False,
            model_name=self.model,
            system_role=MessageRole.SYSTEM,
        )
