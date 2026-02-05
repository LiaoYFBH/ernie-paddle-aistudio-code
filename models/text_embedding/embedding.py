from typing import Any, List, Optional, Union, Sequence, Mapping
import httpx
from openai import OpenAI, APIConnectionError, APITimeoutError, InternalServerError, RateLimitError, AuthenticationError, PermissionDeniedError, BadRequestError, NotFoundError, UnprocessableEntityError, APIError
from dify_plugin import TextEmbeddingModel
from dify_plugin.entities.model.text_embedding import TextEmbeddingResult, EmbeddingUsage
from dify_plugin.errors.model import (
    InvokeAuthorizationError,
    InvokeBadRequestError,
    InvokeConnectionError,
    InvokeError,
    InvokeRateLimitError,
    InvokeServerUnavailableError,
)
import tiktoken

class BaiduAiStudioEmbedding(TextEmbeddingModel):
    """Text embedding model implementation for Baidu AI Studio."""

    def __init__(self, model_schemas=None):
        """Initialize with optional model schemas."""
        super().__init__(model_schemas or [])

    def _invoke(
        self,
        model: str,
        credentials: dict,
        texts: List[str],
        user: Optional[str] = None,
    ) -> TextEmbeddingResult:
        """Invoke embedding model to generate text embeddings."""
        client = self._get_client(credentials)
        
        # Ensure texts are not empty
        if not texts:
            return TextEmbeddingResult(
                model=model,
                embeddings=[],
                usage=None
            )

        response = client.embeddings.create(
            input=texts,
            model=model
        )

        embeddings = [data.embedding for data in response.data]
        
        usage = EmbeddingUsage(
            tokens=response.usage.total_tokens if response.usage else 0,
            total_tokens=response.usage.total_tokens if response.usage else 0,
            unit_price=Decimal("0.0"),
            price_unit=Decimal("0.0"),
            total_price=Decimal("0.0"),
            currency="RMB",
            latency=0.0
        )

        return TextEmbeddingResult(
            model=model,
            embeddings=embeddings,
            usage=usage
        )

    def _get_client(self, credentials: dict) -> OpenAI:
        """Get configured OpenAI client with proxy disabled."""
        http_client = httpx.Client(
            trust_env=False,
            timeout=120.0
        )
        return OpenAI(
            api_key=credentials.get("ai_studio_access_token"),
            base_url="https://aistudio.baidu.com/llm/lmapi/v3",
            max_retries=1,
            timeout=120.0,
            http_client=http_client
        )

    def get_num_tokens(self, model: str, credentials: dict, texts: List[str]) -> int:
        """Estimate token count using tiktoken."""
        try:
            encoding = tiktoken.get_encoding("cl100k_base")
        except Exception:
            encoding = tiktoken.get_encoding("gpt2")
        
        return sum(len(encoding.encode(text)) for text in texts)

    @property
    def _invoke_error_mapping(self) -> dict[type[InvokeError], list[type[Exception]]]:
        """Map internal errors to external exception types."""
        return {
            InvokeConnectionError: [APIConnectionError, APITimeoutError],
            InvokeServerUnavailableError: [InternalServerError],
            InvokeRateLimitError: [RateLimitError],
            InvokeAuthorizationError: [AuthenticationError, PermissionDeniedError],
            InvokeBadRequestError: [BadRequestError, NotFoundError, UnprocessableEntityError, APIError],
        }

    def validate_credentials(self, model: str, credentials: dict) -> None:
        """Validate credentials by listing models."""
        client = self._get_client(credentials)
        client.models.list()
