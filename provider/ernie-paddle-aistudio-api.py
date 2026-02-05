import logging
import httpx
from dify_plugin.entities.model import ModelType
from dify_plugin.errors.model import CredentialsValidateFailedError
from dify_plugin import ModelProvider
from openai import OpenAI

logger = logging.getLogger(__name__)

class BaiduAiStudioApiProvider(ModelProvider):
    """Provider for Baidu AI Studio (PaddlePaddle Community) models."""

    def validate_provider_credentials(self, credentials: dict) -> None:
        """
        Validate provider credentials (Access Token).
        Called by Dify when user saves credentials.
        """
        access_token = credentials.get("ai_studio_access_token")
        if not access_token:
            raise CredentialsValidateFailedError("Access Token is required")

        try:
            http_client = httpx.Client(trust_env=False, timeout=10.0)
            
            client = OpenAI(
                api_key=access_token,
                base_url="https://aistudio.baidu.com/llm/lmapi/v3",
                max_retries=1,
                timeout=10.0,
                http_client=http_client
            )
            
            client.models.list()
            
        except CredentialsValidateFailedError as ex:
            raise ex
        except Exception as ex:
            logger.exception("Baidu AI Studio credentials validation failed")
            raise CredentialsValidateFailedError(f"Validation failed: {str(ex)}")