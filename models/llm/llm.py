import logging
from typing import Any, List, Optional, Union, Generator, Mapping, Sequence

import httpx
from openai import OpenAI, APIConnectionError, APITimeoutError, InternalServerError, RateLimitError, AuthenticationError, PermissionDeniedError, BadRequestError, NotFoundError, UnprocessableEntityError, APIError
from dify_plugin.entities.model.llm import LLMResult, LLMResultChunk, LLMResultChunkDelta, LLMUsage
from dify_plugin.entities.model.message import (
    PromptMessage, 
    PromptMessageTool, 
    SystemPromptMessage, 
    UserPromptMessage, 
    AssistantPromptMessage,
    ToolPromptMessage,
    PromptMessageContentType,
    TextPromptMessageContent,
    ImagePromptMessageContent
)
from dify_plugin.errors.model import (
    CredentialsValidateFailedError,
    InvokeAuthorizationError,
    InvokeBadRequestError,
    InvokeConnectionError,
    InvokeError,
    InvokeRateLimitError,
    InvokeServerUnavailableError,
)
from dify_plugin.interfaces.model.large_language_model import LargeLanguageModel

logger = logging.getLogger(__name__)

class BaiduAiStudioLLM(LargeLanguageModel):
    """LLM implementation for Baidu AI Studio (PaddlePaddle Community)."""

    def __init__(self, model_schemas=None):
        """Initialize with optional model schemas."""
        super().__init__(model_schemas or [])

    def _invoke(
        self,
        model: str,
        credentials: dict,
        prompt_messages: List[PromptMessage],
        model_parameters: dict,
        tools: Optional[List[PromptMessageTool]] = None,
        stop: Optional[List[str]] = None,
        stream: bool = True,
        user: Optional[str] = None,
    ) -> Union[LLMResult, Generator]:
        """
        Invoke the LLM model.
        
        Args:
            model: Model identifier
            credentials: Authentication credentials
            prompt_messages: List of prompt messages
            model_parameters: Model configuration parameters
            tools: Optional list of tools for function calling
            stop: Optional stop sequences
            stream: Whether to stream the response
            user: Optional user identifier
            
        Returns:
            LLMResult for non-streaming, Generator for streaming
        """
        client = self._get_client(credentials)
        
        web_search_enabled = model_parameters.pop("web_search", False)
        messages = self._convert_prompt_messages(prompt_messages)

        api_kwargs = {
            "model": model,
            "messages": messages,
            "stream": stream,
            "stop": stop,
            **model_parameters
        }

        if web_search_enabled:
            api_kwargs["extra_body"] = {
                "web_search": {"enable": True, "enable_trace": True}
            }

        if tools:
            api_kwargs["tools"] = [
                self._transform_tool_to_openai_format(tool) for tool in tools
            ]

        response = client.chat.completions.create(**api_kwargs)

        if stream:
            return self._handle_stream_response(response, model, prompt_messages)
        
        return self._handle_response(response, model, prompt_messages)

    def _get_client(self, credentials: dict) -> OpenAI:
        """
        Get configured OpenAI client with proxy disabled.
        
        Args:
            credentials: Dictionary containing ai_studio_access_token
            
        Returns:
            Configured OpenAI client instance
        """
        http_client = httpx.Client(trust_env=False, timeout=120.0)
        return OpenAI(
            api_key=credentials.get("ai_studio_access_token"),
            base_url="https://aistudio.baidu.com/llm/lmapi/v3",
            max_retries=1,
            timeout=120.0,
            http_client=http_client
        )

    def _convert_prompt_messages(self, messages: List[PromptMessage]) -> List[dict]:
        """Convert Dify prompt messages to OpenAI format."""
        openai_messages = []
        
        for msg in messages:
            if isinstance(msg, SystemPromptMessage):
                openai_messages.append({"role": "system", "content": msg.content})
            
            elif isinstance(msg, UserPromptMessage):
                content = msg.content
                if isinstance(content, list):
                    new_content = []
                    for item in content:
                        if isinstance(item, TextPromptMessageContent):
                            new_content.append({"type": "text", "text": item.data})
                        elif isinstance(item, ImagePromptMessageContent):
                            if item.data.startswith('http'):
                                new_content.append({
                                    "type": "image_url",
                                    "image_url": {"url": item.data}
                                })
                            else:
                                url_data = item.data if item.data.startswith('data:') else f"data:image/jpeg;base64,{item.data}"
                                new_content.append({
                                    "type": "image_url",
                                    "image_url": {"url": url_data}
                                })
                    openai_messages.append({"role": "user", "content": new_content})
                else:
                    openai_messages.append({"role": "user", "content": content})
            
            elif isinstance(msg, AssistantPromptMessage):
                message_dict = {"role": "assistant"}
                if msg.tool_calls:
                    message_dict["tool_calls"] = [
                        {
                            "id": tool_call.id,
                            "type": "function",
                            "function": {
                                "name": tool_call.function.name,
                                "arguments": tool_call.function.arguments
                            }
                        }
                        for tool_call in msg.tool_calls
                    ]
                
                if msg.content:
                    message_dict["content"] = msg.content
                
                openai_messages.append(message_dict)
                
            elif isinstance(msg, ToolPromptMessage):
                openai_messages.append({
                    "role": "tool",
                    "tool_call_id": msg.tool_call_id,
                    "content": msg.content
                })

        return openai_messages

    def _transform_tool_to_openai_format(self, tool: PromptMessageTool) -> dict:
        """Transform Dify tool definition to OpenAI tools format."""
        return {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters
            }
        }

    def _handle_response(self, response, model, prompt_messages) -> LLMResult:
        """Handle non-streaming response."""
        choice = response.choices[0]
        message = choice.message
        tool_calls = []
        if message.tool_calls:
            for tc in message.tool_calls:
                tool_calls.append(AssistantPromptMessage.ToolCall(
                    id=tc.id,
                    type="function",
                    function=AssistantPromptMessage.ToolCall.ToolCallFunction(
                        name=tc.function.name,
                        arguments=tc.function.arguments
                    )
                ))

        usage = LLMUsage.empty_usage()
        if response.usage:
            usage.prompt_tokens = response.usage.prompt_tokens
            usage.completion_tokens = response.usage.completion_tokens
            usage.total_tokens = response.usage.total_tokens

        return LLMResult(
            model=model,
            message=AssistantPromptMessage(
                content=message.content if message.content else "",
                tool_calls=tool_calls
            ),
            usage=usage
        )

    def _handle_stream_response(self, response, model, prompt_messages) -> Generator:
        """Handle streaming response."""
        for chunk in response:
            if not chunk.choices:
                continue
                
            delta = chunk.choices[0].delta
            
            if hasattr(delta, 'reasoning_content') and delta.reasoning_content:
                yield LLMResultChunk(
                    model=model,
                    prompt_messages=prompt_messages,
                    delta=LLMResultChunkDelta(
                        index=0,
                        message=AssistantPromptMessage(content=f"<think>{delta.reasoning_content}</think>\n")
                    )
                )

            if delta.content:
                yield LLMResultChunk(
                    model=model,
                    prompt_messages=prompt_messages,
                    delta=LLMResultChunkDelta(
                        index=0,
                        message=AssistantPromptMessage(content=delta.content)
                    )
                )
            
            if delta.tool_calls:
                for tool_call in delta.tool_calls:
                    yield LLMResultChunk(
                        model=model,
                        prompt_messages=prompt_messages,
                        delta=LLMResultChunkDelta(
                            index=0,
                            message=AssistantPromptMessage(
                                content="",
                                tool_calls=[
                                    AssistantPromptMessage.ToolCall(
                                        id=tool_call.id or "",
                                        type="function",
                                        function=AssistantPromptMessage.ToolCall.ToolCallFunction(
                                            name=tool_call.function.name or "",
                                            arguments=tool_call.function.arguments or ""
                                        )
                                    )
                                ]
                            )
                        )
                    )

    def get_num_tokens(self, model: str, credentials: dict, prompt_messages: Sequence[PromptMessage], tools: Optional[List[PromptMessageTool]] = None) -> int:
        """Estimate token count using tiktoken with cl100k_base encoding."""
        try:
            encoding = tiktoken.get_encoding("cl100k_base")
        except Exception:
            encoding = tiktoken.get_encoding("gpt2")

        num_tokens = 0
        for message in prompt_messages:
            num_tokens += 4
            
            content = message.content
            if isinstance(content, str):
                num_tokens += len(encoding.encode(content))
            elif isinstance(content, list):
                for item in content:
                    if isinstance(item, TextPromptMessageContent):
                        num_tokens += len(encoding.encode(item.data))
                    elif isinstance(item, ImagePromptMessageContent):
                        num_tokens += 85

            if isinstance(message, AssistantPromptMessage) and message.tool_calls:
                for tool_call in message.tool_calls:
                    num_tokens += len(encoding.encode(tool_call.function.name))
                    num_tokens += len(encoding.encode(tool_call.function.arguments))

        if tools:
            for tool in tools:
                num_tokens += len(encoding.encode(tool.name))
                num_tokens += len(encoding.encode(tool.description))
                num_tokens += len(encoding.encode(str(tool.parameters)))

        num_tokens += 3
        return num_tokens

    def validate_credentials(self, model: str, credentials: dict) -> None:
        """Validate credentials by listing models."""
        client = self._get_client(credentials)
        try:
            client.models.list()
        except Exception as e:
            raise CredentialsValidateFailedError(str(e))

    @property
    def _invoke_error_mapping(self) -> dict[type[InvokeError], list[type[Exception]]]:
        return {
            InvokeConnectionError: [APIConnectionError, APITimeoutError],
            InvokeServerUnavailableError: [InternalServerError],
            InvokeRateLimitError: [RateLimitError],
            InvokeAuthorizationError: [AuthenticationError, PermissionDeniedError],
            InvokeBadRequestError: [BadRequestError, NotFoundError, UnprocessableEntityError, APIError],
        }