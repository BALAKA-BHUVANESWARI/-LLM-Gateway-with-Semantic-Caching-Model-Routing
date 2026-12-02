"""OpenAI-compatible request/response models.

Unsupported parameters are rejected (extra="forbid") instead of silently ignored.
"""
from __future__ import annotations

import time
import uuid
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_serializer, model_validator


class ToolCallFunction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    arguments: str = "{}"          # JSON text, as in the OpenAI API


class ToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    type: Literal["function"] = "function"
    function: ToolCallFunction


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""              # text only; null (assistant tool calls) is read as ""
    tool_calls: list[ToolCall] | None = None   # assistant messages that call tools
    tool_call_id: str | None = None            # tool messages: which call this answers
    name: str | None = None

    @field_validator("content", mode="before")
    @classmethod
    def _null_content(cls, v):
        return "" if v is None else v

    @model_validator(mode="after")
    def _check_shape(self):
        if self.role == "tool" and not self.tool_call_id:
            raise ValueError("tool messages need tool_call_id")
        if self.role != "assistant" and self.tool_calls:
            raise ValueError("only assistant messages can have tool_calls")
        if self.role in ("system", "user") and not self.content:
            raise ValueError(f"{self.role} messages need content")
        if self.role == "assistant" and not self.content and not self.tool_calls:
            raise ValueError("assistant messages need content or tool_calls")
        return self


class ToolFunction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(pattern=r"^[A-Za-z0-9_.-]{1,64}$")
    description: str | None = None
    parameters: dict | None = None


class Tool(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["function"] = "function"
    function: ToolFunction


class StreamOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    include_usage: bool = False


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str | None = None
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, gt=0, le=1)
    max_tokens: int | None = Field(default=None, gt=0)
    stop: str | list[str] | None = None
    stream: bool = False
    stream_options: StreamOptions | None = None
    tools: list[Tool] | None = Field(default=None, max_length=64)
    tool_choice: str | dict | None = None   # "none" | "auto" | "required" | {"type":"function","function":{"name":...}}

    @model_validator(mode="after")
    def _check_tools(self):
        if self.tool_choice is not None and not self.tools:
            raise ValueError("tool_choice requires tools")
        tc = self.tool_choice
        if isinstance(tc, str) and tc not in ("none", "auto", "required"):
            raise ValueError("tool_choice must be none, auto, required or a function selector")
        if isinstance(tc, dict):
            name = (tc.get("function") or {}).get("name") if tc.get("type") == "function" else None
            if not name or name not in {t.function.name for t in self.tools or []}:
                raise ValueError("tool_choice names a function that is not in tools")
        if self.stream_options is not None and not self.stream:
            raise ValueError("stream_options requires stream=true")
        return self

    def stop_list(self) -> list[str] | None:
        if self.stop is None:
            return None
        return [self.stop] if isinstance(self.stop, str) else self.stop

    def forced_tool(self) -> str | None:
        tc = self.tool_choice
        return (tc.get("function") or {}).get("name") if isinstance(tc, dict) else None


class ResponseMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str | None = None
    tool_calls: list[ToolCall] | None = None

    @model_serializer(mode="wrap")
    def _drop_empty_tool_calls(self, handler):
        out = handler(self)
        if out.get("tool_calls") is None:    # plain answers keep the classic {"role","content"} shape
            out.pop("tool_calls", None)
        return out


class Choice(BaseModel):
    index: int = 0
    message: ResponseMessage
    finish_reason: str = "stop"


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletionResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex[:24]}")
    object: Literal["chat.completion"] = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[Choice]
    usage: Usage
