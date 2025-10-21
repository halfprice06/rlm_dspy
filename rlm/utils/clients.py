"""Provider-agnostic client wrappers for OpenAI and Anthropic."""

from __future__ import annotations

import os
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Optional

from dotenv import load_dotenv

load_dotenv()


class LLMClientError(RuntimeError):
    """Raised when an LLM provider call fails."""


CLIENT_ONLY_KEYS = {"timeout", "max_retries", "http_client", "base_url", "proxies", "proxy"}


@dataclass
class LLMClient:
    provider: str
    model: str
    api_key: str
    default_kwargs: Dict[str, Any] = field(default_factory=dict)
    client_kwargs: Dict[str, Any] = field(default_factory=dict)

    def completion(
        self,
        messages: Iterable[Dict[str, str]] | str,
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        **kwargs: Any,
    ) -> str:
        merged_kwargs = {**self.default_kwargs, **kwargs}

        effective_max_tokens = merged_kwargs.pop("max_tokens", max_tokens)
        effective_temperature = merged_kwargs.pop("temperature", temperature)
        stream = bool(merged_kwargs.pop("stream", False))

        if self.provider == "openai":
            return _openai_completion(
                self.model,
                self.api_key,
                messages,
                max_tokens=effective_max_tokens,
                temperature=effective_temperature,
                stream=stream,
                client_kwargs=self.client_kwargs,
                **merged_kwargs,
            )
        if self.provider == "anthropic":
            return _anthropic_completion(
                self.model,
                self.api_key,
                messages,
                max_tokens=effective_max_tokens,
                temperature=effective_temperature,
                stream=stream,
                client_kwargs=self.client_kwargs,
                **merged_kwargs,
            )
        raise ValueError(f"Unsupported LLM provider: {self.provider}")


def create_llm_client(
    *,
    provider: str = "openai",
    model: str,
    api_key: Optional[str] = None,
    **default_kwargs: Any,
) -> LLMClient:
    provider = provider.lower()
    if provider not in {"openai", "anthropic"}:
        raise ValueError(f"Unsupported provider: {provider}")

    env_var = "OPENAI_API_KEY" if provider == "openai" else "ANTHROPIC_API_KEY"
    key = api_key or os.getenv(env_var)
    if not key:
        raise ValueError(f"Missing API key for provider '{provider}'. Set {env_var} or pass api_key explicitly.")

    client_kwargs: Dict[str, Any] = {}
    request_kwargs: Dict[str, Any] = dict(default_kwargs)

    for item in list(request_kwargs.keys()):
        if item in CLIENT_ONLY_KEYS:
            value = request_kwargs.pop(item)
            if item in {"proxies", "proxy"}:
                continue
            client_kwargs[item] = value

    return LLMClient(provider=provider, model=model, api_key=key, default_kwargs=request_kwargs, client_kwargs=client_kwargs)


def _normalize_messages(messages: Iterable[Dict[str, str]] | str) -> list[Dict[str, str]]:
    if isinstance(messages, str):
        return [{"role": "user", "content": messages}]
    return list(messages)


def _openai_completion(
    model: str,
    api_key: str,
    messages: Iterable[Dict[str, str]] | str,
    *,
    max_tokens: Optional[int],
    temperature: Optional[float],
    stream: bool,
    client_kwargs: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=api_key, **(client_kwargs or {}))
    normalized = _normalize_messages(messages)

    try:
        request_kwargs: dict[str, Any] = {
            "model": model,
            "messages": normalized,
            **kwargs,
        }
        if max_tokens is not None:
            request_kwargs["max_completion_tokens"] = max_tokens
        if temperature is not None:
            request_kwargs["temperature"] = temperature

        if stream:
            stream_resp = client.chat.completions.create(**request_kwargs, stream=True)
            chunks: list[str] = []
            for event in stream_resp:
                delta = event.choices[0].delta
                text = getattr(delta, "content", None)
                if text:
                    chunks.append(text)
            return "".join(chunks)

        response = client.chat.completions.create(**request_kwargs)
        return response.choices[0].message.content or ""
    except Exception as exc:  # noqa: BLE001
        raise LLMClientError(f"OpenAI completion failed: {exc}") from exc


def _anthropic_completion(
    model: str,
    api_key: str,
    messages: Iterable[Dict[str, str]] | str,
    *,
    max_tokens: Optional[int],
    temperature: Optional[float],
    stream: bool,
    client_kwargs: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> str:
    from anthropic import Anthropic
    try:
        import httpx
    except ImportError as exc:  # pragma: no cover - httpx ships via requirements
        raise LLMClientError("Anthropic completion requires httpx to be installed.") from exc

    normalized = _normalize_messages(messages)
    system_prompt = ""
    user_blocks: list[Dict[str, str]] = []
    for message in normalized:
        role = message.get("role", "user")
        content = message.get("content", "")
        if role == "system":
            system_prompt = content
        else:
            user_blocks.append({"role": role, "content": content})

    client_options: Dict[str, Any] = dict(client_kwargs or {})
    http_client = client_options.get("http_client")
    client_owned_http_client = False

    if http_client is None:
        http_client = httpx.Client()
        client_options["http_client"] = http_client
        client_owned_http_client = True

    client = Anthropic(api_key=api_key, **client_options)

    try:
        limit = max_tokens or 64000
        request_kwargs: dict[str, Any] = {
            "model": model,
            "system": system_prompt or None,
            "messages": [
                {"role": block.get("role", "user"), "content": block.get("content", "") or ""}
                for block in user_blocks
            ],
            **kwargs,
        }
        request_kwargs.setdefault("max_tokens", limit)
        if temperature is not None:
            request_kwargs["temperature"] = temperature

        if stream:
            request_kwargs["max_tokens"] = limit
            with client.messages.stream(**request_kwargs) as stream_handle:
                text_chunks: list[str] = []
                for event in stream_handle.text_stream:
                    if event:
                        text_chunks.append(event)
            return "".join(text_chunks)

        request_kwargs.setdefault("max_output_tokens", limit)

        response = client.messages.create(**request_kwargs)
        if not response.content:
            return ""
        return "".join(
            chunk.text
            for chunk in response.content
            if getattr(chunk, "type", "text") == "text" and getattr(chunk, "text", None)
        )
    except Exception as exc:  # noqa: BLE001
        raise LLMClientError(f"Anthropic completion failed: {exc}") from exc
    finally:
        if client_owned_http_client:
            with suppress(Exception):
                client.close()

