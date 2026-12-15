"""Shared helpers for invoking configurable LLM backends.

This module provides a single entry point for chat completions that talks to
OpenAI-compatible ``/chat/completions`` endpoints. The supported providers are
Ark (``ark``) and ZAN (``zan``); both are OpenAI-compatible. Import and call
``chat_completion`` (or ``chat_completion_text``) everywhere in the project so
that switching providers only requires updating ``configure_llm`` or
environment variables.

Usage example:

```
from app.ai_model import chat_completion_text

markdown = await chat_completion_text(
  messages=[{"role": "system", "content": "..."}, {"role": "user", "content": prompt}],
  model="deepseek-r1-250528",
)
```

Set environment variables or call ``configure_llm`` once during program start
to select the provider and credentials.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sqlite3
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional

import httpx
from app.database import add_llm_token_usage
from app.runtime_config import (
  get_ark_chat_completions_endpoint,
  get_runtime_bool,
  get_runtime_int,
  get_runtime_value,
  get_zan_chat_completions_endpoint,
)

logger = logging.getLogger(__name__)


class LLMProvider(str, Enum):
  """Supported chat completion providers."""

  ARK = "ark"
  ZAN = "zan"


@dataclass
class LLMSettings:
  """Configuration for the active LLM provider."""

  provider: LLMProvider
  enable_thinking: bool = False
  ark_endpoint: str = "https://ark.cn-beijing.volces.com/api/v3/chat/completions"
  ark_api_key: Optional[str] = None
  ark_model: Optional[str] = None
  zan_endpoint: Optional[str] = None
  zan_api_key: Optional[str] = None
  zan_model: Optional[str] = None
  request_timeout: float = 60.0


@dataclass
class ChatCompletionResult:
  """Normalized chat completion response."""

  content: str
  raw: Dict[str, Any]
  provider: LLMProvider

  @property
  def tool_calls(self) -> list[dict[str, Any]]:
    choices = self.raw.get("choices") or []
    if not choices:
      return []
    return choices[0]["message"].get("tool_calls") or []


_settings: Optional[LLMSettings] = None

# Global concurrency bound for LLM calls. A busy group chat can otherwise fan
# out into probe + generation + repair + sticker + memory calls without limit.
_LLM_SEMAPHORE: Optional[asyncio.Semaphore] = None
_LLM_SEMAPHORE_LIMIT: Optional[int] = None
_LLM_SEMAPHORE_LOOP: Optional[asyncio.AbstractEventLoop] = None


def _llm_semaphore() -> Optional[asyncio.Semaphore]:
  """Return the process-wide LLM semaphore for the running event loop.

  Semaphores are loop-affine. Recreate when the limit changes or the caller
  is on a different loop than the one that created the cached semaphore.
  """
  global _LLM_SEMAPHORE, _LLM_SEMAPHORE_LIMIT, _LLM_SEMAPHORE_LOOP
  limit = get_runtime_int("LLM_MAX_CONCURRENCY", 4)
  if limit <= 0:
    return None
  loop = asyncio.get_running_loop()
  if _LLM_SEMAPHORE is None or _LLM_SEMAPHORE_LIMIT != limit or _LLM_SEMAPHORE_LOOP is not loop:
    _LLM_SEMAPHORE = asyncio.Semaphore(limit)
    _LLM_SEMAPHORE_LIMIT = limit
    _LLM_SEMAPHORE_LOOP = loop
  return _LLM_SEMAPHORE


def configure_llm(
  *,
  provider: Optional[str | LLMProvider] = None,
  enable_thinking: Optional[bool] = None,
  ark_endpoint: Optional[str] = None,
  ark_api_key: Optional[str] = None,
  ark_model: Optional[str] = None,
  zan_endpoint: Optional[str] = None,
  zan_api_key: Optional[str] = None,
  zan_model: Optional[str] = None,
  request_timeout: Optional[float] = None,
) -> None:
  """Override LLM configuration at runtime."""

  global _settings

  settings = _load_settings_from_env()

  if provider is not None:
    settings.provider = _coerce_provider(provider)
  if enable_thinking is not None:
    settings.enable_thinking = bool(enable_thinking)
  # When provider is omitted, keep the env-selected provider from
  # _load_settings_from_env() instead of overriding based on credentials.

  if ark_endpoint is not None:
    settings.ark_endpoint = ark_endpoint
  if ark_api_key is not None:
    settings.ark_api_key = ark_api_key
  if ark_model is not None:
    settings.ark_model = ark_model
  if zan_endpoint is not None:
    settings.zan_endpoint = zan_endpoint
  if zan_api_key is not None:
    settings.zan_api_key = zan_api_key
  if zan_model is not None:
    settings.zan_model = zan_model
  if request_timeout is not None:
    settings.request_timeout = request_timeout

  _settings = settings


def get_settings() -> LLMSettings:
  """Return cached LLM settings, loading from env if necessary."""

  global _settings
  if _settings is None:
    _settings = _load_settings_from_env()
  return _settings


def _load_settings_from_env() -> LLMSettings:
  provider_env = get_runtime_value("LLM_PROVIDER")
  if provider_env:
    provider = _coerce_provider(provider_env)
  elif get_runtime_value("ARK_API_KEY"):
    # Prefer Ark when both key sets are present and LLM_PROVIDER is unset.
    # Auto-selecting Zan would silently retarget existing Ark deployments.
    provider = LLMProvider.ARK
  elif get_runtime_value("ZAN_API_KEY"):
    provider = LLMProvider.ZAN
  else:
    provider = LLMProvider.ARK

  settings = LLMSettings(provider=provider)
  settings.enable_thinking = get_runtime_bool("LLM_ENABLE_THINKING", False)

  settings.ark_endpoint = get_ark_chat_completions_endpoint() or settings.ark_endpoint
  settings.ark_api_key = get_runtime_value("ARK_API_KEY") or None
  settings.ark_model = get_runtime_value("ARK_MODEL") or None

  settings.zan_endpoint = get_zan_chat_completions_endpoint() or None
  settings.zan_api_key = get_runtime_value("ZAN_API_KEY") or None
  settings.zan_model = get_runtime_value("ZAN_MODEL") or None

  timeout_env = get_runtime_value("LLM_REQUEST_TIMEOUT")
  if timeout_env:
    try:
      settings.request_timeout = float(timeout_env)
    except ValueError:
      logger.warning("Invalid LLM_REQUEST_TIMEOUT=%s", timeout_env)

  return settings


def _coerce_provider(provider: str | LLMProvider) -> LLMProvider:
  if isinstance(provider, LLMProvider):
    return provider
  normalized = (provider or "").strip().lower()
  if normalized in {LLMProvider.ZAN.value, "openai_compatible", "openai-compatible"}:
    return LLMProvider.ZAN
  if normalized == LLMProvider.ARK.value:
    return LLMProvider.ARK
  if normalized in {"azure", "azure_openai", "azure-openai", "azureopenai", "ollama"}:
    raise ValueError(
      f"LLM provider {normalized!r} is no longer supported; use 'ark' or 'zan'."
    )
  raise ValueError(
    f"Unknown LLM provider {provider!r}; supported providers: ark, zan."
  )


def _clean_dict(payload: Dict[str, Any]) -> Dict[str, Any]:
  return {k: v for k, v in payload.items() if v is not None}


def _cache_usage_fields(value: Any) -> Any:
  if not isinstance(value, dict):
    return None
  fields: Dict[str, Any] = {}
  for key, nested_value in value.items():
    nested = _cache_usage_fields(nested_value)
    if "cache" in key.lower():
      fields[key] = nested_value
    elif nested:
      fields[key] = nested
  return fields or None


def _log_cache_metadata(provider: LLMProvider, response: Any, data: Dict[str, Any]) -> None:
  """Log provider cache telemetry when explicitly enabled, without prompt data."""
  if not get_runtime_bool("LLM_LOG_CACHE_HEADERS", False):
    return
  headers = getattr(response, "headers", {})
  cache_headers = {
    str(name): str(value)
    for name, value in getattr(headers, "items", lambda: [])()
    if "cache" in str(name).lower()
  }
  cache_usage = _cache_usage_fields(data.get("usage"))
  logger.info("LLM cache telemetry provider=%s headers=%s usage=%s", provider.value, cache_headers, cache_usage or {})


async def record_response_token_usage(data: Any) -> None:
  """Record provider-reported tokens from Chat Completions or Responses."""
  usage = data.get("usage") if isinstance(data, dict) else None
  if not isinstance(usage, dict):
    return

  def valid_count(value: Any) -> bool:
    return type(value) is int and value >= 0

  total = usage.get("total_tokens")
  if not valid_count(total):
    for input_key, output_key in (("prompt_tokens", "completion_tokens"), ("input_tokens", "output_tokens")):
      input_tokens, output_tokens = usage.get(input_key), usage.get(output_key)
      if valid_count(input_tokens) and valid_count(output_tokens):
        total = input_tokens + output_tokens
        break
    else:
      return

  if total == 0:
    return
  try:
    await add_llm_token_usage(total, recorded_at=int(time.time()))
  except (OSError, OverflowError, sqlite3.Error):
    # A statistics write failure must not discard an otherwise usable response.
    logger.warning("Could not record LLM token usage", exc_info=True)


async def chat_completion(
  *,
  messages: List[Dict[str, Any]],
  model: Optional[str] = None,
  provider: Optional[str | LLMProvider] = None,
  response_format: Optional[Dict[str, Any]] = None,
  temperature: Optional[float] = None,
  max_tokens: Optional[int] = None,
  top_p: Optional[float] = None,
  tools: Optional[List[Dict[str, Any]]] = None,
  tool_choice: Optional[Any] = None,
  extra_body: Optional[Dict[str, Any]] = None,
) -> ChatCompletionResult:
  """Send a chat completion request to the configured provider."""

  settings = get_settings()
  active_provider = _coerce_provider(provider or settings.provider)
  semaphore = _llm_semaphore()

  if semaphore is None:
    return await _chat_completion_openai_compatible(
      settings=settings,
      provider=active_provider,
      messages=messages,
      model=model,
      response_format=response_format,
      temperature=temperature,
      max_tokens=max_tokens,
      top_p=top_p,
      tools=tools,
      tool_choice=tool_choice,
      extra_body=extra_body,
    )

  async with semaphore:
    return await _chat_completion_openai_compatible(
      settings=settings,
      provider=active_provider,
      messages=messages,
      model=model,
      response_format=response_format,
      temperature=temperature,
      max_tokens=max_tokens,
      top_p=top_p,
      tools=tools,
      tool_choice=tool_choice,
      extra_body=extra_body,
    )


async def _chat_completion_openai_compatible(
  *,
  settings: LLMSettings,
  provider: LLMProvider,
  messages: List[Dict[str, Any]],
  model: Optional[str],
  response_format: Optional[Dict[str, Any]],
  temperature: Optional[float],
  max_tokens: Optional[int],
  top_p: Optional[float],
  tools: Optional[List[Dict[str, Any]]],
  tool_choice: Optional[Any],
  extra_body: Optional[Dict[str, Any]],
) -> ChatCompletionResult:
  """Shared OpenAI-compatible chat completion request for Ark and ZAN."""

  if provider == LLMProvider.ARK:
    endpoint = settings.ark_endpoint
    api_key = settings.ark_api_key
    default_model = settings.ark_model
    if not api_key:
      raise RuntimeError("ARK_API_KEY is not configured.")
    # Ark does not accept response_format on this endpoint; keep relying on
    # prompt instructions instead of sending an unsupported field.
    if response_format is not None:
      logger.info(
        "Ark provider does not support response_format; dropping %s and relying on prompt instructions instead",
        response_format,
      )
    effective_response_format: Optional[Dict[str, Any]] = None
  else:
    endpoint = settings.zan_endpoint
    api_key = settings.zan_api_key
    default_model = settings.zan_model
    if not api_key or not endpoint:
      raise RuntimeError("ZAN_API_KEY and ZAN_OPENAI_BASE_URL must be configured for provider=zan.")
    effective_response_format = response_format

  payload: Dict[str, Any] = {
    "model": model or default_model,
    "messages": messages,
    "temperature": temperature,
    "max_tokens": max_tokens,
    "top_p": top_p,
    "response_format": effective_response_format,
    "tools": tools,
    "tool_choice": tool_choice,
    "thinking": {"type": "enabled" if settings.enable_thinking else "disabled"},
  }
  if extra_body:
    payload.update(extra_body)

  headers = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {api_key}",
  }

  async with httpx.AsyncClient(timeout=settings.request_timeout) as client:
    response = await client.post(endpoint, headers=headers, json=_clean_dict(payload))

  response.raise_for_status()
  data = response.json()
  await record_response_token_usage(data)
  _log_cache_metadata(provider, response, data)
  content = ""
  try:
    content = data["choices"][0]["message"].get("content", "")
  except (KeyError, IndexError, TypeError):
    logger.warning("%s response missing content", provider.value.upper())

  return ChatCompletionResult(content=content or "", raw=data, provider=provider)


async def _chat_completion_ark(
  settings: Optional[LLMSettings] = None,
  **kwargs: Any,
) -> ChatCompletionResult:
  """Send a chat completion to the Ark endpoint (compat wrapper)."""
  return await _chat_completion_openai_compatible(
    settings=settings or get_settings(),
    provider=LLMProvider.ARK,
    **kwargs,
  )


async def _chat_completion_zan(
  settings: Optional[LLMSettings] = None,
  **kwargs: Any,
) -> ChatCompletionResult:
  """Send a chat completion to the ZAN endpoint (compat wrapper)."""
  return await _chat_completion_openai_compatible(
    settings=settings or get_settings(),
    provider=LLMProvider.ZAN,
    **kwargs,
  )


async def chat_completion_text(**kwargs: Any) -> str:
  """Return only the assistant message content for a chat completion."""

  result = await chat_completion(**kwargs)
  return result.content


def _build_test_messages(user_prompt: str, system_prompt: str) -> List[Dict[str, Any]]:
  return [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": user_prompt},
  ]


def _default_model_for_provider(settings: LLMSettings, provider: LLMProvider) -> Optional[str]:
  if provider == LLMProvider.ARK:
    return settings.ark_model
  return settings.zan_model


async def _run_diagnostic(args: argparse.Namespace) -> None:
  if args.ark_api_key or args.ark_model:
    configure_llm(ark_api_key=args.ark_api_key, ark_model=args.ark_model)

  settings = get_settings()
  provider = _coerce_provider(args.provider or settings.provider)

  messages = _build_test_messages(args.user_prompt, args.system_prompt)

  logger.info(
    "Running diagnostic call",
    extra={
      "provider": provider.value,
      "model": args.model,
      "temperature": args.temperature,
      "max_tokens": args.max_tokens,
      "top_p": args.top_p,
    },
  )

  if args.dry_run:
    payload = _clean_dict(
      {
        "model": args.model or _default_model_for_provider(settings, provider),
        "messages": messages,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "top_p": args.top_p,
        "response_format": None,
      }
    )
    print("Dry run payload:")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return

  try:
    result = await chat_completion(
      messages=messages,
      model=args.model,
      provider=provider,
      temperature=args.temperature,
      max_tokens=args.max_tokens,
      top_p=args.top_p,
    )
  except httpx.HTTPStatusError as exc:
    print("HTTP error while requesting chat completion:")
    print(f"Status: {exc.response.status_code} {exc.response.reason_phrase}")
    print(f"URL: {exc.request.url}")
    try:
      body = exc.response.json()
      print("Response JSON:")
      print(json.dumps(body, indent=2, ensure_ascii=False))
    except json.JSONDecodeError:
      print("Response Text:")
      print(exc.response.text)
    raise

  print("Completion succeeded. Provider:", result.provider.value)
  print("Content:\n", result.content)


def main() -> None:
  parser = argparse.ArgumentParser(description="Run a diagnostic chat completion call")
  parser.add_argument("--provider", choices=[p.value for p in LLMProvider], help="Force provider instead of env")
  parser.add_argument("--model", help="Override model/deployment name")
  parser.add_argument("--temperature", type=float, default=None)
  parser.add_argument("--top-p", dest="top_p", type=float, default=None)
  parser.add_argument("--max-tokens", dest="max_tokens", type=int, default=None)
  parser.add_argument(
    "--system-prompt",
    default="You are a helpful assistant that replies briefly.",
    help="System prompt for the diagnostic request",
  )
  parser.add_argument(
    "--user-prompt",
    default="Reply with the single word 'pong' if you received this message.",
    help="User message for the diagnostic request",
  )
  parser.add_argument("--dry-run", action="store_true", help="Print payload without sending the request")
  parser.add_argument("--ark-api-key", help="Override ARK_API_KEY for this run")
  parser.add_argument("--ark-model", help="Override ARK_MODEL for this run")

  args = parser.parse_args()

  logging.basicConfig(level=logging.INFO)

  asyncio.run(_run_diagnostic(args))


if __name__ == "__main__":
  main()
