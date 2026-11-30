import re
from typing import Any, Protocol

import httpx

from servertools.core.exceptions import UpstreamError

_DEEPINFRA_CHAT_URL = "https://api.deepinfra.com/v1/openai/chat/completions"
_THINK_BLOCK_RE = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", re.DOTALL | re.IGNORECASE)


class LLMClient(Protocol):
    async def complete(
        self,
        *,
        system: str,
        user: str,
        max_tokens: int = 128,
        temperature: float = 0.2,
    ) -> str: ...


class DeepInfraClient:
    """Shared async DeepInfra (OpenAI-compatible) chat completions client."""

    def __init__(self, api_key: str, model: str, http_client: httpx.AsyncClient) -> None:
        self._api_key = api_key
        self._model = model
        self._http = http_client

    async def complete(
        self,
        *,
        system: str,
        user: str,
        max_tokens: int = 128,
        temperature: float = 0.2,
    ) -> str:
        if not self._api_key:
            raise UpstreamError("DEEPINFRA_API_KEY is not configured")

        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        try:
            response = await self._http.post(_DEEPINFRA_CHAT_URL, json=payload, headers=headers)
            response.raise_for_status()
            data: dict[str, Any] = response.json()
        except httpx.HTTPError as exc:
            raise UpstreamError(f"DeepInfra request failed: {exc}") from exc
        except ValueError as exc:
            raise UpstreamError("DeepInfra returned invalid JSON") from exc

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise UpstreamError("DeepInfra returned no choices")

        content = choices[0].get("message", {}).get("content")
        if not isinstance(content, str):
            raise UpstreamError("DeepInfra returned empty message content")

        cleaned = _THINK_BLOCK_RE.sub("", content).strip()
        if not cleaned:
            raise UpstreamError("DeepInfra returned blank completion")
        return cleaned
