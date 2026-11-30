import asyncio

import httpx
import pytest

from servertools.core.exceptions import UpstreamError
from servertools.core.llm import DeepInfraClient


def test_deepinfra_client_completes_and_strips_think_tags() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer test-key"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": "<think>analyzing</think>\nrain in 3h"}}
                ]
            },
        )

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = DeepInfraClient(
                api_key="test-key", model="google/gemma-4-31B-it", http_client=http
            )
            result = await client.complete(system="sys", user="usr")
            assert result == "rain in 3h"

    asyncio.run(run())


def test_deepinfra_client_missing_key_raises_upstream_error() -> None:
    async def run() -> None:
        async with httpx.AsyncClient() as http:
            client = DeepInfraClient(api_key="", model="google/gemma-4-31B-it", http_client=http)
            with pytest.raises(UpstreamError, match="DEEPINFRA_API_KEY"):
                await client.complete(system="sys", user="usr")

    asyncio.run(run())


def test_deepinfra_client_http_error_raises_upstream_error() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="overloaded")

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = DeepInfraClient(
                api_key="test-key", model="google/gemma-4-31B-it", http_client=http
            )
            with pytest.raises(UpstreamError, match="DeepInfra request failed"):
                await client.complete(system="sys", user="usr")

    asyncio.run(run())
