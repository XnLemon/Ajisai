"""Transport selection for OpenAI-compatible endpoints."""

from unittest.mock import patch

from ajisai.providers.openai_provider import OpenAIEmbeddingProvider, OpenAILLMProvider


def test_only_loopback_skips_system_proxy() -> None:
    module = "ajisai.providers.openai_provider"
    with (
        patch(f"{module}.DefaultAsyncHttpxClient") as transport,
        patch(f"{module}.AsyncOpenAI") as sdk,
    ):
        for factory in (OpenAILLMProvider, OpenAIEmbeddingProvider):
            for host in ("127.0.0.1", "localhost", "[::1]"):
                factory(api_key="test", base_url=f"http://{host}:8317/v1", model="m", timeout=20)
                transport.assert_called_once_with(trust_env=False)
                assert sdk.call_args.kwargs["http_client"] is transport.return_value
                transport.reset_mock()

            factory(api_key="test", base_url="https://localhost.example.org/v1", model="m", timeout=20)
            transport.assert_not_called()
            assert sdk.call_args.kwargs["http_client"] is None
