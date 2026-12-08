import logging
import os
from abc import ABC, abstractmethod
from typing import List, Optional

from django.conf import settings

logger = logging.getLogger(__name__)

NVIDIA_BASE_URL = getattr(settings, "NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
NVIDIA_MODEL = getattr(settings, "NVIDIA_MODEL", "nvidia/nemotron-3-ultra")


class LLMClient(ABC):
    """Abstract base class for LLM clients."""

    @abstractmethod
    def generate(self, prompt: str, system_prompt: Optional[str] = None, temperature: float = 0.1) -> str:
        """Generate completion from prompt."""
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """Check if LLM is available."""
        pass

    @property
    def is_mock(self) -> bool:
        """Whether this is a mock client (for testing only)."""
        return False


class NVIDIAClient(LLMClient):
    """NVIDIA Nemotron client via OpenAI-compatible API."""

    def __init__(self):
        self.api_key = getattr(settings, "NVIDIA_API_KEY", None)
        self.base_url = NVIDIA_BASE_URL
        self.model = NVIDIA_MODEL
        self._client = None

        if not self.api_key or self.api_key == "your-nvidia-api-key-here":
            raise RuntimeError(
                "NVIDIA API key not configured. Set NVIDIA_API_KEY in environment or .env file. "
                "For testing, use force_mock=True in verify_claim()."
            )

    def _get_client(self):
        if self._client is None:
            try:
                from openai import OpenAI
                self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
            except Exception as e:
                logger.error("Failed to initialize OpenAI client: %s", e)
                raise
        return self._client

    def generate(self, prompt: str, system_prompt: Optional[str] = None, temperature: float = 0.1) -> str:
        client = self._get_client()

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=1024,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.error("NVIDIA API error: %s", e)
            raise

    def is_available(self) -> bool:
        return True

    @property
    def is_mock(self) -> bool:
        return False


class MockLLMClient(LLMClient):
    """Mock LLM client for testing. MUST only be used with force_mock=True."""

    def __init__(self, responses: Optional[List[str]] = None):
        self.responses = responses or []
        self.call_count = 0

    def generate(self, prompt: str, system_prompt: Optional[str] = None, temperature: float = 0.1) -> str:
        self.call_count += 1
        if self.responses:
            return self.responses[min(self.call_count - 1, len(self.responses) - 1)]
        return "Mock response: The claim is Unverified due to insufficient evidence."

    def is_available(self) -> bool:
        return True

    @property
    def is_mock(self) -> bool:
        return True



_llm_client_instance: Optional[LLMClient] = None



def get_llm_client(force_mock: bool = False) -> LLMClient:
    """Get or create the LLM client instance."""

    global _llm_client_instance

    # Explicit mock requests always get a fresh mock client.
    if force_mock:
        logger.info("Using mock LLM client (force_mock=True)")
        return MockLLMClient()

    # Validate API key BEFORE returning any cached client.
    api_key = getattr(settings, "NVIDIA_API_KEY", None)

    if not api_key or not api_key.strip() or api_key == "your-nvidia-api-key-here":
        raise RuntimeError(
            "NVIDIA_API_KEY not configured. Set NVIDIA_API_KEY in environment or .env file. "
            "For testing, call get_llm_client(force_mock=True)."
        )

    # Return cached real client only after validation.
    if _llm_client_instance is not None:
        if (
            isinstance(_llm_client_instance, NVIDIAClient)
            and _llm_client_instance.api_key == api_key
        ):
            return _llm_client_instance

        _llm_client_instance = None

    client = NVIDIAClient()
    _llm_client_instance = client

    logger.info("Using NVIDIA Nemotron client")
    return client
