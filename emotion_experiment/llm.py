"""LLM backends: a small replaceable interface plus an OpenAI implementation."""

import logging
import time
from typing import Callable, Protocol

DEFAULT_MODEL = "gpt-4o-mini"

logger = logging.getLogger("emotion_experiment.llm")


class LLMError(RuntimeError):
    """Raised when the model could not produce an answer (after retries)."""


class LLMBackend(Protocol):
    """Interface that detectors and the response generator depend on."""

    model_name: str

    def complete_json(self, system: str, user: str) -> str:
        """Return the raw JSON text produced for a classification task."""

    def chat(self, messages: list[dict], temperature: float = 0.7) -> str:
        """Return a free-text chat completion."""


class OpenAIBackend:
    """OpenAI chat-completions backend with timeout and rate-limit handling."""

    def __init__(
        self,
        client=None,
        model: str = DEFAULT_MODEL,
        timeout: float = 30.0,
        max_retries: int = 3,
        backoff: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if client is None:
            from openai import OpenAI

            # The key is read from the OPENAI_API_KEY environment variable.
            client = OpenAI()
        self.client = client
        self.model_name = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff = backoff
        self._sleep = sleep

    def complete_json(self, system: str, user: str) -> str:
        return self._request(
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )

    def chat(self, messages: list[dict], temperature: float = 0.7) -> str:
        return self._request(messages=messages, temperature=temperature)

    def _request(self, **kwargs) -> str:
        from openai import APIConnectionError, APITimeoutError, RateLimitError

        retryable = (RateLimitError, APITimeoutError, APIConnectionError)
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name, timeout=self.timeout, **kwargs
                )
                content = response.choices[0].message.content if response.choices else None
                if not content:
                    raise LLMError("The model returned an empty response")
                return content
            except retryable as error:
                last_error = error
                logger.warning(
                    "LLM request failed (%s), attempt %d/%d",
                    type(error).__name__, attempt + 1, self.max_retries + 1,
                )
                if attempt < self.max_retries:
                    self._sleep(self.backoff * 2**attempt)
            except LLMError:
                raise
            except Exception as error:
                raise LLMError(f"{type(error).__name__}: {error}") from error
        raise LLMError(f"{type(last_error).__name__}: {last_error}") from last_error
