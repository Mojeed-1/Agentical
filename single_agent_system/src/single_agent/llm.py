"""Minimal OpenAI-compatible chat-completions client using urllib."""

import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from typing import Any


class ModelRequestError(RuntimeError):
    """Raised when the model endpoint cannot complete a request."""


class OpenAICompatibleClient:
    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        timeout_seconds: int = 60,
    ) -> None:
        self.api_key = api_key
        self.endpoint = f"{base_url.rstrip('/')}/chat/completions"
        self.model = model
        self.timeout_seconds = timeout_seconds

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        payload = json.dumps({
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
        }).encode("utf-8")
        request = Request(
            self.endpoint,
            data=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:
                body = response.read()
        except HTTPError as exc:
            detail = exc.read(1000).decode("utf-8", errors="replace")
            raise ModelRequestError(
                f"Model endpoint returned HTTP {exc.code}: {detail}"
            ) from exc
        except URLError as exc:
            raise ModelRequestError(f"Could not reach model endpoint: {exc.reason}") from exc
        except TimeoutError as exc:
            raise ModelRequestError("Model endpoint request timed out.") from exc

        try:
            result = json.loads(body)
        except json.JSONDecodeError as exc:
            raise ModelRequestError("Model endpoint returned invalid JSON.") from exc

        try:
            message = result["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ModelRequestError(
                "Model endpoint response is missing choices[0].message."
            ) from exc
        if not isinstance(message, dict):
            raise ModelRequestError("Model endpoint returned a malformed assistant message.")
        return message
