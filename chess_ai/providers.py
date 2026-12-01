from __future__ import annotations
from abc import ABC, abstractmethod
import json
import os
from pathlib import Path
from threading import Lock
import time
from typing import TypeVar
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from pydantic import BaseModel
from .config import LLMSettings

SchemaT = TypeVar("SchemaT", bound=BaseModel)


def _strict_schema(schema: type[BaseModel]) -> dict[str, object]:
    value = json.loads(json.dumps(schema.model_json_schema()))

    def close(item: object) -> None:
        if isinstance(item, dict):
            properties = item.get("properties")
            if isinstance(properties, dict):
                item["required"] = list(properties)
                item["additionalProperties"] = False
            for child in item.values():
                close(child)
        elif isinstance(item, list):
            for child in item:
                close(child)

    close(value)
    return value


class StructuredProvider(ABC):

    @abstractmethod
    def generate(
        self, schema: type[SchemaT], system: str, payload: dict[str, object]
    ) -> SchemaT:
        raise NotImplementedError

    def metrics(self) -> dict[str, int]:
        return {}


class OpenAIProviderError(Exception):
    """A failed paid request should stop the experiment rather than substitute heuristics."""


class OpenAIProvider(StructuredProvider):

    def __init__(self, settings: LLMSettings) -> None:
        key = os.getenv("OPENAI_API_KEY", "").strip()
        env_file = Path(".env")
        if not key and env_file.is_file():
            for line in env_file.read_text(encoding="utf-8-sig").splitlines():
                name, separator, value = (
                    line.strip().removeprefix("export ").partition("=")
                )
                if separator and name.strip() == "OPENAI_API_KEY":
                    key = value.strip().strip("\"'").strip()
        if not key:
            raise OpenAIProviderError(
                "Set OPENAI_API_KEY in the environment or project .env."
            )
        self._key = key
        self.settings = settings
        self._lock = Lock()
        self._metrics = dict.fromkeys(
            (
                "request_count",
                "retry_count",
                "invalid_json_count",
                "prompt_tokens",
                "cached_prompt_tokens",
                "completion_tokens",
                "reasoning_tokens",
            ),
            0,
        )

    def _bump(self, **counts: int) -> None:
        with self._lock:
            for name, value in counts.items():
                self._metrics[name] += value

    def metrics(self) -> dict[str, int]:
        with self._lock:
            return dict(self._metrics)

    def generate(
        self, schema: type[SchemaT], system: str, payload: dict[str, object]
    ) -> SchemaT:
        body = {
            "model": self.settings.model,
            "instructions": system,
            "input": json.dumps(payload, ensure_ascii=False),
            "max_output_tokens": self.settings.max_output_tokens,
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": schema.__name__,
                    "strict": True,
                    "schema": _strict_schema(schema),
                }
            },
            "store": False,
        }
        if self.settings.reasoning_effort != "none":
            body["reasoning"] = {"effort": self.settings.reasoning_effort}
        request = Request(
            "https://api.openai.com/v1/responses",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        for attempt in range(self.settings.max_retries + 1):
            self._bump(request_count=1)
            try:
                with urlopen(
                    request, timeout=self.settings.timeout_seconds
                ) as response:
                    result = json.load(response)
                break
            except HTTPError as exc:
                try:
                    error_code = json.load(exc).get("error", {}).get("code")
                except (ValueError, AttributeError):
                    error_code = None
                if error_code == "insufficient_quota":
                    raise OpenAIProviderError(
                        "OpenAI HTTP 429: insufficient API quota."
                    ) from None
                if (
                    exc.code != 429
                    and exc.code < 500
                    or attempt == self.settings.max_retries
                ):
                    raise OpenAIProviderError(
                        f"OpenAI request failed (HTTP {exc.code})."
                    ) from None
            except (URLError, TimeoutError):
                if attempt == self.settings.max_retries:
                    raise OpenAIProviderError(
                        "Unable to reach the OpenAI API."
                    ) from None
            self._bump(retry_count=1)
            time.sleep(min(2**attempt, 8))
        usage = result.get("usage") or {}
        self._bump(
            prompt_tokens=usage.get("input_tokens", 0),
            cached_prompt_tokens=(usage.get("input_tokens_details") or {}).get(
                "cached_tokens", 0
            ),
            completion_tokens=usage.get("output_tokens", 0),
            reasoning_tokens=(usage.get("output_tokens_details") or {}).get(
                "reasoning_tokens", 0
            ),
        )
        content = "".join(
            (
                part["text"]
                for item in result.get("output", [])
                if item.get("type") == "message"
                for part in item.get("content", [])
                if part.get("type") == "output_text"
            )
        )
        try:
            return schema.model_validate_json(content)
        except ValueError:
            self._bump(invalid_json_count=1)
            if result.get("status") == "incomplete":
                raise OpenAIProviderError(
                    "OpenAI returned an incomplete response. Check max_output_tokens."
                ) from None
            raise OpenAIProviderError(
                f"OpenAI returned no valid {schema.__name__} output."
            ) from None
