"""Configuration and implementation for the Ollama provider."""

import json
import math
import re
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit

from llm_eval.providers.exceptions import (
    ProviderConnectionError,
    ProviderHTTPError,
    ProviderResponseError,
    ProviderTimeoutError,
)
from llm_eval.providers.models import ModelResponse
from llm_eval.results.models import Metrics, ModelInfo


def _validate_finite_number(
    value: object,
    field_name: str,
) -> None:
    """Validate that a value is a finite integer or float, excluding bool."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a number")

    try:
        is_finite = math.isfinite(value)
    except OverflowError:
        is_finite = False

    if not is_finite:
        raise ValueError(f"{field_name} must be finite")


def _validate_base_url(value: object) -> str:
    """Validate and normalize an HTTP(S) base URL."""

    if not isinstance(value, str):
        raise TypeError("base_url must be a string")

    if not value or any(char.isspace() for char in value):
        raise ValueError("base_url must be a valid HTTP(S) URL")

    try:
        parsed = urlsplit(value)

        if parsed.scheme not in ("http", "https"):
            raise ValueError("base_url must use HTTP or HTTPS")

        if not parsed.hostname:
            raise ValueError("base_url must include a hostname")

        port = parsed.port

        if port == 0:
            raise ValueError("base_url port must be between 1 and 65535")

        if parsed.username is not None or parsed.password is not None:
            raise ValueError("base_url must not contain credentials")

        if "?" in value or "#" in value:
            raise ValueError("base_url must not contain a query or fragment")

    except ValueError as error:
        raise ValueError(f"Invalid base_url: {error}") from error

    return value.rstrip("/")


@dataclass(frozen=True)
class OllamaProviderConfig:
    """Immutable configuration for a local Ollama provider."""

    model: str
    base_url: str = "http://localhost:11434"
    timeout_seconds: float = 300.0
    temperature: float | None = None
    top_p: float | None = None
    seed: int | None = None

    def __post_init__(self) -> None:
        """Validate configuration values."""

        if not isinstance(self.model, str):
            raise TypeError("model must be a string")

        if not self.model or any(char.isspace() for char in self.model):
            raise ValueError("model must be a non-empty string without whitespace")

        normalized_base_url = _validate_base_url(self.base_url)
        object.__setattr__(self, "base_url", normalized_base_url)

        _validate_finite_number(
            self.timeout_seconds,
            "timeout_seconds",
        )

        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than zero")

        if self.temperature is not None:
            _validate_finite_number(
                self.temperature,
                "temperature",
            )

            if self.temperature < 0:
                raise ValueError("temperature must be non-negative")

        if self.top_p is not None:
            _validate_finite_number(
                self.top_p,
                "top_p",
            )

            if not 0 <= self.top_p <= 1:
                raise ValueError("top_p must be between 0 and 1")

        if self.seed is not None and (
            isinstance(self.seed, bool) or not isinstance(self.seed, int)
        ):
            raise TypeError("seed must be an integer or None")


class OllamaProvider:
    """Provider implementation for local Ollama models."""

    def __init__(self, config: OllamaProviderConfig) -> None:
        """Initialize the provider with its configuration."""

        if not isinstance(config, OllamaProviderConfig):
            raise TypeError("config must be OllamaProviderConfig")

        self.config = config

    def generate_response(self, prompt: str) -> ModelResponse:
        """Generate a response using the configured Ollama model."""
        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string")

        payload = {
            "model": self.config.model,
            "prompt": prompt,
            "stream": False,
        }

        options = {
            key: value
            for key, value in {
                "temperature": self.config.temperature,
                "top_p": self.config.top_p,
                "seed": self.config.seed,
            }.items()
            if value is not None
        }

        if options:
            payload["options"] = options

        request = urllib.request.Request(
            url=f"{self.config.base_url}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(
                request,
                timeout=self.config.timeout_seconds,
            ) as response:
                response_body = response.read()
        except HTTPError as exc:
            raise ProviderHTTPError(
                str(exc),
                status_code=exc.code,
            ) from exc
        except TimeoutError as exc:
            raise ProviderTimeoutError(str(exc)) from exc
        except URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise ProviderTimeoutError(str(exc)) from exc

            raise ProviderConnectionError(str(exc)) from exc
        except HTTPException as exc:
            raise ProviderConnectionError(str(exc)) from exc
        except OSError as exc:
            raise ProviderConnectionError(str(exc)) from exc

        try:
            response_data = json.loads(response_body)

            if not isinstance(response_data, dict):
                raise TypeError("Ollama response must be a JSON object")

            required_fields = ("model", "created_at", "response")

            for field_name in required_fields:
                if field_name not in response_data:
                    raise ValueError(f"Missing required response field: {field_name}")

            model_name = response_data["model"]
            response_text = response_data["response"]
            created_at = response_data["created_at"]

            if not isinstance(model_name, str):
                raise TypeError("model must be a string")

            if not isinstance(response_text, str):
                raise TypeError("response must be a string")

            if not isinstance(created_at, str):
                raise TypeError("created_at must be a string")

            normalized_timestamp = (
                f"{created_at[:-1]}+00:00" if created_at.endswith("Z") else created_at
            )

            normalized_timestamp = re.sub(
                r"(\.\d{6})\d+(?=[+-]\d{2}:\d{2}$)",
                r"\1",
                normalized_timestamp,
            )

            timestamp = datetime.fromisoformat(normalized_timestamp)

            if timestamp.tzinfo is None or timestamp.utcoffset() is None:
                raise ValueError("created_at must be timezone-aware")

            metric_fields = (
                "total_duration",
                "prompt_eval_count",
                "eval_count",
            )

            for field_name in metric_fields:
                value = response_data.get(field_name)

                if value is not None:
                    if isinstance(value, bool) or not isinstance(value, int):
                        raise TypeError(f"{field_name} must be an integer")

                    if value < 0:
                        raise ValueError(f"{field_name} must be non-negative")

            total_duration = response_data.get("total_duration")
            input_tokens = response_data.get("prompt_eval_count")
            output_tokens = response_data.get("eval_count")

            metrics = Metrics(
                latency_ms=(
                    total_duration / 1_000_000 if total_duration is not None else None
                ),
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=(
                    input_tokens + output_tokens
                    if input_tokens is not None and output_tokens is not None
                    else None
                ),
                estimated_cost=None,
            )

            model_info = ModelInfo(
                provider="ollama",
                name=model_name,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                seed=self.config.seed,
            )

            return ModelResponse(
                model_info=model_info,
                response_text=response_text,
                metrics=metrics,
                timestamp=timestamp,
            )

        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ProviderResponseError(
                f"Invalid JSON response from Ollama: {exc}"
            ) from exc
        except (TypeError, ValueError, OverflowError) as exc:
            raise ProviderResponseError(f"Invalid response from Ollama: {exc}") from exc
