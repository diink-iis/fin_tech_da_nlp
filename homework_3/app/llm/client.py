import hashlib
import json
import math
import sqlite3
import time
from dataclasses import asdict
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from ..contracts import GenerationResult, QAError, TokenUsage


class _NoRedirect(HTTPRedirectHandler):
    # Never send a configured API key to a redirect destination.
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _endpoint(base_url: str) -> str:
    url = urlsplit(base_url)
    if (url.scheme not in {"http", "https"} or not url.hostname
            or url.username is not None or url.query or url.fragment):
        raise ValueError("Provide an HTTP(S) API base URL without credentials, query or fragment")
    path = url.path.rstrip("/")
    if not path.endswith("/chat/completions"):
        path += "/chat/completions"
    return urlunsplit(url._replace(path=path))


class ChatClient:
    """Client for providers exposing an OpenAI-compatible chat completions endpoint."""

    def __init__(self, base_url: str, *, api_key: str | None = None,
                 timeout: float = 45, max_attempts: int = 3,
                 token_field: str = "max_tokens", temperature: float | None = None,
                 cache_path: Path | None = None, cache_scope: str = "", json_mode: bool = False) -> None:
        if not math.isfinite(timeout) or timeout <= 0 or max_attempts < 1:
            raise ValueError("Timeout and number of attempts must be positive")
        if token_field not in {"max_tokens", "max_completion_tokens"}:
            raise ValueError("Unsupported output token parameter")
        if temperature is not None and not 0 <= temperature <= 2:
            raise ValueError("Temperature must be between 0 and 2")
        self.endpoint = _endpoint(base_url)
        self._api_key = api_key
        self.timeout = timeout
        self.max_attempts = max_attempts
        self.token_field = token_field
        self.temperature = temperature
        self.json_mode = json_mode
        self.cache_path = cache_path
        self.cache_scope = cache_scope
        self._opener = build_opener(_NoRedirect())
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(cache_path) as db:
                db.execute("CREATE TABLE IF NOT EXISTS completions (key TEXT PRIMARY KEY, data TEXT)")

    def generate(self, messages: list[dict], *, model: str,
                 max_output_tokens: int, response_schema: dict | None = None) -> GenerationResult:
        if not model.strip() or max_output_tokens < 1:
            raise ValueError("Set a model ID and a positive output token limit")
        payload = {"model": model, "messages": messages, self.token_field: max_output_tokens}
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if response_schema is not None:
            payload["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "qa_answer", "strict": True, "schema": response_schema,
            }}
        elif self.json_mode:
            payload["response_format"] = {"type": "json_object"}
        body = json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
        identity = json.dumps([self.endpoint, self.cache_scope]).encode()
        cache_key = hashlib.sha256(identity + b"\0" + body).hexdigest()
        if self.cache_path is not None:
            with sqlite3.connect(self.cache_path) as db:
                record = db.execute("SELECT data FROM completions WHERE key = ?", (cache_key,)).fetchone()
            if record:
                cached = json.loads(record[0])
                usage = TokenUsage(**cached["usage"]) if cached["usage"] is not None else None
                return GenerationResult(cached["text"], usage, attempts=0, cached=True)

        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        request = Request(self.endpoint, data=body, headers=headers, method="POST")
        for attempt in range(1, self.max_attempts + 1):
            delay = 0.5 * 2 ** min(attempt - 1, 5)
            try:
                with self._opener.open(request, timeout=self.timeout) as response:
                    result = self._parse(response.read(), attempt)
            except HTTPError as exc:
                status = exc.code
                retry_after = exc.headers.get("Retry-After", "") if exc.headers else ""
                exc.close()
                if attempt == self.max_attempts or status not in {408, 429, 500, 502, 503, 504}:
                    raise QAError("llm_http", f"LLM API returned HTTP {status}", attempts=attempt) from None
                if retry_after.isascii() and retry_after.isdigit() and len(retry_after) <= 6:
                    delay = max(delay, int(retry_after))
            except (OSError, HTTPException) as exc:
                if attempt == self.max_attempts:
                    raise QAError("llm_network", f"LLM request failed ({type(exc).__name__})",
                                  attempts=attempt) from None
            else:
                if self.cache_path is not None:
                    with sqlite3.connect(self.cache_path) as db:
                        db.execute("INSERT OR IGNORE INTO completions VALUES (?, ?)",
                                   (cache_key, json.dumps(asdict(result), ensure_ascii=False)))
                return result
            time.sleep(min(delay, 15))
        raise AssertionError("Positive max_attempts must produce a result or an error")

    @staticmethod
    def _parse(body: bytes, attempt: int) -> GenerationResult:
        try:
            data = json.loads(body)
            choice = data["choices"][0]
            content = choice["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError):
            raise QAError("llm_response", "Unexpected chat completion response", attempts=attempt) from None
        if choice.get("finish_reason") not in {None, "stop"} or not isinstance(content, str) or not content.strip():
            raise QAError("llm_response", "The model returned an incomplete or empty response", attempts=attempt)
        raw_usage = data.get("usage")
        usage = None
        if isinstance(raw_usage, dict):
            values = [raw_usage.get(key) for key in ("prompt_tokens", "completion_tokens", "total_tokens")]
            usage = TokenUsage(*(value if type(value) is int and value >= 0 else None for value in values))
        return GenerationResult(content, usage, attempts=attempt)
