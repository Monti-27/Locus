from __future__ import annotations

import http.client
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

RETRY_AFTER_SECONDS = (2, 8, 30, 90)
TIMEOUT_SECONDS = 180


@dataclass(frozen=True)
class Reply:
    message: dict
    prompt_tokens: int
    completion_tokens: int


class ChatClient:
    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None):
        self.model = model
        self.url = (base_url or os.environ["LOCUS_LLM_BASE_URL"]).rstrip("/") + "/chat/completions"
        self.api_key = api_key or os.environ.get("LOCUS_LLM_API_KEY", "")

    def __call__(self, messages: list[dict], tools: list[dict]) -> Reply:
        payload = json.dumps(
            {"model": self.model, "messages": messages, "tools": tools, "tool_choice": "auto"}
        ).encode()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        for pause in (*RETRY_AFTER_SECONDS, None):
            request = urllib.request.Request(self.url, data=payload, headers=headers)
            try:
                with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
                    body = json.load(response)
                usage = body.get("usage") or {}
                return Reply(
                    body["choices"][0]["message"],
                    usage.get("prompt_tokens", 0),
                    usage.get("completion_tokens", 0),
                )
            except urllib.error.HTTPError as error:
                retryable = error.code == 429 or error.code >= 500
                if not retryable or pause is None:
                    raise RuntimeError(f"model endpoint answered {error.code}: {error.read()[:300]!r}") from error
            except (OSError, http.client.HTTPException) as error:
                if pause is None:
                    raise RuntimeError(f"model endpoint unreachable: {error}") from error
            time.sleep(pause)
        raise AssertionError("unreachable")
