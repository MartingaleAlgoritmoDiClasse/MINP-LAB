"""Abstract provider contracts used by MinP-Lab.

Providers expose a common surface to the rest of the app while hiding backend
specific HTTP details (llama.cpp vs Ollama and capability differences such as
XTC or max top-logprobs).
"""

import json
import math
import urllib.request
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, Iterator, List, Optional


def normalize_token(t: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize a backend token logprob entry into the shared frontend shape."""
    logprob = t.get("logprob")
    prob = t.get("prob")
    if prob is None and logprob is not None:
        prob = math.exp(logprob)
    if logprob is None and prob is not None and prob > 0:
        logprob = math.log(prob)
    return {
        "token": t.get("token", t.get("tok_str", "")),
        "id": t.get("id"),
        "logprob": logprob if logprob is not None else -99.0,
        "prob": prob if prob is not None else 0.0,
    }


class BaseProvider(ABC):
    """Common interface implemented by every supported backend provider."""

    DEFAULT_CAPABILITIES: Dict[str, Any] = {
        "supports_native_chat": False,
        "chat_fallback_to_raw": True,
        "supports_native_xtc": False,
        "max_top_logprobs": None,
    }
    CAPABILITIES: Dict[str, Any] = {}

    def __init__(self, base_url: str, api_key: Optional[str] = None):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _get_json(self, path: str, timeout: int = 30) -> Dict[str, Any]:
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            headers=self._headers(),
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _post_json(self, path: str, payload: Dict[str, Any], timeout: int = 180) -> Dict[str, Any]:
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _post_stream(
        self,
        path: str,
        payload: Dict[str, Any],
        *,
        sse: bool = True,
        timeout: int = 600,
        should_stop: Optional[Callable[[], bool]] = None,
        register_cancel: Optional[Callable[[Callable[[], None]], None]] = None,
    ) -> Iterator[Dict[str, Any]]:
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if register_cancel:
                register_cancel(resp.close)
            for raw_line in resp:
                if should_stop and should_stop():
                    resp.close()
                    break
                line = raw_line.decode("utf-8").strip()
                if not line:
                    continue
                if sse:
                    if not line.startswith("data:"):
                        continue
                    line = line[5:].strip()
                    if line == "[DONE]":
                        break
                yield json.loads(line)

    def _format_prompt(self, prompt: str, system_prompt: str = "") -> str:
        """Prepend an optional system prompt without chat turn markers.

        MinP-Lab uses raw completion/generate endpoints for next-token
        inspection and continuation. Adding turn delimiters like
        ``### Assistant:`` causes the model to treat the prompt as a completed
        user message instead of continuing it.
        """
        user_prompt = prompt or ""
        system_prompt = (system_prompt or "").strip()
        if not system_prompt:
            return user_prompt
        return f"{system_prompt}\n\n{user_prompt}"

    def capabilities(self) -> Dict[str, Any]:
        """Describe backend capabilities relevant to the frontend."""
        return {**self.DEFAULT_CAPABILITIES, **self.CAPABILITIES}

    @abstractmethod
    def list_models(self, timeout: int = 30) -> List[Dict[str, Any]]:
        """Returns [{'id': str, 'loaded': bool}, ...]."""

    @abstractmethod
    def next_token_probs(
        self, model: str, prompt: str, top_n: int = 100, system_prompt: str = ""
    ) -> List[Dict[str, Any]]:
        """Returns [{'token': str, 'id': int|None, 'logprob': float, 'prob': float}, ...]."""

    @abstractmethod
    def generate_stream(
        self,
        model: str,
        prompt: str,
        max_tokens: int,
        sampling: Dict[str, Any],
        on_update: Callable[[Dict[str, Any]], None],
        top_n: int = 20,
        system_prompt: str = "",
        should_stop: Optional[Callable[[], bool]] = None,
        register_cancel: Optional[Callable[[Callable[[], None]], None]] = None,
    ) -> None:
        """Calls on_update(delta_dict) as token/logprob/reasoning updates arrive."""
