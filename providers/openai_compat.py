"""Adapter for OpenAI-compatible HTTP APIs (BETA).

Status: BETA
------------
Intended for OpenAI-compatible ``/v1`` endpoints (e.g. llama-server ``/v1``,
Ollama ``/v1``, vLLM, LM Studio, OpenRouter).

Notes & limitations:
- Expects ``base_url`` to include the version prefix (e.g.
  ``http://127.0.0.1:8080/v1`` or ``https://openrouter.ai/api/v1``).
- Sends only standard OpenAI sampling parameters (``temperature``, ``top_p``,
  optional ``seed``). ``min_p``, ``top_k``, ``repeat_penalty``, and ``xtc`` are
  intentionally omitted so strict APIs do not reject requests with HTTP 400;
  they remain UI-only previews.
- ``top_logprobs`` is capped at 20. Some cloud APIs reject or omit logprobs
  entirely (this adapter surfaces a clear error when ``logprobs`` are missing).
"""

from typing import Any, Callable, Dict, List, Optional

from .base import BaseProvider, normalize_token


def _build_messages(prompt: str, system_prompt: str = "") -> List[Dict[str, str]]:
    messages: List[Dict[str, str]] = []
    sys_text = (system_prompt or "").strip()
    if sys_text:
        messages.append({"role": "system", "content": sys_text})
    messages.append({"role": "user", "content": prompt or ""})
    return messages


class OpenAICompatProvider(BaseProvider):
    """BETA adapter for OpenAI-compatible ``/v1`` inference servers."""

    CAPABILITIES = {
        "supports_native_chat": True,
        "chat_fallback_to_raw": False,
        "max_top_logprobs": 20,
        "beta": True,
    }

    def list_models(self, timeout: int = 30) -> List[Dict[str, Any]]:
        data = self._get_json("/models", timeout=timeout)
        return [
            {"id": item.get("id", ""), "loaded": True}
            for item in data.get("data", [])
        ]

    def next_token_probs(
        self, model: str, prompt: str, top_n: int = 100, system_prompt: str = ""
    ) -> List[Dict[str, Any]]:
        payload: Dict[str, Any] = {
            "model": model,
            "messages": _build_messages(prompt, system_prompt),
            "max_tokens": 1,
            "temperature": 1.0,
            "top_p": 1.0,
            "logprobs": True,
            "top_logprobs": min(top_n, 20),
            "stream": False,
        }
        data = self._post_json("/chat/completions", payload)
        choices = data.get("choices") or []
        if not choices:
            return []

        content_lp = (choices[0].get("logprobs") or {}).get("content") or []
        if not content_lp:
            raise RuntimeError(
                "This OpenAI-compatible endpoint did not return logprobs."
            )

        raw_tokens = content_lp[0].get("top_logprobs") or []
        normalized = [normalize_token(t) for t in raw_tokens]
        normalized.sort(key=lambda x: x["prob"], reverse=True)
        return normalized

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
        payload: Dict[str, Any] = {
            "model": model,
            "messages": _build_messages(prompt, system_prompt),
            "max_tokens": max_tokens,
            "temperature": float(sampling.get("temperature", 1.0)),
            "top_p": float(sampling.get("top_p", 1.0)),
            "logprobs": True,
            "top_logprobs": min(top_n, 20),
            "stream": True,
        }
        if sampling.get("seed") is not None:
            payload["seed"] = int(sampling["seed"])

        for chunk in self._post_stream(
            "/chat/completions",
            payload,
            sse=True,
            should_stop=should_stop,
            register_cancel=register_cancel,
        ):
            choices = chunk.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            delta = choice.get("delta") or {}
            content_lp = (choice.get("logprobs") or {}).get("content") or []
            alts = [normalize_token(t) for t in (content_lp[0].get("top_logprobs") or [])] if content_lp else []

            content = delta.get("content") or ""
            reasoning = delta.get("reasoning_content") or ""
            if content or reasoning or alts:
                on_update({
                    "content": content,
                    "reasoning": reasoning,
                    "alternatives": alts,
                })
