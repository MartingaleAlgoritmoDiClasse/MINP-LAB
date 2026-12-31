"""Adapter for Ollama's HTTP API."""

import json
import math
import urllib.request
from typing import Any, Callable, Dict, List, Optional

from .base import BaseProvider


class OllamaProvider(BaseProvider):
    def capabilities(self) -> Dict[str, Any]:
        caps = super().capabilities()
        caps.update({
            "supports_native_chat": False,
            "chat_fallback_to_raw": True,
            "supports_native_xtc": False,
            "max_top_logprobs": 20,
        })
        return caps

    def list_models(self, timeout: int = 30) -> List[Dict[str, Any]]:
        data = self._get_json("/api/tags", timeout=timeout)
        return [{"id": m.get("name", ""), "loaded": True} for m in data.get("models", [])]

    def next_token_probs(
        self, model: str, prompt: str, top_n: int = 100, system_prompt: str = ""
    ) -> List[Dict[str, Any]]:
        payload = {
            "model": model,
            "prompt": self._format_prompt(prompt, system_prompt),
            "raw": True,
            "stream": False,
            "logprobs": True,
            "top_logprobs": min(top_n, 20),
            "options": {
                "num_predict": 1,
                "temperature": 1.0,
                "top_k": 0,
                "top_p": 1.0,
                "min_p": 0.0,
            },
        }
        data = self._post_json("/api/generate", payload)
        logprobs = data.get("logprobs", [])
        if not logprobs:
            return []
        normalized = [
            {
                "token": t.get("token", ""),
                "id": None,
                "logprob": (lp := t.get("logprob", -99.0)),
                "prob": math.exp(lp),
            }
            for t in logprobs[0].get("top_logprobs", [])
        ]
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
        options: Dict[str, Any] = {
            "num_predict": max_tokens,
            "temperature": float(sampling.get("temperature", 1.0)),
            "top_k": int(sampling.get("top_k", 0)),
            "top_p": float(sampling.get("top_p", 1.0)),
            "min_p": float(sampling.get("min_p", 0.05)),
            "repeat_penalty": float(sampling.get("repeat_penalty", 1.0)),
            "repeat_last_n": int(sampling.get("repeat_last_n", 64)),
        }
        if sampling.get("seed") is not None:
            options["seed"] = int(sampling["seed"])

        payload = {
            "model": model,
            "prompt": self._format_prompt(prompt, system_prompt),
            "raw": True,
            "stream": True,
            "logprobs": True,
            "top_logprobs": min(top_n, 20),
            "options": options,
        }
        req = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=600) as resp:
            if register_cancel:
                register_cancel(resp.close)
            for raw_line in resp:
                if should_stop and should_stop():
                    resp.close()
                    break
                line = raw_line.decode("utf-8").strip()
                if not line:
                    continue
                chunk = json.loads(line)
                lp_list = chunk.get("logprobs", [])
                alts = [
                    {
                        "token": t.get("token", ""),
                        "prob": math.exp(lp := t.get("logprob", -99.0)),
                        "logprob": lp,
                    }
                    for t in (lp_list[0].get("top_logprobs", []) if lp_list else [])
                ]
                on_update({
                    "content": chunk.get("response", ""),
                    "reasoning": chunk.get("thinking", ""),
                    "alternatives": alts,
                })
