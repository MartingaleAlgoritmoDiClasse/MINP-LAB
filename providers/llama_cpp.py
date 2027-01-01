"""Adapter for llama.cpp's llama-server HTTP API."""

from typing import Any, Callable, Dict, List, Optional

from .base import BaseProvider, normalize_token


class LlamaCppProvider(BaseProvider):
    CAPABILITIES = {
        "supports_native_xtc": True,
    }

    def list_models(self, timeout: int = 30) -> List[Dict[str, Any]]:
        data = self._get_json("/v1/models", timeout=timeout)
        return [{"id": item.get("id", ""), "loaded": True} for item in data.get("data", [])]

    def next_token_probs(
        self, model: str, prompt: str, top_n: int = 100, system_prompt: str = ""
    ) -> List[Dict[str, Any]]:
        payload = {
            "model": model,
            "prompt": self._format_prompt(prompt, system_prompt),
            "n_predict": 1,
            "temperature": 1.0,
            "top_k": 0,
            "top_p": 1.0,
            "min_p": 0.0,
            "n_probs": top_n,
            "samplers": ["temperature", "top_p", "min_p"],
            "stream": False,
        }
        data = self._post_json("/completion", payload)
        probs_block = data.get("completion_probabilities", [])
        if not probs_block:
            return []

        raw_tokens = probs_block[0].get("top_logprobs") or probs_block[0].get("probs", [])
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
        samplers = ["penalties", "temperature", "top_k", "top_p", "min_p"]
        xtc_prob = float(sampling.get("xtc_probability", 0.0))
        if xtc_prob > 0:
            samplers.append("xtc")

        payload = {
            "model": model,
            "prompt": self._format_prompt(prompt, system_prompt),
            "n_predict": max_tokens,
            "temperature": float(sampling.get("temperature", 1.0)),
            "top_k": int(sampling.get("top_k", 0)),
            "top_p": float(sampling.get("top_p", 1.0)),
            "min_p": float(sampling.get("min_p", 0.05)),
            "repeat_penalty": float(sampling.get("repeat_penalty", 1.0)),
            "repeat_last_n": int(sampling.get("repeat_last_n", 64)),
            "xtc_probability": xtc_prob,
            "xtc_threshold": float(sampling.get("xtc_threshold", 0.1)),
            "samplers": samplers,
            "n_probs": top_n,
            "stream": True,
        }
        if sampling.get("seed") is not None:
            payload["seed"] = int(sampling["seed"])

        for chunk in self._post_stream(
            "/completion",
            payload,
            sse=True,
            should_stop=should_stop,
            register_cancel=register_cancel,
        ):
            probs_block = chunk.get("completion_probabilities", [])
            alts = []
            if probs_block:
                raw = probs_block[0].get("top_logprobs") or probs_block[0].get("probs", [])
                alts = [normalize_token(t) for t in raw]
            on_update({
                "content": chunk.get("content", ""),
                "reasoning": chunk.get("reasoning_content", ""),
                "alternatives": alts,
            })
