"""MinP-Lab local HTTP server."""

import json
import os
import threading
import time
import uuid
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional
from urllib.parse import parse_qs, urlparse

from providers import get_provider

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
JOBS: Dict[str, Dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()

HOST = os.environ.get("HOST", "127.0.0.1")
MAX_TOP_N = int(os.environ.get("MAX_TOP_N", "100"))
MAX_MAX_TOKENS = int(os.environ.get("MAX_MAX_TOKENS", "512"))
MAX_CONCURRENT_JOBS = int(os.environ.get("MAX_CONCURRENT_JOBS", "2"))
MAX_STORED_JOBS = int(os.environ.get("MAX_STORED_JOBS", "20"))
JOB_TTL_SECONDS = int(os.environ.get("JOB_TTL_SECONDS", "1800"))
CHECK_ORIGIN = os.environ.get("CHECK_ORIGIN", "0") == "1"
ALLOWED_ORIGINS = {
    o.strip().rstrip("/")
    for o in os.environ.get("ALLOWED_ORIGINS", "").split(",")
    if o.strip()
}

DEFAULT_TARGETS = {
    "llama_cpp": os.environ.get("LLAMA_CPP_URL", "http://127.0.0.1:8089"),
    "ollama": os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434"),
    "openai_compat": os.environ.get("OPENAI_COMPAT_URL", "http://127.0.0.1:8089/v1"),
}


def _count_active_jobs_locked() -> int:
    return sum(1 for j in JOBS.values() if not j.get("done"))


def _clamp_int(value: Any, default: int, min_value: int, max_value: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return max(min_value, min(parsed, max_value))


def _cleanup_jobs_locked() -> None:
    now = time.time()
    for job_id, job in list(JOBS.items()):
        if job.get("done") and now - float(job.get("updated_at", now)) > JOB_TTL_SECONDS:
            JOBS.pop(job_id, None)

    completed = [
        (job_id, float(job.get("updated_at", 0)))
        for job_id, job in JOBS.items()
        if job.get("done")
    ]
    if len(completed) <= MAX_STORED_JOBS:
        return

    completed.sort(key=lambda item: item[1], reverse=True)
    for job_id, _ in completed[MAX_STORED_JOBS:]:
        JOBS.pop(job_id, None)


def _public_job_view(job: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "reasoning": job.get("reasoning", ""),
        "content": job.get("content", ""),
        "history": job.get("history", []),
        "done": bool(job.get("done")),
        "error": job.get("error"),
        "stop_requested": bool(job.get("stop_requested")),
        "stopped": bool(job.get("stopped")),
    }


class AppHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=STATIC_DIR, **kwargs)

    def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(length).decode("utf-8")) if length else {}

    def _read_json_or_400(self) -> Optional[Dict[str, Any]]:
        try:
            return self._read_json()
        except (ValueError, json.JSONDecodeError):
            self._send_json(400, {"error": "invalid JSON body"})
            return None

    def _check_origin_or_403(self) -> bool:
        if not CHECK_ORIGIN and not ALLOWED_ORIGINS:
            return True
        origin = (self.headers.get("Origin") or "").rstrip("/")
        if not origin:
            return True
        if ALLOWED_ORIGINS and origin in ALLOWED_ORIGINS:
            return True
        host = (self.headers.get("Host") or "").strip()
        origin_host = urlparse(origin).netloc
        if host and origin_host == host:
            return True
        self._send_json(403, {"error": "forbidden origin"})
        return False

    def _extract_token(self) -> str:
        auth = self.headers.get("Authorization", "")
        return auth[7:].strip() if auth.lower().startswith("bearer ") else ""

    def _make_provider(self, name: str, base_url: str, api_key: str = ""):
        return get_provider(name, base_url, api_key or self._extract_token())

    def do_GET(self):
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)

        if parsed.path == "/api/detect":
            results = {}
            api_key = self._extract_token()
            for name, url in DEFAULT_TARGETS.items():
                try:
                    models = get_provider(name, url, api_key).list_models(timeout=2)
                    results[name] = {"online": True, "url": url, "models": models, "error": None}
                except Exception as e:
                    results[name] = {"online": False, "url": url, "models": [], "error": str(e)}
            return self._send_json(200, {"providers": results})

        if parsed.path == "/api/models":
            provider_name = qs.get("provider", ["llama_cpp"])[0]
            default_url = DEFAULT_TARGETS.get(provider_name, DEFAULT_TARGETS["llama_cpp"])
            base_url = qs.get("base_url", [default_url])[0]
            try:
                provider = self._make_provider(provider_name, base_url)
                models = provider.list_models()
                return self._send_json(200, {"provider": provider_name, "models": models})
            except Exception as e:
                return self._send_json(502, {"error": str(e)})

        if parsed.path == "/api/config":
            providers_cfg = {}
            for name, url in DEFAULT_TARGETS.items():
                try:
                    provider = get_provider(name, url, self._extract_token())
                    providers_cfg[name] = {
                        "default_url": url,
                        **provider.capabilities(),
                    }
                except Exception as e:
                    providers_cfg[name] = {
                        "default_url": url,
                        "error": str(e),
                    }
            return self._send_json(200, {
                "limits": {
                    "max_top_n": MAX_TOP_N,
                    "max_max_tokens": MAX_MAX_TOKENS,
                    "max_concurrent_jobs": MAX_CONCURRENT_JOBS,
                    "max_stored_jobs": MAX_STORED_JOBS,
                    "job_ttl_seconds": JOB_TTL_SECONDS,
                },
                "providers": providers_cfg,
            })

        if parsed.path == "/api/status":
            job_id = qs.get("job_id", [""])[0]
            with JOBS_LOCK:
                _cleanup_jobs_locked()
                job = JOBS.get(job_id)
                view = _public_job_view(job) if job else None
            if not view:
                return self._send_json(404, {"error": "job not found"})
            return self._send_json(200, view)

        return super().do_GET()

    def do_POST(self):
        if not self._check_origin_or_403():
            return
        parsed = urlparse(self.path)

        if parsed.path == "/api/next_token":
            body = self._read_json_or_400()
            if body is None:
                return
            try:
                top_n = _clamp_int(body.get("top_n", 100), 100, 1, MAX_TOP_N)
                provider_name = body.get("provider", "llama_cpp")
                default_url = DEFAULT_TARGETS.get(provider_name, DEFAULT_TARGETS["llama_cpp"])
                provider = self._make_provider(
                    provider_name,
                    body.get("base_url", default_url),
                    body.get("api_key", ""),
                )
                tokens = provider.next_token_probs(
                    model=body.get("model", ""),
                    prompt=body.get("prompt", ""),
                    top_n=top_n,
                    system_prompt=body.get("system_prompt", ""),
                )
                return self._send_json(200, {"prompt": body.get("prompt", ""), "tokens": tokens})
            except Exception as e:
                return self._send_json(502, {"error": str(e)})

        if parsed.path == "/api/stop":
            body = self._read_json_or_400()
            if body is None:
                return
            job_id = body.get("job_id", "")
            with JOBS_LOCK:
                _cleanup_jobs_locked()
                job = JOBS.get(job_id)
                if not job:
                    return self._send_json(404, {"error": "job not found"})
                job["stop_event"].set()
                stop_handler = job.get("stop_handler")
                if stop_handler:
                    try:
                        stop_handler()
                    except Exception:
                        pass
                job["stop_requested"] = True
                job["updated_at"] = time.time()
            return self._send_json(200, {"job_id": job_id, "stopping": True})

        if parsed.path == "/api/generate":
            body = self._read_json_or_400()
            if body is None:
                return
            max_tokens = _clamp_int(body.get("max_tokens", 128), 128, 1, MAX_MAX_TOKENS)
            top_n = _clamp_int(body.get("top_n", 20), 20, 1, MAX_TOP_N)
            job_id = str(uuid.uuid4())
            stop_event = threading.Event()
            api_key = body.get("api_key") or self._extract_token()

            with JOBS_LOCK:
                _cleanup_jobs_locked()
                if _count_active_jobs_locked() >= MAX_CONCURRENT_JOBS:
                    return self._send_json(429, {"error": f"Too many active jobs (max {MAX_CONCURRENT_JOBS})"})
                JOBS[job_id] = {
                    "reasoning": "",
                    "content": "",
                    "history": [],
                    "done": False,
                    "error": None,
                    "stop_requested": False,
                    "stopped": False,
                    "stop_event": stop_event,
                    "stop_handler": None,
                    "updated_at": time.time(),
                }

            def register_cancel(cancel: Any) -> None:
                with JOBS_LOCK:
                    if job_id in JOBS:
                        JOBS[job_id]["stop_handler"] = cancel

            def on_update(delta: Dict[str, Any]) -> None:
                with JOBS_LOCK:
                    job = JOBS.get(job_id)
                    if not job:
                        return
                    job["content"] += delta.get("content", "")
                    job["reasoning"] += delta.get("reasoning", "")
                    if delta.get("content") or delta.get("alternatives"):
                        job["history"].append({
                            "token": delta.get("content", ""),
                            "alternatives": delta.get("alternatives", []),
                        })
                    job["updated_at"] = time.time()

            def worker() -> None:
                try:
                    provider_name = body.get("provider", "llama_cpp")
                    default_url = DEFAULT_TARGETS.get(provider_name, DEFAULT_TARGETS["llama_cpp"])
                    provider = get_provider(
                        provider_name,
                        body.get("base_url", default_url),
                        api_key,
                    )
                    provider.generate_stream(
                        model=body.get("model", ""),
                        prompt=body.get("prompt", ""),
                        max_tokens=max_tokens,
                        sampling=body.get("sampling", {}),
                        on_update=on_update,
                        top_n=top_n,
                        system_prompt=body.get("system_prompt", ""),
                        should_stop=stop_event.is_set,
                        register_cancel=register_cancel,
                    )
                except Exception as e:
                    if not stop_event.is_set():
                        with JOBS_LOCK:
                            job = JOBS.get(job_id)
                            if job:
                                job["error"] = str(e)
                                job["updated_at"] = time.time()
                finally:
                    with JOBS_LOCK:
                        job = JOBS.get(job_id)
                        if job:
                            job["done"] = True
                            job["stopped"] = stop_event.is_set()
                            job["stop_handler"] = None
                            job["updated_at"] = time.time()
                            _cleanup_jobs_locked()

            threading.Thread(target=worker, daemon=True).start()
            return self._send_json(200, {"job_id": job_id})

        return self._send_json(404, {"error": "endpoint not found"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8091"))
    server = ThreadingHTTPServer((HOST, port), AppHandler)
    print(f"MinP-Lab running at http://{HOST}:{port}")
    server.serve_forever()
