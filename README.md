# MinP-Lab

A lightweight, **zero-dependency** local web UI to inspect LLM next-token probabilities and compare `min-p`, `temperature`, `top_k`, `top_p`, and `xtc` thresholds side by side.

> **Scope:** MinP-Lab is a single-user, **local-first**, proxy-friendly research tool. It is not designed to be exposed directly to the public Internet or used as a multi-tenant server.

## Features

- **Zero dependencies:** Python standard library backend (`app.py`) + vanilla HTML/CSS/JS frontend (`static/`). No build step required.
- **Multi-backend architecture:** Pluggable provider adapters under `providers/`:
  - **llama.cpp (`llama-server`):** Native `/completion` support with `samplers`, `repeat_penalty`, `xtc`, and full `top_n` probabilities.
  - **Ollama:** Native `/api/generate` support with `raw: true`, automatic `top_logprobs` clamp (`20`), and thinking/reasoning output.
  - **OpenAI-compat (Beta):** Adapter for OpenAI-compatible servers (`providers/openai_compat.py`), with `top_logprobs` capped at `20` and strict-API-safe parameter filtering.
- **Real-time A/B min-p comparison:** Fetches the token distribution once per step and recomputes sliders, **Entropy ($H$)**, and **Log Perplexity ($\ln 2^H$)** instantaneously in the browser.
- **Post-generation inspection & fork:** Multiple rollouts with per-token hover tooltips, interactive per-rollout **log-perplexity sparklines**, `cut by A` highlighting, `% cut by A`, `avg logp`, and click-to-fork.
- **Static Demo Mode:** Offline interactive mode (`static/demo.js` + `static/demo_data.json`) with curated presets, rollout step navigation, and pre-recorded branch trees—deployable directly on GitHub Pages.
- **Proxy-friendly by design:** Relative API paths (`api/...`) and JSON polling instead of SSE, so it works out of the box behind buffering reverse proxies (e.g. Jupyter / Google Cloud Workbench).
- **Cooperative stop & server limits:** Server-side stream cancellation (`/api/stop`), job TTL cleanup, concurrent job cap, and input clamping exposed via `GET /api/config`.

## Quick Start

Requires **Python 3.9+**.

```bash
python3 app.py
```

Open `http://127.0.0.1:8091` in your browser.

## Configuration (Environment Variables)

| Variable | Default | Description |
| --- | --- | --- |
| `HOST` | `127.0.0.1` | Bind address for the HTTP server |
| `PORT` | `8091` | Listening port |
| `LLAMA_CPP_URL` | `http://127.0.0.1:8089` | Default `llama-server` URL for auto-detection |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Default Ollama URL for auto-detection |
| `OPENAI_COMPAT_URL` | `http://127.0.0.1:8089/v1` | Default URL for the OpenAI-compatible provider (Beta) |
| `MAX_TOP_N` | `100` | Server-side clamp for `top_n` |
| `MAX_MAX_TOKENS` | `512` | Server-side clamp for `max_tokens` |
| `MAX_CONCURRENT_JOBS` | `2` | Maximum simultaneous active generation jobs |
| `MAX_STORED_JOBS` | `20` | Maximum completed jobs kept in memory |
| `JOB_TTL_SECONDS` | `1800` | Time-to-live for completed jobs |
| `CHECK_ORIGIN` | `0` | Set to `1` to enforce same-origin / allowlist checks on `POST` requests |
| `ALLOWED_ORIGINS` | `""` | Comma-separated list of allowed `Origin` URLs for `POST` requests |

## Project Structure

```text
.
├── app.py                              # Local HTTP server & job manager (stdlib only)
├── providers/
│   ├── __init__.py                     # Provider registry & factory
│   ├── base.py                         # Abstract BaseProvider & shared helpers
│   ├── llama_cpp.py                    # llama.cpp (llama-server) adapter
│   ├── ollama.py                       # Ollama adapter
│   └── openai_compat.py                # OpenAI-compatible adapter (Beta)
├── static/
│   ├── index.html                      # Single-page UI & glossary
│   ├── style.css                       # Styling
│   ├── app.js                          # Distribution math, A/B panels & polling
│   ├── demo.js                         # Static demo mode, presets & branch trees
│   └── demo_data.json                  # Sample distributions & rollouts for offline demo
├── tests/
│   ├── test_providers.py               # Python unit & smoke tests
│   └── test_evaluate_distribution.mjs  # JS tests for evaluateDistribution()
├── .github/workflows/
│   ├── ci.yml                          # CI (Python 3.11–3.13 & Node 22)
│   └── pages.yml                       # GitHub Pages static demo deployment
├── LICENSE
└── README.md
```

## Backend Notes

- **Prompt formatting:** `_format_prompt()` prepends `system_prompt` directly without injecting chat turn markers (`### System:` / `### Assistant:`), so raw completion/generate endpoints continue the prompt instead of treating it as a closed turn.
- **Sampler order (`llama_cpp.py`):** `generate_stream()` sends `samplers: ["penalties", "temperature", "top_k", "top_p", "min_p"]` (appending `"xtc"` when `xtc_probability > 0`), applying repetition penalties before truncation filters.
- **OpenAI-compat (Beta):** `providers/openai_compat.py` caps `top_logprobs` at `20` and omits unsupported parameters (`min_p`, `top_k`, `repeat_penalty`, `xtc`) to prevent HTTP 400 errors on strict APIs.
- **Capabilities:** `GET /api/config` exposes server limits and per-provider `capabilities()` so the UI adjusts hints and constraints dynamically.
- **Top-N logprobs & coverage limit (`cov`):** HTTP inference APIs only return the top `N` tokens rather than the full vocabulary (up to `MAX_TOP_N = 100` on `llama-server`, capped at `20` on Ollama and OpenAI-compat). Returned per-token probabilities are **real**, computed over the full vocabulary, but the missing tail (`1 - cov`) is unobserved and the frontend renormalizes the returned slice when applying temperature/filters:
  - **Entropy (`H`) and Log Perplexity (`log PPL`)** are **lower-bound estimates** and can noticeably underestimate uncertainty when `cov` is low (e.g. high temperature or flat/uncertain prompts).
  - **`top_p`** becomes slightly more aggressive on the renormalized slice; **`min-p`** relative cutoffs remain invariant to renormalization as long as surviving tokens fall within the returned top `N`.
  - Panels display **`cov`** (cumulative raw probability of the returned tokens before renormalization) so you can immediately tell how complete the slice is.

## Development & Tests

Run the Python test suite:

```bash
python3 -m unittest discover -s tests -v
```

Check syntax and run the JavaScript tests (Node 22+):

```bash
node --check static/demo.js
node --check static/app.js
node --test tests/test_evaluate_distribution.mjs
```

## Security Model

- Binds to `127.0.0.1` by default.
- The frontend avoids `innerHTML` and renders model output exclusively via `createElement` and `textContent`.
- Arbitrary `base_url` values are accepted by design so you can point MinP-Lab at local ports, SSH tunnels, or trusted relays. Avoid exposing this server directly to untrusted networks or setting `HOST=0.0.0.0` without a protective proxy/authentication layer.

## Inspiration & Acknowledgments

This project is inspired by **Salvatore Sanfilippo (`antirez`)** and his practical walkthrough on the `min-p` sampling dilemma and relative probability cutoffs (*Dwarf Star Predict*):

- **Video:** [Il dilemma di min-p nel sampling](https://www.youtube.com/watch?v=vWOQFvroB1I)
- **Min-p paper:** Nguyen et al., [*Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs*](https://arxiv.org/abs/2407.01082)
- **Nucleus Sampling (Top-p):** Holtzman et al., [*The Curious Case of Neural Text Degeneration*](https://arxiv.org/abs/1904.09751)
- **XTC (Exclude Top Choices):** Originally introduced by `p-e-w` in the local-LLM community (`text-generation-webui` / `llama.cpp`) to curb repetitive high-probability phrasing.

## License

MIT — see [LICENSE](LICENSE).
