# LLMTop

Live terminal dashboard for local LLM inference engines. One btop-style screen
for prefill/decode throughput, TTFT and cache-miss plots, latency percentiles,
memory pools and health counters, whichever engine is serving the model.

LLMTop starts as a fork of [sgtop](https://github.com/mratsim/sgtop) and keeps
its no-daemon, no-storage, single-binary design. SGLang and Project Maya were
the first engines; vLLM, llama.cpp, TGI, TensorRT-LLM, LMDeploy and Strata are
supported through engine adapters.

## Supported engines

| Engine | Metrics source | Coverage |
|---|---|---|
| **SGLang** | Prometheus `/metrics` | Full: rates, TTFT/ITL/queue histograms, KV/mamba/SWA pools, cache tiers |
| **vLLM** | Prometheus `/metrics` | Full: rates, TTFT/ITL/queue histograms, KV pool, prefix cache, preemptions, spec decode |
| **llama.cpp** | `/metrics` with `--metrics` | Rates, running/queued, prompt-cache hit, spec decode. No latency histograms |
| **TGI** | Prometheus `/metrics` | Rates from request-histogram sums, E2E/ITL/queue, prompt sizes. No TTFT |
| **TensorRT-LLM** | `/prometheus/metrics` | Rates, TTFT/ITL/queue, KV use, cache hit (needs per-request metrics + iteration stats) |
| **LMDeploy** | Prometheus `/metrics` with `--enable-metrics` | Rates, TTFT/ITL/queue, KV use, prefix-cache hit |
| **Strata** | JSON `/metrics` | Rates, true TTFT from the request log, E2E/ITL, conversation cache, expert cache |
| **Project Maya** | JSON `/metrics` | Rates, TTFT/ITL/E2E from the request log, expert/engram tiers, loop guard |
| **Ollama** | none native | Community `ollama_*` exporters are read; stock Ollama exposes no request metrics |

The engine is auto-detected from the metric-family prefix. Pin it with
`--engine` when auto-detection is ambiguous or the endpoint is not the default.
The full metric inventory and per-engine mapping live in
[`docs/ENGINES.md`](docs/ENGINES.md).

## Build and run

```bash
cargo build --release        # target/release/llmtop
cargo install --path .       # installs `llmtop`
```

Auto-detect the engine on the server's default port (8000):

```bash
llmtop
llmtop --url http://localhost:30000           # SGLang
llmtop --url http://localhost:8080 --engine llamacpp
llmtop --url http://localhost:8000 --engine vllm --interval 1.0
llmtop --url http://localhost:8000 --engine trtllm
llmtop --url http://localhost:23333 --engine lmdeploy
llmtop --url http://localhost:18451 --engine strata
llmtop --maya --url http://127.0.0.1:8000    # legacy alias for --engine maya
llmtop --once                                # one text snapshot, for scripts/cron
```

Flags:

| Flag | Meaning |
|---|---|
| `--url` | Base URL of the inference server (default `http://localhost:8000`) |
| `--engine` | `auto` (default), `sglang`, `vllm`, `llamacpp`, `tgi`, `trtllm`, `lmdeploy`, `ollama`, `maya`, `strata` |
| `--metrics-path` | Override the endpoint path, e.g. `/prometheus/metrics` |
| `--model-label` | Display name when the engine does not label its metrics (llama.cpp) |
| `--api-key` | Bearer token for endpoints that require one |
| `--insecure` | Accept invalid/self-signed TLS certificates |
| `--interval` | Scrape interval in seconds (clamped 0.5–10; adjustable live with `+`/`-`) |
| `--theme` | `gruvbox`, `catppuccin`, `tokyonight` |
| `--compact` | Force the compact layout |
| `--once` | Print one text snapshot and exit |

Some engines need their metrics enabled server-side: llama.cpp `--metrics`,
LMDeploy `--enable-metrics`, TensorRT-LLM `--publish-per-request-metrics` plus
iteration stats for the running/queued/KV gauges, and maya's JSON `/metrics`.

## Features

- **Rate histograms.** Prefill and decode tok/s share the terminal width on a
  fixed 60s wall-clock axis, newest sample pinned to the right edge. Dashed
  gridlines at every 10/100/1k… multiple through the observed peak, anchored to
  the session peak (re-anchors on engine restart).
- **Stall detection.** Decode-rate collapse below 25% of the running median
  while prefill is active or requests are queued; red ticks mark the intervals
  on the decode and latency plots.
- **Memory pools.** KV/mamba/SWA/host tiers as absolute counts where the engine
  exposes them, colored by the worst non-host fullness. Engines without a
  fillable pool (maya, llama.cpp, TGI) say so instead of inventing one.
- **Latency plots and table.** TTFT p95 over the window next to computed prompt
  tokens/s, and TTFT / ITL / queue-time p50/p95/p99 from histogram bucket
  deltas. Missing engine metrics show `—`, never a guessed value.
- **Health counters.** Evictions/preemptions, retractions/aborts, 5xx/503,
  allocation failures and scheduler CPU, relabeled to what each engine's
  counters actually measure.
- **Engine-specific panels.** Maya shows expert VRAM residency, RAM/SSD
  fetches, the engram cache and loop guard. Strata shows its parked-conversation
  cache, churn and expert cache. vLLM relabels preemptions and aborts and shows
  KV-offload allocation failures.
- **Explain screen.** `e` opens a plain-language tour of every panel.

## How it works

Each scrape becomes one internal sample with a small canonical metric vocabulary
(the historical SGLang names). Per-engine adapters either parse native
Prometheus directly or translate the engine's families into that vocabulary:
vLLM's `prompt_tokens_by_source_total{source="local_compute"}` becomes prefill
compute and cache misses, llama.cpp's prompt/output counters become rates, TGI's
request-histogram sums become token counters, and maya's JSON is synthesized into
counters plus request histograms. The dashboard, history ring and rate windows
are engine-independent.

Engine auto-detection uses metric-family prefixes (`sglang:`, `vllm:`,
`llamacpp:`, `tgi_`, `trtllm_`, `lmdeploy:`, `ollama_`) and the JSON shape of
Maya's and Strata's `/metrics` (Strata publishes `conversation_cache`). TensorRT-LLM
is tried at `/prometheus/metrics` before its JSON `/metrics`.

## Keys

| Key | Action |
|---|---|
| `q` / `Esc` | quit |
| `space` | pause scraping |
| `c` | toggle compact / full layout |
| `g` | toggle graphs |
| `1` `2` `3` | focus the 5s / 15s / 60s window (graphs stay 60s) |
| `t` | cycle theme |
| `e` | explain screen |
| `?` | keymap |
| `+` / `-` | poll interval (clamped 0.5–10s) |
| `↑` / `↓` | scroll the explain screen |

Layout auto-fits: full at ≥26 rows × ≥90 cols, compact below.

## Roadmap

- Native adapters for more engines with exposed request metrics (TabbyAPI,
  ExLlamaV2, mistral.rs, MLX) as their APIs stabilize.
- Ollama request metrics through an exporter or proxy once a stable upstream
  surface exists.
- Richer per-engine panels for TensorRT-LLM and LMDeploy (KV offload, batch
  occupancy).
- Upstream contributions back to sgtop/vllm-top where the generalizable parts
  overlap.

## Credits

LLMTop is derived from [mratsim/sgtop](https://github.com/mratsim/sgtop); the
vLLM metric mapping follows [mratsim/vllm-top](https://github.com/mratsim/vllm-top).
Both are GPL-3.0. The same license applies here.
