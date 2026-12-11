# Engine support and metric sources

Research notes behind LLMTop's adapters, as of December 2026.

## The shortlist

The engines that matter for local/self-hosted serving, in rough order of
production share:

1. **vLLM** — the de facto general-purpose default. Broadest model coverage,
   active community, Prometheus metrics built into the OpenAI server.
2. **SGLang** — shared-prefix / agent / RAG workloads, RadixAttention prefix
   caching, structured output. LLMTop's native format.
3. **TensorRT-LLM** — NVIDIA-only peak throughput, compile-heavy. Prometheus
   request metrics plus JSON iteration stats.
4. **TGI (Text Generation Inference)** — Hugging Face's server; archived in
   March 2026, still common in existing deployments. Prometheus metrics remain
   useful, but new deployments should prefer vLLM/SGLang.
5. **LMDeploy** — strong Qwen/InternLM and Chinese-model support; Prometheus
   metrics with `--enable-metrics`.
6. **llama.cpp / Ollama** — CPU, Apple Silicon, edge. llama.cpp has a real
   Prometheus endpoint; Ollama is the friendly wrapper with no stable native
   request metrics.
7. **Project Maya / Strata** — the owner's custom DS4/GLM/EXL3 and Qwen4 GSQ
   engines. JSON `/metrics` with live state plus a finished-request history;
   Strata adds a conversation cache and expert-cache counters.

Other engines (TabbyAPI, ExLlamaV2, mistral.rs, MLX, MLC) are common in local
enthusiast setups but do not expose a stable, documented request-metrics API yet.
They are roadmap candidates, not first-class adapters.

## Endpoint and metric inventory

| Engine | Endpoint | Prefix / shape | Counters | Histograms | Gauges |
|---|---|---|---|---|---|
| SGLang | `/metrics` | `sglang:` Prometheus | realtime tokens, effective prefill, evictions, retractions, HTTP | TTFT, ITL, E2E, queue, prompt lengths | running, queue, pools, cache hit |
| vLLM | `/metrics` | `vllm:` Prometheus | generation/prompt tokens by source, preemptions, request success, KV offload | TTFT, ITL, E2E, queue, prompt/generation sizes | running, waiting, KV usage, prefix hits/queries |
| llama.cpp | `/metrics` (`--metrics`) | `llamacpp:` Prometheus | predicted/prompt/cached tokens, spec drafts | none | running/queued, last-request tok/s, `n_tokens_max` |
| TGI | `/metrics` | `tgi_` Prometheus | request count/success/failure, batch inference | request duration, queue duration, mean TPOT, input length, generated tokens | batch size, queue size |
| TensorRT-LLM | `/prometheus/metrics` | `trtllm_` Prometheus | generation/prompt tokens, request success | TTFT, TPOT, E2E, queue | running/waiting, KV utilization, cache hit |
| LMDeploy | `/metrics` (`--enable-metrics`) | `lmdeploy:` Prometheus | generation/prompt tokens, request success | TTFT, ITL, TPOT, E2E, queue | running/waiting, GPU cache usage, prefix hit rate |
| Maya | `/metrics` | JSON | totals, request log | synthesized TTFT/ITL/E2E from the request log | live state, expert tiers, engram, loop guard |
| Strata | `/metrics` | JSON | totals, request log | TTFT/ITL/E2E from the request log | live state, conversation cache, expert cache |
| Ollama | none native | community `ollama_*` exporters | exporter-dependent | exporter-dependent | loaded models |

## Mapping into LLMTop

All adapters feed one internal vocabulary so the dashboard does not multiply.
The canonical names are the historical SGLang families; they are an
implementation detail, not user-visible labels.

| Canonical need | vLLM | LMDeploy | TensorRT-LLM | llama.cpp | TGI |
|---|---|---|---|---|---|
| decode rate | `generation_tokens(_total)` | `generation_tokens_total` | `trtllm_generation_tokens` | `tokens_predicted_total` | sum of `tgi_request_generated_tokens` |
| prefill / cache-miss rate | `prompt_tokens_by_source{source=local_compute}` | `prompt_tokens_total` | `trtllm_prompt_tokens` | `prompt_tokens_total` | sum of `tgi_request_input_length` |
| cache-hit rate | `prefix_cache_hits / queries` | `prefix_cache_hit_rate` | `trtllm_kv_cache_hit_rate` | `cached / (cached + prompt)` | none |
| running / queued | `num_requests_running/waiting` | same names | `trtllm_num_requests_running/waiting` | `requests_processing/deferred` | `tgi_batch_current_size` / `tgi_queue_size` |
| TTFT | `time_to_first_token_seconds` | same | same | none | none |
| ITL | `inter_token_latency_seconds` | `iter_token_latency` | `time_per_output_token_seconds` | none | `tgi_request_mean_time_per_token_duration` |
| queue time | `request_queue_time_seconds` | same | same | none | `tgi_request_queue_duration` |
| KV pool | usage × `cache_config_info.kv_cache_size_tokens` | `gpu_cache_usage_perc` | `trtllm_kv_cache_utilization` | none | none |
| preemptions | `num_preemptions` | none | none | none | none |
| spec accept | `spec_decode_num_accepted/draft_tokens` | none | none | `spec_decode_num_accepted/draft_tokens` | none |

### Honest limitations

- **llama.cpp** has no latency histograms and no KV pool gauge. TTFT/ITL show
  `—`; rates, queue and prompt-cache hit are real.
- **TGI** has no first-token histogram. Its token rates are derived from the
  cumulative `_sum` of request histograms, so they update at request completion
  (bursty), not token by token.
- **TensorRT-LLM** exposes only a few request histograms unless
  `--publish-per-request-metrics` is on; the running/queued/KV gauges need the
  iteration-stats loop (v1.3.0rc12+). Its request-metrics endpoint is
  `/prometheus/metrics`, not `/metrics` (the latter is JSON iteration stats).
- **LMDeploy** does not expose absolute KV token counts, only usage percentages.
- **Maya** publishes prompt progress only at engine log intervals, so the first
  seconds of a long read can show 0 prefill even though the engine is reading.
- **Strata** has a true `first_engine_token_s` in its request history, so TTFT
  is real rather than a prompt-time estimate. Its JSON omits Maya's `tiers`
  block; LLMTop shows Strata's conversation cache (`parked/slots`, bytes/budget,
  evictions/parks/restores) and expert cache instead.
- **Ollama** has no stable native `/metrics`; only `ollama_*` exporter output is
  understood.

## References

- vLLM production metrics: <https://docs.vllm.ai/en/latest/usage/metrics/>
- vLLM metrics design: <https://docs.vllm.ai/en/latest/design/metrics/>
- SGLang metrics: sgtop's native parser and the SGLang repository
- llama.cpp server metrics: <https://github.com/ggml-org/llama.cpp>
  (server docs; `--metrics`; community field guide at base14)
- TGI metrics: <https://huggingface.co/docs/text-generation-inference/en/reference/metrics>
- TensorRT-LLM metrics: <https://nvidia.github.io/TensorRT-LLM/examples/prometheus_metrics.html>
  and the Dynamo TensorRT-LLM observability docs
- LMDeploy metrics: <https://github.com/InternLM/lmdeploy/blob/main/docs/en/advance/metrics.md>
- vllm-top metric mapping (source of the vLLM mapping):
  <https://github.com/mratsim/vllm-top/blob/master/sgtop_vllm-top.md>
- 2026 engine comparisons consulted:
  <https://www.premai.io/blog/10-best-vllm-alternatives-for-llm-inference-in-production-2026>,
  <https://blog.deptrip.com/2026/08/21/2026-llm-inference-engines-deep-comparison>
