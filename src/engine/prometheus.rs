use std::collections::BTreeMap;

use anyhow::Result;

use crate::engine::EngineKind;
use crate::metrics::{self, HistSeries, Sample, SeriesKey};

/// One Prometheus family renamed into llmtop's internal (sglang-compatible)
/// vocabulary. A filter selects a labelled subset; `labels` are added to the
/// target series unless it already carries them.
#[derive(Clone, Copy)]
pub struct Alias {
    source: &'static str,
    target: &'static str,
    filter: Option<(&'static str, &'static str)>,
    labels: &'static [(&'static str, &'static str)],
}

#[derive(Clone, Copy)]
pub struct HistAlias {
    source: &'static str,
    target: &'static str,
}

const fn a(source: &'static str, target: &'static str) -> Alias {
    Alias {
        source,
        target,
        filter: None,
        labels: &[],
    }
}

const fn af(
    source: &'static str,
    target: &'static str,
    filter: (&'static str, &'static str),
) -> Alias {
    Alias {
        source,
        target,
        filter: Some(filter),
        labels: &[],
    }
}

const fn al(
    source: &'static str,
    target: &'static str,
    labels: &'static [(&'static str, &'static str)],
) -> Alias {
    Alias {
        source,
        target,
        filter: None,
        labels,
    }
}

const fn afl(
    source: &'static str,
    target: &'static str,
    filter: (&'static str, &'static str),
    labels: &'static [(&'static str, &'static str)],
) -> Alias {
    Alias {
        source,
        target,
        filter: Some(filter),
        labels,
    }
}

const fn h(source: &'static str, target: &'static str) -> HistAlias {
    HistAlias { source, target }
}

const MODE_DECODE: &[(&str, &str)] = &[("mode", "decode")];
const MODE_PREFILL: &[(&str, &str)] = &[("mode", "prefill_compute")];
const MODE_INPUT: &[(&str, &str)] = &[("mode", "input")];
const MODE_DEVICE_HIT: &[(&str, &str)] = &[("mode", "device_hit")];
const STATUS_503: &[(&str, &str)] = &[("status_code", "503")];

const COMPUTE: (&str, &str) = ("source", "local_compute");

const VLLM_ALIASES: &[Alias] = &[
    a("vllm:num_requests_running", "sglang:num_running_reqs"),
    a("vllm:num_requests_waiting", "sglang:num_queue_reqs"),
    // vLLM renamed several families over its 0.x line: accept both spellings.
    al(
        "vllm:generation_tokens_total",
        "sglang:realtime_tokens_total",
        MODE_DECODE,
    ),
    al(
        "vllm:generation_tokens",
        "sglang:realtime_tokens_total",
        MODE_DECODE,
    ),
    afl(
        "vllm:prompt_tokens_by_source_total",
        "sglang:realtime_tokens_total",
        COMPUTE,
        MODE_PREFILL,
    ),
    afl(
        "vllm:prompt_tokens_by_source_total",
        "sglang:prefill_effective_tokens_total",
        COMPUTE,
        MODE_INPUT,
    ),
    afl(
        "vllm:prompt_tokens_by_source",
        "sglang:realtime_tokens_total",
        COMPUTE,
        MODE_PREFILL,
    ),
    afl(
        "vllm:prompt_tokens_by_source",
        "sglang:prefill_effective_tokens_total",
        COMPUTE,
        MODE_INPUT,
    ),
    afl(
        "vllm:prompt_tokens_by_source_total",
        "sglang:prefill_effective_tokens_total",
        ("source", "local_cache_hit"),
        MODE_DEVICE_HIT,
    ),
    afl(
        "vllm:prompt_tokens_by_source_total",
        "sglang:prefill_effective_tokens_total",
        ("source", "external_kv_transfer"),
        MODE_DEVICE_HIT,
    ),
    afl(
        "vllm:prompt_tokens_by_source",
        "sglang:prefill_effective_tokens_total",
        ("source", "local_cache_hit"),
        MODE_DEVICE_HIT,
    ),
    afl(
        "vllm:prompt_tokens_by_source",
        "sglang:prefill_effective_tokens_total",
        ("source", "external_kv_transfer"),
        MODE_DEVICE_HIT,
    ),
    a("vllm:num_preemptions_total", "sglang:evicted_tokens_total"),
    a("vllm:num_preemptions", "sglang:evicted_tokens_total"),
    af(
        "vllm:request_success_total",
        "sglang:num_retracted_reqs",
        ("finished_reason", "abort"),
    ),
    af(
        "vllm:request_success",
        "sglang:num_retracted_reqs",
        ("finished_reason", "abort"),
    ),
    afl(
        "http_requests_total",
        "sglang:http_responses_total",
        ("status", "5xx"),
        STATUS_503,
    ),
    a(
        "vllm:kv_offload_allocation_failure_total",
        "sglang:hicache_dropped_tokens_total",
    ),
    afl(
        "vllm:kv_offload_total_bytes_total",
        "sglang:hicache_backup_tokens_total",
        ("transfer_type", "GPU_to_CPU"),
        &[],
    ),
    afl(
        "vllm:kv_offload_total_bytes_total",
        "sglang:load_back_tokens_total",
        ("transfer_type", "CPU_to_GPU"),
        &[],
    ),
    a(
        "vllm:scheduler_compute_seconds_total",
        "sglang:scheduler_process_cpu_seconds_total",
    ),
];

const VLLM_HISTS: &[HistAlias] = &[
    h(
        "vllm:time_to_first_token_seconds",
        "sglang:time_to_first_token_seconds",
    ),
    h(
        "vllm:inter_token_latency_seconds",
        "sglang:inter_token_latency_seconds",
    ),
    h(
        "vllm:e2e_request_latency_seconds",
        "sglang:e2e_request_latency_seconds",
    ),
    h(
        "vllm:request_queue_time_seconds",
        "sglang:queue_time_seconds",
    ),
    h(
        "vllm:request_prompt_tokens",
        "sglang:prompt_tokens_histogram",
    ),
    h(
        "vllm:request_prefill_kv_computed_tokens",
        "sglang:uncached_prompt_tokens_histogram",
    ),
];

const LMDEPLOY_ALIASES: &[Alias] = &[
    a("lmdeploy:num_requests_running", "sglang:num_running_reqs"),
    a("lmdeploy:num_requests_waiting", "sglang:num_queue_reqs"),
    al(
        "lmdeploy:generation_tokens_total",
        "sglang:realtime_tokens_total",
        MODE_DECODE,
    ),
    al(
        "lmdeploy:prompt_tokens_total",
        "sglang:realtime_tokens_total",
        MODE_PREFILL,
    ),
    al(
        "lmdeploy:prompt_tokens_total",
        "sglang:prefill_effective_tokens_total",
        MODE_INPUT,
    ),
    a("lmdeploy:gpu_cache_usage_perc", "sglang:token_usage"),
    a("lmdeploy:request_success_total", "sglang:num_requests"),
];

const LMDEPLOY_HISTS: &[HistAlias] = &[
    h(
        "lmdeploy:time_to_first_token_seconds",
        "sglang:time_to_first_token_seconds",
    ),
    h(
        "lmdeploy:iter_token_latency",
        "sglang:inter_token_latency_seconds",
    ),
    h(
        "lmdeploy:time_per_output_token_seconds",
        "sglang:inter_token_latency_seconds",
    ),
    h(
        "lmdeploy:e2e_request_latency_seconds",
        "sglang:e2e_request_latency_seconds",
    ),
    h(
        "lmdeploy:request_queue_time_seconds",
        "sglang:queue_time_seconds",
    ),
];

const TRTLLM_ALIASES: &[Alias] = &[
    a("trtllm_num_requests_running", "sglang:num_running_reqs"),
    a("trtllm_num_requests_waiting", "sglang:num_queue_reqs"),
    al(
        "trtllm_generation_tokens",
        "sglang:realtime_tokens_total",
        MODE_DECODE,
    ),
    al(
        "trtllm_prompt_tokens",
        "sglang:realtime_tokens_total",
        MODE_PREFILL,
    ),
    al(
        "trtllm_prompt_tokens",
        "sglang:prefill_effective_tokens_total",
        MODE_INPUT,
    ),
    a("trtllm_kv_cache_utilization", "sglang:token_usage"),
    a("trtllm_kv_cache_hit_rate", "sglang:cache_hit_rate"),
    a("trtllm_request_success_total", "sglang:num_requests"),
];

const TRTLLM_HISTS: &[HistAlias] = &[
    h(
        "trtllm_time_to_first_token_seconds",
        "sglang:time_to_first_token_seconds",
    ),
    h(
        "trtllm_time_per_output_token_seconds",
        "sglang:inter_token_latency_seconds",
    ),
    h(
        "trtllm_e2e_request_latency_seconds",
        "sglang:e2e_request_latency_seconds",
    ),
    h(
        "trtllm_request_queue_time_seconds",
        "sglang:queue_time_seconds",
    ),
];

const LLAMACPP_ALIASES: &[Alias] = &[
    a("llamacpp:requests_processing", "sglang:num_running_reqs"),
    a("llamacpp:requests_deferred", "sglang:num_queue_reqs"),
    al(
        "llamacpp:tokens_predicted_total",
        "sglang:realtime_tokens_total",
        MODE_DECODE,
    ),
    al(
        "llamacpp:prompt_tokens_total",
        "sglang:realtime_tokens_total",
        MODE_PREFILL,
    ),
    al(
        "llamacpp:prompt_tokens_total",
        "sglang:prefill_effective_tokens_total",
        MODE_INPUT,
    ),
    al(
        "llamacpp:prompt_tokens_cached_total",
        "sglang:prefill_effective_tokens_total",
        MODE_DEVICE_HIT,
    ),
];

const LLAMACPP_HISTS: &[HistAlias] = &[];

const TGI_ALIASES: &[Alias] = &[
    a("tgi_batch_current_size", "sglang:num_running_reqs"),
    a("tgi_queue_size", "sglang:num_queue_reqs"),
];

const TGI_HISTS: &[HistAlias] = &[
    h("tgi_request_duration", "sglang:e2e_request_latency_seconds"),
    h(
        "tgi_request_mean_time_per_token_duration",
        "sglang:inter_token_latency_seconds",
    ),
    h("tgi_request_queue_duration", "sglang:queue_time_seconds"),
    h("tgi_request_input_length", "sglang:prompt_tokens_histogram"),
];

/// Ollama has no stable native request metrics; this covers the community
/// `ollama_*` exporters that expose token counters and request latency.
const OLLAMA_ALIASES: &[Alias] = &[
    al(
        "ollama_generated_tokens_total",
        "sglang:realtime_tokens_total",
        MODE_DECODE,
    ),
    af(
        "ollama_prompt_tokens_total",
        "sglang:realtime_tokens_total",
        COMPUTE,
    ),
    af(
        "ollama_prompt_tokens_total",
        "sglang:prefill_effective_tokens_total",
        COMPUTE,
    ),
];

const OLLAMA_HISTS: &[HistAlias] = &[h(
    "ollama_request_duration_seconds",
    "sglang:e2e_request_latency_seconds",
)];

fn aliases(kind: EngineKind) -> &'static [Alias] {
    match kind {
        EngineKind::Vllm => VLLM_ALIASES,
        EngineKind::Lmdeploy => LMDEPLOY_ALIASES,
        EngineKind::Trtllm => TRTLLM_ALIASES,
        EngineKind::Llamacpp => LLAMACPP_ALIASES,
        EngineKind::Tgi => TGI_ALIASES,
        EngineKind::Ollama => OLLAMA_ALIASES,
        _ => &[],
    }
}

fn hist_aliases(kind: EngineKind) -> &'static [HistAlias] {
    match kind {
        EngineKind::Vllm => VLLM_HISTS,
        EngineKind::Lmdeploy => LMDEPLOY_HISTS,
        EngineKind::Trtllm => TRTLLM_HISTS,
        EngineKind::Llamacpp => LLAMACPP_HISTS,
        EngineKind::Tgi => TGI_HISTS,
        EngineKind::Ollama => OLLAMA_HISTS,
        _ => &[],
    }
}

fn filter_matches(key: &SeriesKey, filter: Option<(&str, &str)>) -> bool {
    match filter {
        None => true,
        Some((k, v)) => key.has_label(k, v),
    }
}

fn labelled(
    mut labels: Vec<(String, String)>,
    extra: &'static [(&'static str, &'static str)],
    engine: &str,
    model: Option<&str>,
) -> Vec<(String, String)> {
    for (k, v) in extra {
        if !labels.iter().any(|(lk, _)| lk == k) {
            labels.push((k.to_string(), v.to_string()));
        }
    }
    if !labels.iter().any(|(lk, _)| lk == "engine_type") {
        labels.push(("engine_type".to_string(), engine.to_string()));
    }
    if let Some(model) = model {
        if !labels.iter().any(|(lk, _)| lk == "model_name") {
            labels.push(("model_name".to_string(), model.to_string()));
        }
    }
    labels.sort();
    labels
}

fn first_label(sample: &Sample, label: &str) -> Option<String> {
    for key in sample.simple.keys() {
        if let Some((_, v)) = key.labels.iter().find(|(k, _)| k == label) {
            return Some(v.clone());
        }
    }
    None
}

fn first_value(sample: &Sample, name: &str) -> Option<f64> {
    sample
        .simple
        .iter()
        .find(|(k, _)| k.name == name)
        .map(|(_, v)| *v)
}

fn any_value(sample: &Sample, names: &[&str]) -> Option<f64> {
    names.iter().find_map(|name| first_value(sample, name))
}

fn sum_value(sample: &Sample, name: &str) -> Option<f64> {
    let mut total = 0.0;
    let mut any = false;
    for (k, v) in &sample.simple {
        if k.name == name && v.is_finite() {
            total += *v;
            any = true;
        }
    }
    any.then_some(total)
}

fn hist_total_sum(sample: &Sample, name: &str) -> Option<f64> {
    let mut total = 0.0;
    let mut any = false;
    for (k, h) in &sample.hist {
        if k.name == name && h.sum.is_finite() {
            total += h.sum;
            any = true;
        }
    }
    any.then_some(total)
}

fn put(simple: &mut BTreeMap<SeriesKey, f64>, name: &str, value: f64) {
    simple.insert(
        SeriesKey {
            name: name.to_string(),
            labels: vec![],
        },
        value,
    );
}

fn gauge_label(sample: &Sample, name: &str, label: &str) -> Option<f64> {
    sample
        .simple
        .iter()
        .find(|(k, _)| k.name == name)
        .and_then(|(k, _)| k.labels.iter().find(|(lk, _)| lk == label))
        .and_then(|(_, v)| v.parse::<f64>().ok())
}

/// Parse a native Prometheus endpoint and translate it into the internal
/// metric vocabulary, adding the engine and model labels the header reads.
pub struct PromAdapter {
    kind: EngineKind,
    model_override: Option<String>,
}

impl PromAdapter {
    pub fn new(kind: EngineKind) -> Self {
        Self {
            kind,
            model_override: None,
        }
    }

    pub fn with_model_label(mut self, model: Option<String>) -> Self {
        self.model_override = model;
        self
    }

    pub fn parse(&self, body: &str) -> Result<Sample> {
        let raw = metrics::parse(body)?;
        Ok(self.translate(&raw))
    }

    fn translate(&self, raw: &Sample) -> Sample {
        let engine = self.kind.display();
        let model = self
            .model_override
            .clone()
            .or_else(|| first_label(raw, "model_name"))
            .or_else(|| first_label(raw, "model"));

        let mut out = Sample {
            engine: Some(self.kind),
            ..Sample::default()
        };

        for (key, value) in &raw.simple {
            for alias in aliases(self.kind) {
                if alias.source != key.name || !filter_matches(key, alias.filter) {
                    continue;
                }
                let target = SeriesKey {
                    name: alias.target.to_string(),
                    labels: labelled(key.labels.clone(), alias.labels, engine, model.as_deref()),
                };
                *out.simple.entry(target).or_insert(0.0) += *value;
            }
        }

        for (key, hist) in &raw.hist {
            for alias in hist_aliases(self.kind) {
                if alias.source != key.name {
                    continue;
                }
                let target = SeriesKey {
                    name: alias.target.to_string(),
                    labels: labelled(key.labels.clone(), &[], engine, model.as_deref()),
                };
                let copy: HistSeries = hist.clone();
                out.hist.insert(target, copy);
            }
        }

        self.add_derived(raw, &mut out, model.as_deref());
        out
    }

    /// Derived gauges that Prometheus exposes only as ratios or counters:
    /// cache hit, speculative acceptance, and the KV pool's absolute counts.
    fn add_derived(&self, raw: &Sample, out: &mut Sample, model: Option<&str>) {
        let hit_ratio = match self.kind {
            EngineKind::Vllm => {
                let hits = any_value(
                    raw,
                    &["vllm:prefix_cache_hits", "vllm:prefix_cache_hits_total"],
                );
                let queries = any_value(
                    raw,
                    &[
                        "vllm:prefix_cache_queries",
                        "vllm:prefix_cache_queries_total",
                    ],
                );
                hits.zip(queries)
                    .filter(|(_, q)| *q > 0.0)
                    .map(|(h, q)| (h / q).clamp(0.0, 1.0))
            }
            EngineKind::Llamacpp => {
                let cached = sum_value(raw, "llamacpp:prompt_tokens_cached_total");
                let prompt = sum_value(raw, "llamacpp:prompt_tokens_total");
                cached.zip(prompt).map(|(c, p)| {
                    let total = c + p;
                    if total > 0.0 {
                        (c / total).clamp(0.0, 1.0)
                    } else {
                        0.0
                    }
                })
            }
            EngineKind::Lmdeploy => {
                first_value(raw, "lmdeploy:prefix_cache_hit_rate").map(|v| v.clamp(0.0, 1.0))
            }
            EngineKind::Trtllm => {
                first_value(raw, "trtllm_kv_cache_hit_rate").map(|v| v.clamp(0.0, 1.0))
            }
            _ => None,
        };
        if let Some(hit) = hit_ratio {
            put(&mut out.simple, "sglang:cache_hit_rate", hit);
        }

        let (accepted, draft_tokens, drafts) = match self.kind {
            EngineKind::Vllm => (
                any_value(raw, &["vllm:spec_decode_num_accepted_tokens_total"]),
                any_value(raw, &["vllm:spec_decode_num_draft_tokens_total"]),
                any_value(raw, &["vllm:spec_decode_num_drafts_total"]),
            ),
            EngineKind::Llamacpp => (
                first_value(raw, "llamacpp:spec_decode_num_accepted_tokens_total"),
                first_value(raw, "llamacpp:spec_decode_num_draft_tokens_total"),
                first_value(raw, "llamacpp:spec_decode_num_drafts_total"),
            ),
            _ => (None, None, None),
        };
        if let (Some(accepted), Some(draft_tokens)) = (accepted, draft_tokens) {
            if draft_tokens > 0.0 {
                put(
                    &mut out.simple,
                    "sglang:spec_accept_rate",
                    (accepted / draft_tokens).clamp(0.0, 1.0),
                );
            }
        }
        if let (Some(accepted), Some(drafts)) = (accepted, drafts) {
            if drafts > 0.0 {
                put(
                    &mut out.simple,
                    "sglang:spec_accept_length",
                    accepted / drafts,
                );
            }
        }

        // KV pool: most engines report a usage ratio; vLLM additionally
        // publishes the absolute capacity as a label on cache_config_info.
        let usage = match self.kind {
            EngineKind::Vllm => any_value(
                raw,
                &["vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"],
            ),
            EngineKind::Lmdeploy => first_value(raw, "lmdeploy:gpu_cache_usage_perc"),
            EngineKind::Trtllm => first_value(raw, "trtllm_kv_cache_utilization"),
            _ => None,
        };
        if let Some(usage) = usage {
            let usage = usage.clamp(0.0, 1.0);
            put(&mut out.simple, "sglang:token_usage", usage);
            if self.kind == EngineKind::Vllm {
                if let Some(total) =
                    gauge_label(raw, "vllm:cache_config_info", "kv_cache_size_tokens")
                {
                    put(&mut out.simple, "sglang:kv_used_tokens", usage * total);
                    put(&mut out.simple, "sglang:max_total_num_tokens", total);
                }
            }
        }

        // TGI reports tokens through request histograms, not counters: the
        // cumulative histogram sum is the counter, and the history ring does
        // the delta arithmetic like any other cumulative series.
        if self.kind == EngineKind::Tgi {
            if let Some(tokens) = hist_total_sum(raw, "tgi_request_generated_tokens") {
                let labels = labelled(vec![], MODE_DECODE, self.kind.display(), model);
                out.simple.insert(
                    SeriesKey {
                        name: "sglang:realtime_tokens_total".to_string(),
                        labels,
                    },
                    tokens,
                );
            }
            if let Some(tokens) = hist_total_sum(raw, "tgi_request_input_length") {
                for labels in [MODE_PREFILL, MODE_INPUT] {
                    let key = SeriesKey {
                        name: if labels == MODE_INPUT {
                            "sglang:prefill_effective_tokens_total".to_string()
                        } else {
                            "sglang:realtime_tokens_total".to_string()
                        },
                        labels: labelled(vec![], labels, self.kind.display(), model),
                    };
                    out.simple.insert(key, tokens);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vllm_counters_and_histograms_are_renamed() {
        let body = r#"
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{model_name="llama-3"} 3
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{model_name="llama-3"} 2
# TYPE vllm:generation_tokens_total counter
vllm:generation_tokens_total{model_name="llama-3"} 1000
# TYPE vllm:prompt_tokens_by_source_total counter
vllm:prompt_tokens_by_source_total{model_name="llama-3",source="local_compute"} 400
vllm:prompt_tokens_by_source_total{model_name="llama-3",source="local_cache_hit"} 600
# TYPE vllm:time_to_first_token_seconds histogram
vllm:time_to_first_token_seconds_bucket{le="0.1",model_name="llama-3"} 1
vllm:time_to_first_token_seconds_bucket{le="+Inf",model_name="llama-3"} 2
vllm:time_to_first_token_seconds_count{model_name="llama-3"} 2
vllm:time_to_first_token_seconds_sum{model_name="llama-3"} 0.3
"#;
        let sample = PromAdapter::new(EngineKind::Vllm).parse(body).unwrap();
        assert_eq!(first_value(&sample, "sglang:num_running_reqs"), Some(3.0));
        assert_eq!(first_value(&sample, "sglang:num_queue_reqs"), Some(2.0));
        assert!(sample.simple.iter().any(|(k, v)| {
            k.name == "sglang:realtime_tokens_total"
                && k.has_label("mode", "decode")
                && *v == 1000.0
        }));
        assert!(sample.simple.iter().any(|(k, v)| {
            k.name == "sglang:realtime_tokens_total"
                && k.has_label("mode", "prefill_compute")
                && *v == 400.0
        }));
        let ttft = sample
            .hist
            .iter()
            .find(|(k, _)| k.name == "sglang:time_to_first_token_seconds")
            .map(|(_, h)| h)
            .unwrap();
        assert_eq!(ttft.count, 2);
        assert_eq!(ttft.sum, 0.3);
        assert_eq!(sample.engine, Some(EngineKind::Vllm));
    }

    #[test]
    fn vllm_pool_is_reconstructed_from_the_config_label() {
        let body = r#"
vllm:kv_cache_usage_perc{model_name="m"} 0.25
vllm:cache_config_info{model_name="m",kv_cache_size_tokens="1000",block_size="16"} 1
"#;
        let sample = PromAdapter::new(EngineKind::Vllm).parse(body).unwrap();
        assert_eq!(first_value(&sample, "sglang:token_usage"), Some(0.25));
        assert_eq!(first_value(&sample, "sglang:kv_used_tokens"), Some(250.0));
        assert_eq!(
            first_value(&sample, "sglang:max_total_num_tokens"),
            Some(1000.0)
        );
    }

    #[test]
    fn llamacpp_maps_counters_and_computes_cache_hit() {
        let body = r#"
llamacpp:requests_processing 2
llamacpp:requests_deferred 1
llamacpp:tokens_predicted_total 500
llamacpp:prompt_tokens_total 1000
llamacpp:prompt_tokens_cached_total 3000
"#;
        let sample = PromAdapter::new(EngineKind::Llamacpp).parse(body).unwrap();
        assert_eq!(first_value(&sample, "sglang:num_running_reqs"), Some(2.0));
        assert_eq!(first_value(&sample, "sglang:cache_hit_rate"), Some(0.75));
    }

    #[test]
    fn tgi_token_histogram_sums_become_counters() {
        let body = r#"
# TYPE tgi_request_generated_tokens histogram
tgi_request_generated_tokens_bucket{le="+Inf"} 2
tgi_request_generated_tokens_count 2
tgi_request_generated_tokens_sum 90
tgi_batch_current_size 4
"#;
        let sample = PromAdapter::new(EngineKind::Tgi).parse(body).unwrap();
        assert_eq!(first_value(&sample, "sglang:num_running_reqs"), Some(4.0));
        assert!(sample.simple.iter().any(|(k, v)| {
            k.name == "sglang:realtime_tokens_total" && k.has_label("mode", "decode") && *v == 90.0
        }));
    }
}
