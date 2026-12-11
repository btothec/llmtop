use std::collections::{BTreeMap, HashSet};
use std::time::Instant;

use anyhow::Context;
use serde_json::Value;

use crate::metrics::{HistSeries, Sample, SeriesKey};

const LAT_BOUNDS: &[f64] = &[
    0.005,
    0.01,
    0.02,
    0.05,
    0.1,
    0.2,
    0.5,
    1.0,
    2.0,
    5.0,
    10.0,
    30.0,
    60.0,
    f64::INFINITY,
];
const ITL_BOUNDS: &[f64] = &[
    0.001,
    0.002,
    0.005,
    0.01,
    0.02,
    0.05,
    0.1,
    0.2,
    0.5,
    1.0,
    2.0,
    f64::INFINITY,
];
const TOK_BOUNDS: &[f64] = &[
    128.0,
    256.0,
    512.0,
    1024.0,
    2048.0,
    4096.0,
    8192.0,
    16384.0,
    32768.0,
    65536.0,
    131072.0,
    262144.0,
    524288.0,
    1048576.0,
    f64::INFINITY,
];

#[derive(Default)]
struct Monotone {
    last: Option<f64>,
    cum: f64,
}

impl Monotone {
    fn add(&mut self, cur: Option<f64>) -> f64 {
        if let Some(cur) = cur.filter(|v| v.is_finite()) {
            let cur = cur.max(0.0);
            let delta = match self.last {
                Some(prev) if cur >= prev => cur - prev,
                Some(_) => cur,
                None => cur,
            };
            self.cum += delta;
            self.last = Some(cur);
        }
        self.cum
    }
}

#[derive(Default)]
struct RateCounter {
    last_t: Option<Instant>,
    cum: f64,
}

impl RateCounter {
    fn add(&mut self, rate: Option<f64>, now: Instant) -> f64 {
        if let Some(t0) = self.last_t {
            if let Some(rate) = rate.filter(|v| v.is_finite() && *v >= 0.0) {
                self.cum += rate * (now - t0).as_secs_f64();
            }
        }
        self.last_t = Some(now);
        self.cum
    }
}

#[derive(Clone)]
struct Hist {
    bounds: &'static [f64],
    counts: Vec<f64>,
    n: u64,
}

impl Hist {
    fn new(bounds: &'static [f64]) -> Self {
        Self {
            bounds,
            counts: vec![0.0; bounds.len()],
            n: 0,
        }
    }

    fn observe(&mut self, value: f64) {
        if !value.is_finite() {
            return;
        }
        let value = value.max(0.0);
        for (i, bound) in self.bounds.iter().enumerate() {
            if value <= *bound {
                self.counts[i] += 1.0;
            }
        }
        self.n += 1;
    }

    fn series(&self) -> HistSeries {
        HistSeries {
            le: self.bounds.to_vec(),
            counts: self.counts.clone(),
            count: self.n,
            sum: 0.0,
        }
    }
}

/// Stateful Strata `/metrics` adapter. Strata's JSON is close to Maya's but
/// publishes a conversation cache, slot view and a true first-engine-token
/// timestamp in its finished-request history; those feed the shared dashboard
/// while the missing expert-tier block is replaced by Strata's own counters.
pub struct Adapter {
    computed: Monotone,
    cached: Monotone,
    decode: RateCounter,
    seen_requests: HashSet<String>,
    ttft: Hist,
    itl: Hist,
    e2e: Hist,
    prompt: Hist,
    uncached: Hist,
}

impl Default for Adapter {
    fn default() -> Self {
        Self {
            computed: Monotone::default(),
            cached: Monotone::default(),
            decode: RateCounter::default(),
            seen_requests: HashSet::new(),
            ttft: Hist::new(LAT_BOUNDS),
            itl: Hist::new(ITL_BOUNDS),
            e2e: Hist::new(LAT_BOUNDS),
            prompt: Hist::new(TOK_BOUNDS),
            uncached: Hist::new(TOK_BOUNDS),
        }
    }
}

fn at<'a>(v: &'a Value, path: &[&str]) -> Option<&'a Value> {
    let mut cur = v;
    for key in path {
        cur = cur.get(*key)?;
    }
    Some(cur)
}

fn number(v: &Value, path: &[&str]) -> Option<f64> {
    at(v, path)
        .and_then(Value::as_f64)
        .filter(|x| x.is_finite())
}

fn text<'a>(v: &'a Value, path: &[&str]) -> Option<&'a str> {
    at(v, path).and_then(Value::as_str)
}

fn put(
    simple: &mut BTreeMap<SeriesKey, f64>,
    name: &str,
    labels: Vec<(String, String)>,
    value: f64,
) {
    simple.insert(
        SeriesKey {
            name: name.to_string(),
            labels,
        },
        value,
    );
}

fn label(key: &str, value: &str) -> (String, String) {
    (key.to_string(), value.to_string())
}

impl Adapter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn convert(&mut self, body: &str, now: Instant) -> anyhow::Result<Sample> {
        let root: Value = serde_json::from_str(body).context("strata /metrics is not JSON")?;
        if !root.is_object() {
            anyhow::bail!("strata /metrics: expected a JSON object");
        }

        if let Some(requests) = root.get("requests").and_then(Value::as_array) {
            for request in requests {
                self.observe_request(request);
            }
        }

        let decode_cum = self.decode.add(number(&root, &["live", "tok_s"]), now);
        let reused = number(&root, &["live", "reused"]);
        let read = number(&root, &["live", "prompt_read"]);
        let computed_now = read.map(|r| (r - reused.unwrap_or(0.0)).max(0.0));
        let computed_cum = self.computed.add(computed_now);
        let cached_cum = self.cached.add(reused);

        let model = text(&root, &["engine", "model"]).unwrap_or("strata");
        let version = text(&root, &["engine", "version"]).unwrap_or("");
        let engine = if version.is_empty() {
            "Strata".to_string()
        } else {
            format!("Strata {version}")
        };

        let running = number(&root, &["live", "running"])
            .or_else(|| number(&root, &["live", "active"]))
            .unwrap_or(0.0);
        let queued = number(&root, &["live", "waiting"])
            .or_else(|| number(&root, &["live", "queued"]))
            .unwrap_or(0.0);

        let mut sample = Sample {
            engine: Some(crate::engine::EngineKind::Strata),
            ..Sample::default()
        };
        put(&mut sample.simple, "strata:adapter", vec![], 1.0);
        put(
            &mut sample.simple,
            "sglang:num_running_reqs",
            vec![label("model_name", model), label("engine_type", &engine)],
            running,
        );
        put(&mut sample.simple, "sglang:num_queue_reqs", vec![], queued);
        put(
            &mut sample.simple,
            "sglang:decode_sum_seq_lens",
            vec![],
            number(&root, &["live", "generated"]).unwrap_or(0.0),
        );
        put(
            &mut sample.simple,
            "sglang:realtime_tokens_total",
            vec![label("mode", "decode")],
            decode_cum,
        );
        put(
            &mut sample.simple,
            "sglang:realtime_tokens_total",
            vec![label("mode", "prefill_compute")],
            computed_cum,
        );
        put(
            &mut sample.simple,
            "sglang:prefill_effective_tokens_total",
            vec![label("mode", "input")],
            computed_cum,
        );
        put(
            &mut sample.simple,
            "sglang:prefill_effective_tokens_total",
            vec![label("mode", "device_hit")],
            cached_cum,
        );

        if text(&root, &["live", "state"]) == Some("reading") {
            if let Some(rate) = number(&root, &["live", "prefill_tok_s_mean"]).filter(|v| *v > 0.0)
            {
                put(&mut sample.simple, "strata:prefill_tok_s", vec![], rate);
            }
        }

        let prompt_tokens = number(&root, &["totals", "prompt_tokens"]);
        let reused_tokens = number(&root, &["totals", "reused"]);
        if let (Some(prompt), Some(reused)) = (prompt_tokens, reused_tokens) {
            if prompt > 0.0 {
                put(
                    &mut sample.simple,
                    "sglang:cache_hit_rate",
                    vec![],
                    (reused / prompt).clamp(0.0, 1.0),
                );
            }
        }
        let accepted = number(&root, &["totals", "drafts_accepted"]);
        let offered = number(&root, &["totals", "drafts_offered"]);
        if let (Some(accepted), Some(offered)) = (accepted, offered) {
            if offered > 0.0 {
                put(
                    &mut sample.simple,
                    "sglang:spec_accept_rate",
                    vec![],
                    (accepted / offered).clamp(0.0, 1.0),
                );
            }
        }

        let extras: [(&str, &[&str]); 10] = [
            ("strata:conv_parked", &["conversation_cache", "parked"]),
            ("strata:conv_slots", &["conversation_cache", "slots"]),
            ("strata:conv_bytes", &["conversation_cache", "bytes"]),
            (
                "strata:conv_budget_mib",
                &["conversation_cache", "budget_mib"],
            ),
            (
                "strata:conv_evictions",
                &["conversation_cache", "evictions"],
            ),
            ("strata:conv_parks", &["conversation_cache", "parks"]),
            ("strata:conv_restores", &["conversation_cache", "restores"]),
            ("strata:expert_slots", &["engine", "expert_slots"]),
            ("strata:experts", &["engine", "experts"]),
            ("strata:expert_cache_mib", &["engine", "expert_cache_mib"]),
        ];
        for (name, path) in extras {
            if let Some(value) = number(&root, path) {
                put(&mut sample.simple, name, vec![], value);
            }
        }
        if let Some(free) = number(&root, &["engine", "vram_free_mib"]) {
            put(&mut sample.simple, "strata:vram_free_mib", vec![], free);
        }

        if self.ttft.n > 0 {
            sample.hist.insert(
                SeriesKey {
                    name: "sglang:time_to_first_token_seconds".to_string(),
                    labels: vec![],
                },
                self.ttft.series(),
            );
        }
        if self.itl.n > 0 {
            sample.hist.insert(
                SeriesKey {
                    name: "sglang:inter_token_latency_seconds".to_string(),
                    labels: vec![],
                },
                self.itl.series(),
            );
        }
        if self.e2e.n > 0 {
            sample.hist.insert(
                SeriesKey {
                    name: "sglang:e2e_request_latency_seconds".to_string(),
                    labels: vec![],
                },
                self.e2e.series(),
            );
        }
        if self.prompt.n > 0 {
            sample.hist.insert(
                SeriesKey {
                    name: "sglang:prompt_tokens_histogram".to_string(),
                    labels: vec![],
                },
                self.prompt.series(),
            );
        }
        if self.uncached.n > 0 {
            sample.hist.insert(
                SeriesKey {
                    name: "sglang:uncached_prompt_tokens_histogram".to_string(),
                    labels: vec![],
                },
                self.uncached.series(),
            );
        }

        Ok(sample)
    }

    fn observe_request(&mut self, request: &Value) {
        let id = request
            .get("id")
            .and_then(Value::as_str)
            .map(String::from)
            .or_else(|| {
                request
                    .get("time")
                    .and_then(Value::as_f64)
                    .map(|t| format!("{t:.6}"))
            });
        let Some(id) = id else { return };
        if !self.seen_requests.insert(id) {
            return;
        }

        let prompt_tokens = request.get("prompt_tokens").and_then(Value::as_f64);
        let reused = request.get("reused").and_then(Value::as_f64).unwrap_or(0.0);
        // The engine reports the true first-token wait (queue + prefill);
        // fall back to prompt processing time on older request records.
        let ttft = request
            .get("first_engine_token_s")
            .and_then(Value::as_f64)
            .or_else(|| {
                request
                    .get("prompt_ms")
                    .and_then(Value::as_f64)
                    .map(|ms| ms / 1000.0)
            });
        if let Some(seconds) = ttft {
            self.ttft.observe(seconds);
        }
        let output_tokens = request.get("output_tokens").and_then(Value::as_f64);
        if let Some(decode_ms) = request.get("decode_ms").and_then(Value::as_f64) {
            if let Some(output) = output_tokens.filter(|n| *n > 0.0) {
                self.itl.observe(decode_ms / 1000.0 / output);
            }
        }
        if let Some(duration) = request.get("duration_s").and_then(Value::as_f64) {
            self.e2e.observe(duration);
        }
        if let Some(prompt) = prompt_tokens.filter(|t| *t >= 0.0) {
            self.prompt.observe(prompt);
            self.uncached.observe((prompt - reused).max(0.0));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn body(first_token: f64, request_id: &str) -> String {
        format!(
            r#"{{
                "engine": {{"model": "qwen4-35b-a3b", "version": "0.1.75.2", "expert_slots": 7104,
                            "experts": 10240, "expert_cache_mib": 7733, "vram_free_mib": 694}},
                "live": {{"state": "generating", "running": 1, "waiting": 2, "queued": 0,
                          "tok_s": 80.0, "generated": 500, "reused": 1000, "prompt_read": 4000}},
                "requests": [{{
                    "id": "{request_id}", "duration_s": 9.0, "prompt_ms": 2000.0,
                    "first_engine_token_s": {first_token}, "decode_ms": 6000.0,
                    "output_tokens": 500, "prompt_tokens": 4000, "reused": 1000
                }}],
                "requests_kept": 1,
                "conversation_cache": {{"slots": 4, "parked": 2, "bytes": 1048576,
                                         "budget_mib": 1024, "evictions": 3, "parks": 10, "restores": 4}},
                "totals": {{"prompt_tokens": 4000, "reused": 1000, "drafts_offered": 100,
                            "drafts_accepted": 80}}
            }}"#
        )
    }

    #[test]
    fn converts_strata_json_and_uses_the_engine_first_token_time() {
        let mut adapter = Adapter::new();
        let sample = adapter
            .convert(&body(2.5, "req-1"), Instant::now())
            .unwrap();
        assert_eq!(sample.engine, Some(crate::engine::EngineKind::Strata));
        assert_eq!(
            sample
                .simple
                .iter()
                .find(|(k, _)| k.name == "sglang:num_running_reqs")
                .map(|(_, v)| *v),
            Some(1.0)
        );
        assert_eq!(
            sample
                .simple
                .iter()
                .find(|(k, _)| k.name == "sglang:num_queue_reqs")
                .map(|(_, v)| *v),
            Some(2.0)
        );
        let ttft = &sample.hist[&SeriesKey {
            name: "sglang:time_to_first_token_seconds".into(),
            labels: vec![],
        }];
        assert_eq!(ttft.count, 1);
        // 2.5s falls in the 2s..5s bucket
        let idx = ttft.le.iter().position(|le| *le >= 2.5).expect("bucket");
        assert_eq!(ttft.counts[idx], 1.0);
        assert_eq!(
            sample
                .simple
                .iter()
                .find(|(k, _)| k.name == "sglang:cache_hit_rate")
                .map(|(_, v)| *v),
            Some(0.25)
        );
    }

    #[test]
    fn repeated_requests_are_not_double_counted() {
        let mut adapter = Adapter::new();
        let t0 = Instant::now();
        adapter.convert(&body(2.5, "req-1"), t0).unwrap();
        let second = adapter
            .convert(&body(2.5, "req-1"), t0 + std::time::Duration::from_secs(1))
            .unwrap();
        let ttft = &second.hist[&SeriesKey {
            name: "sglang:time_to_first_token_seconds".into(),
            labels: vec![],
        }];
        assert_eq!(ttft.count, 1);
    }

    #[test]
    fn missing_blocks_do_not_fail_the_scrape() {
        let mut adapter = Adapter::new();
        let sample = adapter
            .convert(r#"{"engine": {}, "live": {}}"#, Instant::now())
            .unwrap();
        assert!(!sample.simple.is_empty());
    }
}
