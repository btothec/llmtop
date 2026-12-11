use std::collections::{BTreeMap, HashSet};
use std::time::Instant;

use anyhow::Context;
use serde_json::Value;

use crate::metrics::{HistSeries, Sample, SeriesKey};

/// Latency bucket bounds, seconds: the coarse ladder shared by TTFT and
/// end-to-end. Requests span milliseconds to minutes, so the ladder is
/// geometric from 5ms to a minute; anything above counts in +Inf.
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

/// Inter-token latency bounds, seconds: one token arrives from ~2ms to
/// seconds apart, so the ladder is finer at the bottom than [`LAT_BOUNDS`].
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

/// Prompt-size bucket bounds, tokens: 128 up to the engine's largest
/// supported context; anything longer counts in +Inf.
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

/// A monotone counter synthesized from a live reading that restarts with
/// every request (prompt position, generated count, cached prefix length).
/// A reading below the previous one is a new request, so it counts in full
/// from zero; a missing reading (the field only exists while the engine is
/// busy) gaps without moving the counter.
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

/// A counter synthesized from a live rate (maya's `live.tok_s`): each scrape
/// adds the measured rate times the scrape interval. This keeps llmtop's
/// counter-delta machinery fed with smooth throughput even though maya
/// reports a rate, not a cumulative token count.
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

/// Cumulative bucket ladder for one histogram family.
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

/// Stateful maya `/metrics` (JSON) adapter.
///
/// maya reports live readings and a short finished-request history, not
/// sglang's cumulative counters and histograms. The adapter synthesizes the
/// counters llmtop's rates are built on (decode tokens from `live.tok_s`,
/// prompt tokens from the engine's progress readings) and accumulates a
/// session histogram from the requests maya keeps, so one Sample per scrape
/// carries everything the existing dashboard and `--once` output read.
pub struct Adapter {
    computed: Monotone,
    cached: Monotone,
    decode: RateCounter,
    seen_requests: HashSet<u64>,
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

/// Walk a JSON object path, yielding the leaf value when every key exists.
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

    /// Convert one maya `/metrics` JSON body into a llmtop [`Sample`].
    pub fn convert(&mut self, body: &str, now: Instant) -> anyhow::Result<Sample> {
        let root: Value = serde_json::from_str(body).context("maya /metrics is not JSON")?;
        if !root.is_object() {
            anyhow::bail!("maya /metrics: expected a JSON object");
        }

        // One histogram observation per finished request, at most once:
        // maya keeps the last dozen requests and lists a request again on
        // every scrape while it stays in that window.
        if let Some(requests) = root.get("requests").and_then(Value::as_array) {
            for request in requests {
                self.observe_request(request);
            }
        }

        // Counters: decode from the reported aggregate rate, prompt work
        // from the engine's progress readings (position reached and the
        // reused prefix the conversation cache already held).
        let decode_cum = self.decode.add(number(&root, &["live", "tok_s"]), now);
        let reused = number(&root, &["live", "prompt_reused"]);
        let read = number(&root, &["live", "prompt_read"]);
        let computed_now = read.map(|r| (r - reused.unwrap_or(0.0)).max(0.0));
        let computed_cum = self.computed.add(computed_now);
        let cached_cum = self.cached.add(reused);

        let mut sample = Sample {
            engine: Some(crate::engine::EngineKind::Maya),
            ..Sample::default()
        };
        // marks this sample as maya's, so the shared dashboard picks maya's
        // gauge-based prefill readings and extra panels
        put(&mut sample.simple, "maya:adapter", vec![], 1.0);

        let model = text(&root, &["engine", "model_label"])
            .or_else(|| text(&root, &["engine", "model"]))
            .unwrap_or("maya");
        let version = text(&root, &["engine", "maya_version"]).unwrap_or("");
        let engine = if version.is_empty() {
            "maya".to_string()
        } else {
            format!("maya {version}")
        };

        let running = number(&root, &["live", "active"]).unwrap_or(0.0);
        let queued = number(&root, &["live", "queued"]).unwrap_or(0.0);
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

        // Session-average prefix-cache hit, the gauge llmtop falls back to
        // while the effective-token windows have no paired delta yet.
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

        // maya-specific extras the dashboard shows in place of sglang's
        // L2-tier rows: expert residency and the engram lookup cache.
        let extras: [(&str, &[&str]); 10] = [
            ("maya:vram_hit", &["tiers", "now", "vram_hit"]),
            ("maya:ram_fetch", &["tiers", "now", "ram_fetch"]),
            ("maya:disk", &["tiers", "now", "disk"]),
            ("maya:promo", &["tiers", "now", "promo"]),
            ("maya:helper_ms", &["tiers", "now", "helper_ms"]),
            ("maya:engram_rows", &["tiers", "now", "eg_cache_rows"]),
            ("maya:engram_cap", &["tiers", "now", "eg_cache_cap"]),
            ("maya:slot_disk", &["tiers", "now", "slot_disk"]),
            ("maya:loop_detected", &["loop_guard", "detected"]),
            ("maya:loop_stopped", &["loop_guard", "stopped"]),
        ];
        for (name, path) in extras {
            if let Some(value) = number(&root, path) {
                put(&mut sample.simple, name, vec![], value);
            }
        }
        // while the engine reads a prompt, maya reports the mean read rate
        // (cached prefix excluded). The progress counter only moves at the
        // engine's own log intervals, so the hero carries this reading too:
        // a prompt can be minutes of reading without a counter jump.
        if text(&root, &["live", "state"]) == Some("reading") {
            if let Some(rate) = number(&root, &["live", "prefill_tok_s_mean"]).filter(|v| *v > 0.0)
            {
                put(&mut sample.simple, "maya:prefill_tok_s", vec![], rate);
            }
        }
        let hits = number(&root, &["tiers", "now", "eg_lookup_hits"]);
        let lookups = number(&root, &["tiers", "now", "eg_lookup_rows"]);
        if let (Some(hits), Some(lookups)) = (hits, lookups) {
            if lookups > 0.0 {
                put(
                    &mut sample.simple,
                    "maya:engram_hit_rate",
                    vec![],
                    (hits / lookups).clamp(0.0, 1.0),
                );
            }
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
        let Some(time) = request.get("time").and_then(Value::as_f64) else {
            return;
        };
        if !time.is_finite() || !self.seen_requests.insert(time.to_bits()) {
            return;
        }
        let prompt_tokens = request.get("prompt_tokens").and_then(Value::as_f64);
        let reused = request.get("reused").and_then(Value::as_f64).unwrap_or(0.0);
        if let Some(seconds) = request.get("prompt_ms").and_then(Value::as_f64) {
            self.ttft.observe(seconds / 1000.0);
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
    use crate::metrics::parse;

    fn body(tok_s: f64, read: f64, reused: f64, request_time: f64) -> String {
        format!(
            r#"{{
                "engine": {{"model": "deepseek-v4.1-flash", "model_label": "DeepSeek V4.1", "maya_version": "1.1.90"}},
                "live": {{"state": "generating", "active": 1, "queued": 0, "tok_s": {tok_s},
                          "prompt_read": {read}, "prompt_total": {read}, "prompt_reused": {reused}, "generated": 100}},
                "tiers": {{"now": {{"vram_hit": 0.99, "ram_fetch": 1.5, "disk": 0.1, "promo": 0.2,
                                   "helper_ms": 0.08, "eg_cache_rows": 1000, "eg_cache_cap": 2000,
                                   "eg_lookup_rows": 400, "eg_lookup_hits": 300, "slot_disk": 4}}}},
                "requests": [{{
                    "time": {request_time}, "duration_s": 2.5, "prompt_ms": 1000.0,
                    "decode_ms": 1400.0, "output_tokens": 70, "prompt_tokens": 500, "reused": 300
                }}],
                "requests_kept": 1,
                "totals": {{"prompt_tokens": 500, "reused": 300, "drafts_accepted": 8, "drafts_offered": 10}},
                "loop_guard": {{"detected": 1, "stopped": 0}}
            }}"#
        )
    }

    #[test]
    fn converts_maya_json_to_the_metric_names_llmtop_reads() {
        let mut adapter = Adapter::new();
        let t0 = Instant::now();
        let sample = adapter
            .convert(&body(50.0, 1000.0, 300.0, 1.0), t0)
            .unwrap();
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
                .find(|(k, _)| k.name == "maya:engram_hit_rate")
                .map(|(_, v)| *v),
            Some(0.75)
        );
        // one request: 1000 ms prompt time, 1400 ms over 70 tokens
        assert_eq!(sample.hist.len(), 5);
        let ttft = &sample.hist[&SeriesKey {
            name: "sglang:time_to_first_token_seconds".into(),
            labels: vec![],
        }];
        assert_eq!(ttft.count, 1);
    }

    #[test]
    fn repeated_requests_count_once_and_counters_only_grow() {
        let mut adapter = Adapter::new();
        let t0 = Instant::now();
        let first = adapter
            .convert(&body(50.0, 1000.0, 300.0, 1.0), t0)
            .unwrap();
        let second = adapter
            .convert(
                &body(60.0, 2000.0, 300.0, 1.0),
                t0 + std::time::Duration::from_secs(1),
            )
            .unwrap();
        let ttft = SeriesKey {
            name: "sglang:time_to_first_token_seconds".into(),
            labels: vec![],
        };
        assert_eq!(first.hist[&ttft].count, 1);
        assert_eq!(second.hist[&ttft].count, 1, "request counted twice");
        let counter = |s: &Sample, mode: &str| {
            s.simple
                .iter()
                .find(|(k, _)| {
                    k.name == "sglang:realtime_tokens_total" && k.has_label("mode", mode)
                })
                .map(|(_, v)| *v)
                .unwrap()
        };
        assert!(counter(&second, "decode") >= counter(&first, "decode"));
        assert!(counter(&second, "prefill_compute") >= counter(&first, "prefill_compute"));
    }

    #[test]
    fn missing_fields_do_not_fail_the_scrape() {
        let mut adapter = Adapter::new();
        let sample = adapter
            .convert(r#"{"engine": {}, "live": {}}"#, Instant::now())
            .unwrap();
        assert!(!sample.simple.is_empty());
    }

    #[test]
    fn a_sglang_payload_is_not_accepted_as_maya() {
        let mut adapter = Adapter::new();
        let err = adapter
            .convert(
                "# TYPE sglang:num_running_reqs gauge\nsglang:num_running_reqs 1\n",
                Instant::now(),
            )
            .unwrap_err();
        assert!(format!("{err:#}").contains("not JSON"));
        // the text parser would otherwise silently see an empty sample
        assert!(parse("sglang:num_running_reqs 1\n").is_ok());
    }
}
