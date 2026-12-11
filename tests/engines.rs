use std::time::{Duration, Instant};

use llmtop::derive::derive;
use llmtop::engine::prometheus::PromAdapter;
use llmtop::engine::EngineKind;
use llmtop::history::History;

/// Add `delta` to the last number on the named family's first data line, so
/// two scrapes produce a real counter interval.
fn bump(body: &str, prefix: &str, delta: f64) -> String {
    let mut out = String::new();
    let mut done = false;
    for line in body.lines() {
        if !done && line.starts_with(prefix) && !line.starts_with('#') {
            let mut parts: Vec<String> = line.split_whitespace().map(String::from).collect();
            if let Some(value) = parts.last_mut() {
                if let Ok(v) = value.parse::<f64>() {
                    *value = format!("{}", v + delta);
                    done = true;
                }
            }
            out.push_str(&parts.join(" "));
        } else {
            out.push_str(line);
        }
        out.push('\n');
    }
    out
}

#[test]
fn vllm_fixture_feeds_the_dashboard() {
    let body = include_str!("fixtures/vllm_live.txt");
    let bumped = bump(body, "vllm:generation_tokens_total{", 1000.0);
    let adapter = PromAdapter::new(EngineKind::Vllm);
    let mut h = History::default();
    let t0 = Instant::now();
    h.push(t0, adapter.parse(body).unwrap());
    h.push(t0 + Duration::from_secs(1), adapter.parse(&bumped).unwrap());
    let d = derive(&h, 2).expect("vllm fixture must derive");
    assert_eq!(d.model, "DeepSeek-V4-Flash-Vision-Exp");
    assert_eq!(d.engine_kind, EngineKind::Vllm);
    assert_eq!(d.running, Some(2.0));
    assert_eq!(d.queue, Some(0.0));
    assert!(
        d.decode_rate[2].unwrap_or(0.0) > 0.0,
        "decode window should see the counter bump"
    );
    assert!(d.ttft[2].p95.is_some(), "TTFT histogram missing");
    assert!(d.itl[2].p50.is_some(), "ITL histogram missing");
    let kv = d.pools.iter().find(|p| p.name == "KV").expect("KV pool");
    assert_eq!(kv.total, Some(1_035_888.0));
    assert!(kv.used.unwrap() > 0.0);
    assert!(d.cache_hit.unwrap_or(0.0) > 0.9);
}

#[test]
fn llamacpp_fixture_feeds_the_dashboard() {
    let body = r#"
llamacpp:requests_processing 3
llamacpp:requests_deferred 1
llamacpp:tokens_predicted_total 1000
llamacpp:prompt_tokens_total 500
llamacpp:prompt_tokens_cached_total 1500
llamacpp:spec_decode_num_accepted_tokens_total 80
llamacpp:spec_decode_num_draft_tokens_total 100
llamacpp:spec_decode_num_drafts_total 20
"#;
    let bumped = bump(body, "llamacpp:tokens_predicted_total", 200.0);
    let adapter = PromAdapter::new(EngineKind::Llamacpp);
    let mut h = History::default();
    let t0 = Instant::now();
    h.push(t0, adapter.parse(body).unwrap());
    h.push(t0 + Duration::from_secs(1), adapter.parse(&bumped).unwrap());
    let d = derive(&h, 2).expect("llamacpp fixture must derive");
    assert_eq!(d.engine_kind, EngineKind::Llamacpp);
    assert_eq!(d.running, Some(3.0));
    assert_eq!(d.queue, Some(1.0));
    assert!(d.decode_rate[2].unwrap_or(0.0) >= 200.0);
    assert!(d.pools.is_empty(), "llama.cpp has no KV pool metric");
    assert!((d.cache_hit.unwrap() - 0.75).abs() < 1e-9);
    assert!((d.spec_accept.unwrap() - 0.8).abs() < 1e-9);
}

#[test]
fn tgi_histograms_become_latency_and_token_counters() {
    let first = r#"
tgi_batch_current_size 2
tgi_queue_size 5
# TYPE tgi_request_duration histogram
tgi_request_duration_bucket{le="+Inf"} 0
tgi_request_duration_count 0
tgi_request_duration_sum 0
# TYPE tgi_request_generated_tokens histogram
tgi_request_generated_tokens_bucket{le="+Inf"} 0
tgi_request_generated_tokens_count 0
tgi_request_generated_tokens_sum 0
"#;
    let second = r#"
tgi_batch_current_size 2
tgi_queue_size 5
# TYPE tgi_request_duration histogram
tgi_request_duration_bucket{le="1"} 1
tgi_request_duration_bucket{le="+Inf"} 1
tgi_request_duration_count 1
tgi_request_duration_sum 0.4
# TYPE tgi_request_generated_tokens histogram
tgi_request_generated_tokens_bucket{le="64"} 1
tgi_request_generated_tokens_bucket{le="+Inf"} 1
tgi_request_generated_tokens_count 1
tgi_request_generated_tokens_sum 100
"#;
    let adapter = PromAdapter::new(EngineKind::Tgi);
    let mut h = History::default();
    let t0 = Instant::now();
    h.push(t0, adapter.parse(first).unwrap());
    h.push(t0 + Duration::from_secs(1), adapter.parse(second).unwrap());
    let d = derive(&h, 2).expect("TGI fixture must derive");
    assert_eq!(d.engine_kind, EngineKind::Tgi);
    assert_eq!(d.running, Some(2.0));
    assert_eq!(d.queue, Some(5.0));
    assert!(d.e2e[2].p50.is_some(), "TGI e2e snapshot quantile");
    assert!(
        d.decode_rate[2].unwrap_or(0.0) >= 100.0,
        "histogram sum delta should be the token rate"
    );
}

#[test]
fn trtllm_and_lmdeploy_prefixes_map() {
    for (kind, body) in [
        (
            EngineKind::Trtllm,
            r#"trtllm_num_requests_running 1
trtllm_num_requests_waiting 2
trtllm_generation_tokens 100
trtllm_prompt_tokens 50
trtllm_kv_cache_utilization 0.5
trtllm_kv_cache_hit_rate 0.8
"#,
        ),
        (
            EngineKind::Lmdeploy,
            r#"lmdeploy:num_requests_running 4
lmdeploy:num_requests_waiting 1
lmdeploy:generation_tokens_total 100
lmdeploy:prompt_tokens_total 50
lmdeploy:gpu_cache_usage_perc 0.25
lmdeploy:prefix_cache_hit_rate 0.7
"#,
        ),
    ] {
        let sample = PromAdapter::new(kind).parse(body).unwrap();
        assert_eq!(
            sample
                .simple
                .iter()
                .find(|(k, _)| k.name == "sglang:num_running_reqs")
                .map(|(_, v)| *v),
            Some(if kind == EngineKind::Trtllm { 1.0 } else { 4.0 })
        );
        assert!(sample
            .simple
            .iter()
            .any(|(k, _)| k.name == "sglang:cache_hit_rate"));
    }
}
