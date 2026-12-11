pub mod prometheus;

use std::time::Instant;

use anyhow::Result;
use clap::ValueEnum;

use crate::metrics::Sample;

/// Engines llmtop can read. `Auto` detects the engine from the scrape body;
/// every other variant pins the parser.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum EngineKind {
    #[default]
    Auto,
    Sglang,
    Vllm,
    Llamacpp,
    Tgi,
    Trtllm,
    Lmdeploy,
    Ollama,
    Maya,
    Strata,
}

impl EngineKind {
    /// Human-facing engine name used in metric labels and the header.
    pub fn display(self) -> &'static str {
        match self {
            EngineKind::Auto => "auto",
            EngineKind::Sglang => "SGLang",
            EngineKind::Vllm => "vLLM",
            EngineKind::Llamacpp => "llama.cpp",
            EngineKind::Tgi => "TGI",
            EngineKind::Trtllm => "TensorRT-LLM",
            EngineKind::Lmdeploy => "LMDeploy",
            EngineKind::Ollama => "Ollama",
            EngineKind::Maya => "maya",
            EngineKind::Strata => "Strata",
        }
    }

    /// Relative paths to try for this engine's metrics endpoint, best first.
    /// TensorRT-LLM serves request metrics at `/prometheus/metrics` and JSON
    /// iteration stats at `/metrics`.
    pub fn metrics_paths(self) -> &'static [&'static str] {
        match self {
            EngineKind::Trtllm => &["/prometheus/metrics", "/metrics"],
            EngineKind::Auto => &["/metrics", "/prometheus/metrics"],
            _ => &["/metrics"],
        }
    }

    pub fn fixed(self) -> Option<EngineKind> {
        (self != EngineKind::Auto).then_some(self)
    }
}

impl std::fmt::Display for EngineKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.display())
    }
}

/// Identify an engine from its metrics body. Maya's JSON is checked first;
/// every other engine exports Prometheus text with a family-name prefix.
pub fn detect(body: &str) -> Option<EngineKind> {
    let trimmed = body.trim_start();
    if trimmed.starts_with('{') {
        // Maya and Strata both serve JSON /metrics. Strata publishes the
        // conversation cache and pool counters; Maya carries maya_version.
        if trimmed.contains("maya_version") || trimmed.contains("\"tiers\"") {
            return Some(EngineKind::Maya);
        }
        if trimmed.contains("conversation_cache")
            || trimmed.contains("pool_workers")
            || trimmed.contains("prefill_stages")
        {
            return Some(EngineKind::Strata);
        }
        return (trimmed.contains("\"engine\"") && trimmed.contains("\"live\""))
            .then_some(EngineKind::Maya);
    }
    if body.contains("sglang:") {
        Some(EngineKind::Sglang)
    } else if body.contains("vllm:") {
        Some(EngineKind::Vllm)
    } else if body.contains("llamacpp:") {
        Some(EngineKind::Llamacpp)
    } else if body.contains("lmdeploy:") {
        Some(EngineKind::Lmdeploy)
    } else if body.contains("trtllm_") {
        Some(EngineKind::Trtllm)
    } else if body.contains("tgi_") {
        Some(EngineKind::Tgi)
    } else if body.contains("ollama_") {
        Some(EngineKind::Ollama)
    } else {
        None
    }
}

/// True when a body carries the metric family the pinned parser needs.
fn validates(kind: EngineKind, body: &str) -> bool {
    match kind {
        EngineKind::Auto => false,
        EngineKind::Sglang => body.contains("sglang:"),
        EngineKind::Vllm => body.contains("vllm:"),
        EngineKind::Llamacpp => body.contains("llamacpp:"),
        EngineKind::Tgi => body.contains("tgi_"),
        EngineKind::Trtllm => body.contains("trtllm_"),
        EngineKind::Lmdeploy => body.contains("lmdeploy:"),
        EngineKind::Ollama => body.contains("ollama_"),
        EngineKind::Maya => {
            body.trim_start().starts_with('{')
                && body.contains("\"engine\"")
                && body.contains("\"live\"")
                && !body.contains("conversation_cache")
        }
        EngineKind::Strata => {
            body.trim_start().starts_with('{')
                && body.contains("\"engine\"")
                && body.contains("\"live\"")
                && (body.contains("conversation_cache") || body.contains("pool_workers"))
        }
    }
}

enum InnerAdapter {
    Sglang,
    Maya(Box<crate::maya::Adapter>),
    Strata(Box<crate::strata::Adapter>),
    Prom(prometheus::PromAdapter),
}

/// Stateful per-endpoint adapter. Until the first successful scrape it stays
/// undecided; then it locks onto the detected (or pinned) engine.
pub struct SourceAdapter {
    forced: Option<EngineKind>,
    model_label: Option<String>,
    inner: Option<InnerAdapter>,
    pub detected: Option<EngineKind>,
}

impl SourceAdapter {
    pub fn new(engine: EngineKind, model_label: Option<String>) -> Self {
        Self {
            forced: engine.fixed(),
            model_label,
            inner: None,
            detected: None,
        }
    }

    pub fn parse(&mut self, body: &str, now: Instant) -> Result<Sample> {
        if self.inner.is_none() {
            let kind = match self.forced {
                Some(kind) => kind,
                None => detect(body).ok_or_else(|| {
                    anyhow::anyhow!(
                        "could not identify the inference engine; pass --engine sglang|vllm|llamacpp|tgi|trtllm|lmdeploy|maya|ollama"
                    )
                })?,
            };
            if !validates(kind, body) {
                anyhow::bail!(
                    "endpoint does not look like {}: expected its metrics family in the response",
                    kind.display()
                );
            }
            self.detected = Some(kind);
            self.inner = Some(match kind {
                EngineKind::Maya => InnerAdapter::Maya(Box::new(crate::maya::Adapter::new())),
                EngineKind::Strata => InnerAdapter::Strata(Box::new(crate::strata::Adapter::new())),
                EngineKind::Sglang => InnerAdapter::Sglang,
                _ => InnerAdapter::Prom(
                    prometheus::PromAdapter::new(kind).with_model_label(self.model_label.clone()),
                ),
            });
        }

        let mut sample = match self.inner.as_mut().expect("adapter set above") {
            InnerAdapter::Sglang => crate::metrics::parse(body)?,
            InnerAdapter::Maya(adapter) => adapter.convert(body, now)?,
            InnerAdapter::Strata(adapter) => adapter.convert(body, now)?,
            InnerAdapter::Prom(adapter) => adapter.parse(body)?,
        };
        sample.engine = self.detected;
        Ok(sample)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_each_prometheus_prefix() {
        assert_eq!(
            detect("sglang:num_running_reqs 1\n"),
            Some(EngineKind::Sglang)
        );
        assert_eq!(
            detect("vllm:num_requests_running 1\n"),
            Some(EngineKind::Vllm)
        );
        assert_eq!(
            detect("llamacpp:requests_processing 1\n"),
            Some(EngineKind::Llamacpp)
        );
        assert_eq!(detect("tgi_queue_size 1\n"), Some(EngineKind::Tgi));
        assert_eq!(
            detect("trtllm_num_requests_running 1\n"),
            Some(EngineKind::Trtllm)
        );
        assert_eq!(
            detect("lmdeploy:num_requests_running 1\n"),
            Some(EngineKind::Lmdeploy)
        );
        assert_eq!(
            detect(r#"{"engine": {}, "live": {}}"#),
            Some(EngineKind::Maya)
        );
        assert_eq!(
            detect(r#"{"engine": {}, "live": {}, "conversation_cache": {}}"#),
            Some(EngineKind::Strata)
        );
    }

    #[test]
    fn unknown_bodies_are_not_guessed() {
        assert_eq!(detect("junk 1\n"), None);
        assert_eq!(detect(r#"{"status":"ok"}"#), None);
    }
}
