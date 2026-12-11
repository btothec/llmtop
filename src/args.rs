use clap::Parser;

use crate::engine::EngineKind;

fn finite_interval(s: &str) -> Result<f64, String> {
    let v: f64 = s.parse().map_err(|_| format!("invalid number: {s}"))?;
    if v.is_finite() {
        Ok(v)
    } else {
        Err(format!("interval must be finite, got {s}"))
    }
}

/// btop-style live TUI for local LLM inference engines.
///
/// Scrapes the engine's metrics endpoint once per interval and renders a
/// dense, plain-language status screen. Supports SGLang, vLLM, llama.cpp,
/// TGI, TensorRT-LLM, LMDeploy, Strata and Project Maya. Nothing is persisted; the
/// only state is the in-memory 5s/15s/60s window.
#[derive(Parser, Debug)]
#[command(name = "llmtop", version, about)]
pub struct Args {
    /// Base URL of the inference server (default: vLLM's default port).
    #[arg(long, default_value = "http://localhost:8000")]
    pub url: String,

    /// Engine to read. Auto-detected from the metrics endpoint by default.
    #[arg(long, value_enum, default_value_t = EngineKind::Auto)]
    pub engine: EngineKind,

    /// Path of the metrics endpoint, when it is not the engine's default.
    #[arg(long)]
    pub metrics_path: Option<String>,

    /// Display name for the model, when the engine does not label its metrics.
    #[arg(long)]
    pub model_label: Option<String>,

    /// Bearer token, if the server was started with --api-key.
    #[arg(long)]
    pub api_key: Option<String>,

    /// Legacy alias for --engine maya.
    #[arg(long, hide = true)]
    pub maya: bool,

    /// Accept invalid/self-signed TLS certificates (homelab proxies).
    #[arg(long)]
    pub insecure: bool,

    /// Scrape interval in seconds (clamped 0.5–10; adjustable live with +/-).
    #[arg(long, default_value_t = 1.0, value_parser = finite_interval)]
    pub interval: f64,

    /// Theme: gruvbox | catppuccin | tokyonight.
    #[arg(long, default_value = "gruvbox")]
    pub theme: String,

    /// Force compact layout (normally auto-detected from terminal size).
    #[arg(long)]
    pub compact: bool,

    /// Print one text snapshot and exit (for scripts/logs).
    #[arg(long)]
    pub once: bool,
}

impl Args {
    /// Effective engine: --maya still pins maya for older launch scripts.
    pub fn engine_kind(&self) -> EngineKind {
        if self.maya {
            EngineKind::Maya
        } else {
            self.engine
        }
    }
}
