//! Request-level depth routing preserving `DeepSeek-V4.1-Flash` API compatibility.

use crate::config::{CodaMode, DEFAULT_SERVED_MODEL};

#[derive(Debug, Clone, PartialEq)]
pub struct RequestHints {
    pub model: Option<String>,
    pub extra_loop_depth: Option<usize>,
    pub reasoning_effort: Option<String>,
    pub enable_thinking: Option<bool>,
    pub loopcd_omega_override: Option<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RoutedExecution {
    pub loop_depth: usize,
    pub loopcd_omega: f32,
    pub served_model: String,
    pub graph_id: String,
    pub enable_thinking: Option<bool>,
}

#[derive(Debug, Clone)]
pub struct DepthRouter {
    pub canonical_model: String,
    pub default_depth: usize,
    pub max_depth: usize,
    pub high_effort_depth: usize,
    pub default_omega: f32,
    pub coda_mode: CodaMode,
}

impl Default for DepthRouter {
    fn default() -> Self {
        Self {
            canonical_model: DEFAULT_SERVED_MODEL.to_string(),
            default_depth: 1,
            max_depth: 3,
            high_effort_depth: 2,
            default_omega: 0.0,
            coda_mode: CodaMode::Dual,
        }
    }
}

impl DepthRouter {
    pub fn route(&self, req: &RequestHints) -> Result<RoutedExecution, String> {
        let requested_model = req
            .model
            .as_deref()
            .unwrap_or(self.canonical_model.as_str());

        let alias_depth = match requested_model {
            m if m == self.canonical_model => None,
            "DeepSeek-V4.1-Flash" => None,
            "DeepSeek-V4.1-Flash-Stock" => Some(1),
            "DeepSeek-V4.1-Flash-Loop" | "DeepSeek-V4.1-Flash-Loop2" => Some(2),
            "DeepSeek-V4.1-Flash-Loop3" => Some(3),
            other => return Err(format!("Unknown model alias: {other}")),
        };

        let depth = if let Some(explicit) = req.extra_loop_depth {
            explicit
        } else if let Some(d) = alias_depth {
            d
        } else if let Some(ref effort) = req.reasoning_effort {
            match effort.trim().to_ascii_lowercase().as_str() {
                "none" | "minimal" | "low" => 1,
                "medium" => 2.min(self.max_depth),
                "high" => self.high_effort_depth,
                "xhigh" => self.max_depth,
                other => return Err(format!("Unsupported reasoning_effort: {other}")),
            }
        } else {
            self.default_depth
        };

        if depth < 1 || depth > self.max_depth {
            return Err(format!(
                "Requested loop_depth {depth} outside [1, {}]",
                self.max_depth
            ));
        }
        if depth == 1 && self.coda_mode == CodaMode::Merge {
            return Err("T=1 stock fallback unavailable when coda_mode=merge".into());
        }

        let omega = if depth == 1 {
            0.0
        } else {
            req.loopcd_omega_override.unwrap_or(self.default_omega)
        };

        Ok(RoutedExecution {
            loop_depth: depth,
            loopcd_omega: omega,
            served_model: self.canonical_model.clone(),
            graph_id: format!("ds41_loop_t{depth}"),
            enable_thinking: req.enable_thinking,
        })
    }
}
