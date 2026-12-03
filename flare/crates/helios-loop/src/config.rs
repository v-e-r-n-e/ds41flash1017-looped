//! Configuration structs for DeepSeek-V4.1-Flash-1017 and `loop.json` adapters.

use std::fmt;

pub const DEFAULT_FLARE_REVISION: &str = "1a828e726b79adef9a686afd66a588567e20d96c";
pub const DEFAULT_SERVED_MODEL: &str = "DeepSeek-V4.1-Flash";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodaMode {
    /// Fused side-branch LoRA gated on `T > 1`; preserves bit-exact `T=1` stock fallback.
    Dual,
    /// Coda LoRA (`L36-L39`) folded directly into base weights for zero runtime GEMM cost.
    Merge,
}

impl CodaMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            CodaMode::Dual => "dual",
            CodaMode::Merge => "merge",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "dual" => Ok(CodaMode::Dual),
            "merge" => Ok(CodaMode::Merge),
            other => Err(format!("Unsupported coda_mode: {other}")),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct DS41Topology {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub encoder_start: usize,
    pub encoder_end: usize, // L0-L20 inclusive
    pub prelude_start: usize,
    pub prelude_end: usize, // L21-L23 inclusive
    pub core_start: usize,
    pub core_end: usize, // L24-L35 inclusive
    pub coda_start: usize,
    pub coda_end: usize, // L36-L39 inclusive
    pub n_streams: usize,
    pub swa_window: usize,
    pub mtp_draft_tokens: usize,
}

impl Default for DS41Topology {
    fn default() -> Self {
        Self {
            hidden_size: 5120,
            num_hidden_layers: 40,
            encoder_start: 0,
            encoder_end: 20,
            prelude_start: 21,
            prelude_end: 23,
            core_start: 24,
            core_end: 35,
            coda_start: 36,
            coda_end: 39,
            n_streams: 4,
            swa_window: 128,
            mtp_draft_tokens: 7,
        }
    }
}

impl DS41Topology {
    pub fn validate(&self) -> Result<(), String> {
        if self.n_streams != 4 {
            return Err(format!("DS4.1 requires n_streams=4, got {}", self.n_streams));
        }
        if self.swa_window == 0 {
            return Err("swa_window must be > 0".into());
        }
        if self.encoder_start != 0
            || self.encoder_end + 1 != self.prelude_start
            || self.prelude_end + 1 != self.core_start
            || self.core_end + 1 != self.coda_start
            || self.coda_end + 1 != self.num_hidden_layers
        {
            return Err("Non-contiguous DS4.1 layer partition".into());
        }
        Ok(())
    }

    pub fn is_encoder(&self, layer: usize) -> bool {
        layer >= self.encoder_start && layer <= self.encoder_end
    }

    pub fn is_prelude(&self, layer: usize) -> bool {
        layer >= self.prelude_start && layer <= self.prelude_end
    }

    pub fn is_core(&self, layer: usize) -> bool {
        layer >= self.core_start && layer <= self.core_end
    }

    pub fn is_coda(&self, layer: usize) -> bool {
        layer >= self.coda_start && layer <= self.coda_end
    }

    pub fn core_layer_count(&self) -> usize {
        self.core_end - self.core_start + 1
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct LoopAdapterConfig {
    pub adapter_id: String,
    pub base_flare_revision: String,
    pub default_loop_depth: usize,
    pub max_loop_depth: usize,
    pub core_lora_rank: usize,
    pub core_lora_alpha: f32,
    pub coda_lora_rank: usize,
    pub coda_lora_alpha: f32,
    pub loopcd_omega: f32,
    pub coda_mode: CodaMode,
    pub pass_conditioned_router: bool,
    pub pass_step_embeddings: bool,
    pub dspark_mtp_distilled: bool,
}

impl Default for LoopAdapterConfig {
    fn default() -> Self {
        Self {
            adapter_id: "r5a-000300".to_string(),
            base_flare_revision: DEFAULT_FLARE_REVISION.to_string(),
            default_loop_depth: 2,
            max_loop_depth: 3,
            core_lora_rank: 16,
            core_lora_alpha: 16.0,
            coda_lora_rank: 16,
            coda_lora_alpha: 16.0,
            loopcd_omega: 0.0,
            coda_mode: CodaMode::Dual,
            pass_conditioned_router: false,
            pass_step_embeddings: false,
            dspark_mtp_distilled: false,
        }
    }
}

impl LoopAdapterConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.adapter_id.is_empty() || self.adapter_id.contains('/') {
            return Err(format!("Invalid adapter_id: {}", self.adapter_id));
        }
        if self.max_loop_depth < 2 || self.max_loop_depth > 8 {
            return Err(format!(
                "max_loop_depth {} outside [2, 8]",
                self.max_loop_depth
            ));
        }
        if self.default_loop_depth < 1 || self.default_loop_depth > self.max_loop_depth {
            return Err(format!(
                "default_loop_depth {} outside [1, {}]",
                self.default_loop_depth, self.max_loop_depth
            ));
        }
        if self.core_lora_rank == 0 || self.coda_lora_rank == 0 {
            return Err("LoRA rank must be > 0".into());
        }
        Ok(())
    }
}

impl fmt::Display for CodaMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}
