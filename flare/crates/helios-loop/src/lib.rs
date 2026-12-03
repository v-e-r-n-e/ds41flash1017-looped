//! Native recurrent-depth looping runtime module for NVIDIA Flare (`helios`).
//!
//! Designed to integrate into `NVIDIA/flare-local-inference` (`helios` crate) with:
//! - Isolated per-pass 128-token SWA KV ring buffers for core layers `L24-L35` only
//!   (`L0-L20` shared-KV encoder untouched and shared across depths).
//! - Prefix-cache block namespacing by `(depth_t, adapter_id, loopcd_omega)`.
//! - Static CUDA graph unrolling specs (`T=1` bit-exact stock, `T=2`, parameterized `T=3`).
//! - Request-level depth routing preserving `DeepSeek-V4.1-Flash` API compatibility
//!   (`chat_template_kwargs.enable_thinking`).
//! - Offline RFC 8032 Ed25519 runtime package manifest & publisher key verification.

pub mod config;
pub mod graph;
pub mod math;
pub mod routing;
pub mod signing;
pub mod swa_kv;
