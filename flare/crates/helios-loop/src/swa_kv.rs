//! Per-pass 128-token SWA KV slot allocator (`L24-L35` only) and prefix-cache namespacing.

use std::collections::BTreeMap;

use crate::config::DS41Topology;

/// Ring-buffer descriptor for a single `(layer_idx, pass_idx)` 128-token SWA KV slot.
#[derive(Debug, Clone)]
pub struct SwaRingSlot {
    pub layer_idx: usize,
    pub pass_idx: usize,
    pub window_size: usize,
    pub total_written: usize,
    /// Token positions currently stored in each physical ring slot `[0..window_size]`.
    positions: Vec<i64>,
    /// Minimal K/V payload storage (`window_size * dim`) for deterministic ring tests.
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

impl SwaRingSlot {
    pub fn new(layer_idx: usize, pass_idx: usize, window_size: usize, dim: usize) -> Self {
        Self {
            layer_idx,
            pass_idx,
            window_size,
            total_written: 0,
            positions: vec![-1; window_size],
            keys: vec![vec![0.0; dim]; window_size],
            values: vec![vec![0.0; dim]; window_size],
        }
    }

    /// Append a single decode token's K/V vector into the circular 128-token ring.
    pub fn push(&mut self, k: &[f32], v: &[f32]) -> usize {
        let pos = self.total_written;
        let slot = pos % self.window_size;
        self.keys[slot].clear();
        self.keys[slot].extend_from_slice(k);
        self.values[slot].clear();
        self.values[slot].extend_from_slice(v);
        self.positions[slot] = pos as i64;
        self.total_written += 1;
        slot
    }

    /// Return chronological `(position, key_slice, val_slice)` pairs currently retained.
    pub fn active_window(&self) -> Vec<(i64, &[f32], &[f32])> {
        let mut entries: Vec<(i64, &[f32], &[f32])> = self
            .positions
            .iter()
            .enumerate()
            .filter_map(|(slot, &pos)| {
                if pos >= 0 {
                    Some((pos, self.keys[slot].as_slice(), self.values[slot].as_slice()))
                } else {
                    None
                }
            })
            .collect();
        entries.sort_by_key(|e| e.0);
        entries
    }
}

/// Manages SWA KV slots for `L21-L39` while leaving `L0-L20` shared encoder KV untouched.
#[derive(Debug)]
pub struct IsolatedSwaSlotTable {
    topology: DS41Topology,
    max_depth: usize,
    slots: BTreeMap<(usize, usize), SwaRingSlot>,
    /// Track write count on `L0-L20` to assert zero mutation during core passes.
    encoder_frozen: bool,
    encoder_write_counts: BTreeMap<usize, usize>,
}

impl IsolatedSwaSlotTable {
    pub fn new(topology: DS41Topology, max_depth: usize, dim: usize) -> Result<Self, String> {
        topology.validate()?;
        if max_depth < 1 {
            return Err("max_depth must be >= 1".into());
        }
        let mut slots = BTreeMap::new();
        for layer in topology.prelude_start..=topology.prelude_end {
            slots.insert(
                (layer, 0),
                SwaRingSlot::new(layer, 0, topology.swa_window, dim),
            );
        }
        for layer in topology.core_start..=topology.core_end {
            for pass in 0..max_depth {
                slots.insert(
                    (layer, pass),
                    SwaRingSlot::new(layer, pass, topology.swa_window, dim),
                );
            }
        }
        for layer in topology.coda_start..=topology.coda_end {
            slots.insert(
                (layer, 0),
                SwaRingSlot::new(layer, 0, topology.swa_window, dim),
            );
        }
        let mut encoder_write_counts = BTreeMap::new();
        for layer in topology.encoder_start..=topology.encoder_end {
            encoder_write_counts.insert(layer, 0);
        }
        Ok(Self {
            topology,
            max_depth,
            slots,
            encoder_frozen: false,
            encoder_write_counts,
        })
    }

    pub fn freeze_encoder_kv(&mut self) {
        self.encoder_frozen = true;
    }

    pub fn unfreeze_encoder_kv(&mut self) {
        self.encoder_frozen = false;
    }

    pub fn record_encoder_write(&mut self, layer: usize, tokens: usize) -> Result<(), String> {
        if self.encoder_frozen {
            return Err(format!(
                "Invariant violation: L0-L20 encoder layer {layer} mutated during core loop"
            ));
        }
        if !self.topology.is_encoder(layer) {
            return Err(format!("Layer {layer} is not an L0-L20 encoder layer"));
        }
        *self.encoder_write_counts.entry(layer).or_insert(0) += tokens;
        Ok(())
    }

    pub fn slot_mut(&mut self, layer: usize, pass_idx: usize) -> Result<&mut SwaRingSlot, String> {
        if self.topology.is_encoder(layer) {
            return Err(format!(
                "Layer {layer} belongs to shared L0-L20 encoder, not SWA ring pool"
            ));
        }
        if !self.topology.is_core(layer) && pass_idx != 0 {
            return Err(format!(
                "Non-core layer {layer} only permits pass_idx=0, got {pass_idx}"
            ));
        }
        if pass_idx >= self.max_depth {
            return Err(format!(
                "pass_idx {pass_idx} >= max_depth {}",
                self.max_depth
            ));
        }
        self.slots
            .get_mut(&(layer, pass_idx))
            .ok_or_else(|| format!("Missing SWA slot for ({layer}, {pass_idx})"))
    }

    pub fn slot(&self, layer: usize, pass_idx: usize) -> Option<&SwaRingSlot> {
        self.slots.get(&(layer, pass_idx))
    }

    pub fn allocated_slot_count(&self) -> usize {
        self.slots.len()
    }

    /// Expected slot count: 3 prelude + 12 * max_depth core + 4 coda.
    pub fn expected_slot_count(&self) -> usize {
        let prelude = self.topology.prelude_end - self.topology.prelude_start + 1;
        let core = self.topology.core_layer_count() * self.max_depth;
        let coda = self.topology.coda_end - self.topology.coda_start + 1;
        prelude + core + coda
    }
}

/// Deterministic FNV-1a 128-bit digest used for zero-dependency prefix-cache key generation.
fn fnv1a_128(data: &[u8]) -> [u8; 16] {
    const OFFSET_BASIS: u128 = 0x6c62272e07bb014262b821756295c58d;
    const PRIME: u128 = 0x0000000001000000000000000000013b;
    let mut hash = OFFSET_BASIS;
    for &b in data {
        hash ^= b as u128;
        hash = hash.wrapping_mul(PRIME);
    }
    hash.to_le_bytes()
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum PrefixCacheScope {
    SharedEncoderL0L20,
    CoreSwaL24L35 {
        depth_t: usize,
        adapter_id: String,
        omega_bits: u32,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PrefixCacheBlockKey {
    pub scope: PrefixCacheScope,
    pub block_index: usize,
    pub digest: [u8; 16],
}

/// Prefix-cache key builder matching Helios host DRAM / GPU prefix cache semantics.
#[derive(Debug, Clone)]
pub struct PrefixCacheHasher {
    base_flare_revision: String,
}

impl PrefixCacheHasher {
    pub fn new(base_flare_revision: impl Into<String>) -> Self {
        Self {
            base_flare_revision: base_flare_revision.into(),
        }
    }

    /// `L0-L20` shared encoder block key: invariant to `depth_t` and `adapter_id`.
    pub fn encoder_block_key(&self, token_ids: &[u32], block_index: usize) -> PrefixCacheBlockKey {
        let mut buf = Vec::with_capacity(64 + token_ids.len() * 4);
        buf.extend_from_slice(b"flare:v1:encoder_l0_l20\0");
        buf.extend_from_slice(self.base_flare_revision.as_bytes());
        buf.push(0);
        buf.extend_from_slice(&(block_index as u32).to_le_bytes());
        for &tok in token_ids {
            buf.extend_from_slice(&tok.to_le_bytes());
        }
        PrefixCacheBlockKey {
            scope: PrefixCacheScope::SharedEncoderL0L20,
            block_index,
            digest: fnv1a_128(&buf),
        }
    }

    /// `L24-L35` core SWA block key: strictly namespaced by `(depth_t, adapter_id, omega)`.
    pub fn core_swa_block_key(
        &self,
        token_ids: &[u32],
        depth_t: usize,
        adapter_id: &str,
        loopcd_omega: f32,
        block_index: usize,
    ) -> PrefixCacheBlockKey {
        let eff_adapter = if depth_t == 1 { "stock" } else { adapter_id };
        let eff_omega = if depth_t == 1 { 0.0f32 } else { loopcd_omega };
        let omega_bits = eff_omega.to_bits();

        let mut buf = Vec::with_capacity(96 + token_ids.len() * 4);
        buf.extend_from_slice(b"flare:v1:core_swa_l24_l35\0");
        buf.extend_from_slice(self.base_flare_revision.as_bytes());
        buf.push(0);
        buf.extend_from_slice(&(depth_t as u32).to_le_bytes());
        buf.extend_from_slice(&(block_index as u32).to_le_bytes());
        buf.extend_from_slice(eff_adapter.as_bytes());
        buf.push(0);
        buf.extend_from_slice(&omega_bits.to_le_bytes());
        for &tok in token_ids {
            buf.extend_from_slice(&tok.to_le_bytes());
        }
        PrefixCacheBlockKey {
            scope: PrefixCacheScope::CoreSwaL24L35 {
                depth_t,
                adapter_id: eff_adapter.to_string(),
                omega_bits,
            },
            block_index,
            digest: fnv1a_128(&buf),
        }
    }
}
