//! Checksummed SSD cold prefix cache tier (ADR-014 Item 2).
//!
//! Persists evicted host-RAM KV / GDN prefix snapshots to a bounded,
//! SHA-256-verified on-disk directory so long multi-turn and agent prompts
//! survive RAM-LRU eviction, memory-pressure clears, and worker restarts with
//! bit-identical cached TTFT.
//!
//! Every file carries a fixed 72-byte header:
//! - `[0..4]`   magic `"BWPC"`
//! - `[4..8]`   format version `1u32` (LE)
//! - `[8..40]`  32-byte SHA-256 cache identity key (artifact + arch + kv + flags)
//! - `[40..72]` 32-byte SHA-256 digest of the payload `[72..]`
//!
//! Writes are atomic (`.tmp` + `sync_all` + rename). Reads verify the key hash
//! and full payload SHA-256 before returning any layer bytes; any corrupt or
//! tampered file is deleted and treated as a clean cache miss.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use bawley_manifest::error::{BawleyError, ErrorCode, Result};
use bawley_manifest::ids::sha256_hex;

/// Default bounded disk budget for the SSD prefix cache tier (2 GiB).
pub const DEFAULT_PREFIX_DISK_BYTES: usize = 2 * 1024 * 1024 * 1024;
/// Default maximum persisted prefix snapshots per model identity.
pub const DEFAULT_PREFIX_DISK_ENTRIES: usize = 64;

const MAGIC: &[u8; 4] = b"BWPC";
const FORMAT_VERSION: u32 = 1;
const HEADER_BYTES: usize = 4 + 4 + 32 + 32;
const MAX_TOKENS_PER_ENTRY: usize = 2 * 1024 * 1024;
const MAX_LAYERS_PER_ENTRY: usize = 4096;

/// Serialized host-side state of one transformer/hybrid layer at a prefix
/// boundary. Shared between the hot host-RAM LRU and the cold SSD tier.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum LayerHostSnapshot {
    Attention {
        saved_len: usize,
        k: Vec<u8>,
        v: Vec<u8>,
    },
    Mla {
        saved_len: usize,
        kv: Vec<u8>,
    },
    Gdn {
        state: Vec<u8>,
        hist: Vec<u8>,
    },
}

impl LayerHostSnapshot {
    pub(crate) fn bytes(&self) -> usize {
        match self {
            Self::Attention { k, v, .. } => k.len() + v.len(),
            Self::Mla { kv, .. } => kv.len(),
            Self::Gdn { state, hist } => state.len() + hist.len(),
        }
    }
}

/// Configuration for the bounded, checksummed SSD prefix cache tier.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefixDiskConfig {
    /// Root directory for persisted prefix cache subdirectories.
    pub dir: PathBuf,
    /// Stable model+runtime identity string (artifact digest, arch, kv precision,
    /// layer count, gemm profile); hashed with SHA-256 into the directory and
    /// every file header so incompatible snapshots can never be loaded.
    pub cache_key: String,
    /// Maximum total bytes across all `.bpc` files for this cache key (`0` disables).
    pub max_bytes: usize,
    /// Maximum number of `.bpc` files for this cache key (`0` disables).
    pub max_entries: usize,
}

#[derive(Clone, Debug)]
struct DiskIndexEntry {
    path: PathBuf,
    tokens: Vec<u32>,
    file_bytes: usize,
    last_used_nanos: u128,
}

/// Bounded, SHA-256-checksummed SSD cold prefix cache for one model identity.
pub(crate) struct PrefixDiskCache {
    dir: PathBuf,
    key_hash: [u8; 32],
    max_bytes: usize,
    max_entries: usize,
    entries: Vec<DiskIndexEntry>,
    total_bytes: usize,
    tick: u128,
}

impl PrefixDiskCache {
    pub(crate) fn open(cfg: PrefixDiskConfig) -> Self {
        let key_hex = sha256_hex(cfg.cache_key.as_bytes());
        let key_hash = hex_to_32(&key_hex);
        let subdir = cfg.dir.join(&key_hex[..16]);
        let mut cache = Self {
            dir: subdir,
            key_hash,
            max_bytes: cfg.max_bytes,
            max_entries: cfg.max_entries,
            entries: Vec::new(),
            total_bytes: 0,
            tick: now_nanos(),
        };
        if cache.max_bytes > 0 && cache.max_entries > 0 {
            cache.scan_existing();
            cache.evict_to_fit(0);
        }
        cache
    }

    pub(crate) fn stats(&self) -> (usize, usize) {
        (self.entries.len(), self.total_bytes)
    }

    pub(crate) fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Scan existing `.bpc` headers under `self.dir` without loading KV planes.
    /// Corrupt or mismatched-key files are ignored/pruned safely.
    fn scan_existing(&mut self) {
        let Ok(read_dir) = fs::read_dir(&self.dir) else {
            return;
        };
        for item in read_dir.flatten() {
            let path = item.path();
            if path.extension().and_then(|e| e.to_str()) != Some("bpc") {
                continue;
            }
            let Ok(meta) = item.metadata() else {
                continue;
            };
            if !meta.is_file() {
                continue;
            }
            let file_bytes = meta.len() as usize;
            let mtime = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            match read_header_and_tokens(&path, &self.key_hash) {
                Some(tokens) if !tokens.is_empty() => {
                    self.total_bytes = self.total_bytes.saturating_add(file_bytes);
                    self.entries.push(DiskIndexEntry {
                        path,
                        tokens,
                        file_bytes,
                        last_used_nanos: mtime,
                    });
                }
                _ => {
                    let _ = fs::remove_file(&path);
                }
            }
        }
    }

    fn evict_to_fit(&mut self, incoming: usize) {
        while !self.entries.is_empty()
            && (self.entries.len() > self.max_entries
                || (self.max_entries > 0 && incoming > 0 && self.entries.len() >= self.max_entries)
                || self.total_bytes.saturating_add(incoming) > self.max_bytes)
        {
            if let Some((idx, _)) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used_nanos)
            {
                let removed = self.entries.swap_remove(idx);
                self.total_bytes = self.total_bytes.saturating_sub(removed.file_bytes);
                let _ = fs::remove_file(&removed.path);
            } else {
                break;
            }
        }
    }

    /// Persist a snapshot atomically with a full payload SHA-256 checksum.
    /// Returns `Ok(true)` if written, `Ok(false)` if skipped (budget too small).
    pub(crate) fn put(&mut self, tokens: &[u32], layers: &[LayerHostSnapshot]) -> Result<bool> {
        if self.max_bytes == 0 || self.max_entries == 0 || tokens.is_empty() {
            return Ok(false);
        }
        let payload = encode_payload(tokens, layers);
        let file_bytes = HEADER_BYTES.saturating_add(payload.len());
        if file_bytes > self.max_bytes {
            return Ok(false);
        }
        fs::create_dir_all(&self.dir).map_err(BawleyError::from)?;

        // Supersede identical or strictly shorter prefixes of the same conversation.
        let mut i = 0;
        while i < self.entries.len() {
            if self.entries[i].tokens == tokens || tokens.starts_with(&self.entries[i].tokens) {
                let removed = self.entries.swap_remove(i);
                self.total_bytes = self.total_bytes.saturating_sub(removed.file_bytes);
                let _ = fs::remove_file(&removed.path);
            } else {
                i += 1;
            }
        }
        self.evict_to_fit(file_bytes);
        if self.entries.len() >= self.max_entries
            || self.total_bytes.saturating_add(file_bytes) > self.max_bytes
        {
            return Ok(false);
        }

        let payload_hex = sha256_hex(&payload);
        let payload_hash = hex_to_32(&payload_hex);
        let mut tok_bytes = Vec::with_capacity(tokens.len() * 4);
        for &t in tokens {
            tok_bytes.extend_from_slice(&t.to_le_bytes());
        }
        let entry_id = &sha256_hex(&tok_bytes)[..16];
        let final_path = self.dir.join(format!("{entry_id}.bpc"));
        let tmp_path = self.dir.join(format!("{entry_id}.bpc.tmp"));

        {
            let mut f = File::create(&tmp_path).map_err(BawleyError::from)?;
            f.write_all(MAGIC).map_err(BawleyError::from)?;
            f.write_all(&FORMAT_VERSION.to_le_bytes())
                .map_err(BawleyError::from)?;
            f.write_all(&self.key_hash).map_err(BawleyError::from)?;
            f.write_all(&payload_hash).map_err(BawleyError::from)?;
            f.write_all(&payload).map_err(BawleyError::from)?;
            f.sync_all().map_err(BawleyError::from)?;
        }
        fs::rename(&tmp_path, &final_path).map_err(BawleyError::from)?;

        self.tick = self.tick.max(now_nanos()) + 1;
        self.total_bytes = self.total_bytes.saturating_add(file_bytes);
        self.entries.push(DiskIndexEntry {
            path: final_path,
            tokens: tokens.to_vec(),
            file_bytes,
            last_used_nanos: self.tick,
        });
        Ok(true)
    }

    /// Find the deepest matching persisted prefix snapshot for `prompt`.
    pub(crate) fn find_best(&self, prompt: &[u32], has_gdn: bool) -> Option<(usize, usize)> {
        if prompt.len() < 2 {
            return None;
        }
        let mut best: Option<(usize, usize, u128)> = None;
        for (idx, e) in self.entries.iter().enumerate() {
            let match_len = if has_gdn {
                if prompt.len() > e.tokens.len() && prompt.starts_with(&e.tokens) {
                    e.tokens.len()
                } else {
                    0
                }
            } else {
                e.tokens
                    .iter()
                    .zip(prompt.iter())
                    .take_while(|(a, b)| a == b)
                    .count()
                    .min(prompt.len() - 1)
            };
            if match_len == 0 {
                continue;
            }
            let better = match best {
                None => true,
                Some((_, b_len, b_ts)) => {
                    match_len > b_len || (match_len == b_len && e.last_used_nanos > b_ts)
                }
            };
            if better {
                best = Some((idx, match_len, e.last_used_nanos));
            }
        }
        best.map(|(idx, len, _)| (idx, len))
    }

    /// Read and SHA-256-verify snapshot `idx` from disk. Corrupt or tampered
    /// files are deleted immediately and return `None` (fail closed to cold prefill).
    pub(crate) fn load_verified(
        &mut self,
        idx: usize,
    ) -> Option<(Vec<u32>, Vec<LayerHostSnapshot>)> {
        let entry = self.entries.get(idx)?.clone();
        let Ok(raw) = fs::read(&entry.path) else {
            self.remove_entry(idx);
            return None;
        };
        if raw.len() < HEADER_BYTES {
            self.remove_entry(idx);
            return None;
        }
        if &raw[0..4] != MAGIC {
            self.remove_entry(idx);
            return None;
        }
        let ver = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
        if ver != FORMAT_VERSION {
            self.remove_entry(idx);
            return None;
        }
        if raw[8..40] != self.key_hash {
            self.remove_entry(idx);
            return None;
        }
        let payload = &raw[HEADER_BYTES..];
        let actual_hash = hex_to_32(&sha256_hex(payload));
        if actual_hash != raw[40..72] {
            self.remove_entry(idx);
            return None;
        }
        match decode_payload(payload) {
            Ok((tokens, layers)) => {
                self.tick = self.tick.max(now_nanos()) + 1;
                if let Some(slot) = self.entries.get_mut(idx) {
                    slot.last_used_nanos = self.tick;
                }
                Some((tokens, layers))
            }
            Err(_) => {
                self.remove_entry(idx);
                None
            }
        }
    }

    fn remove_entry(&mut self, idx: usize) {
        if idx < self.entries.len() {
            let removed = self.entries.swap_remove(idx);
            self.total_bytes = self.total_bytes.saturating_sub(removed.file_bytes);
            let _ = fs::remove_file(&removed.path);
        }
    }

    /// Delete every persisted `.bpc` file for this cache identity.
    #[allow(dead_code)]
    pub(crate) fn clear(&mut self) -> usize {
        let n = self.entries.len();
        for e in self.entries.drain(..) {
            let _ = fs::remove_file(&e.path);
        }
        self.total_bytes = 0;
        n
    }
}

fn now_nanos() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

fn hex_to_32(hex: &str) -> [u8; 32] {
    let mut out = [0u8; 32];
    let bytes = hex.as_bytes();
    for i in 0..32 {
        if 2 * i + 1 < bytes.len() {
            if let Ok(s) = std::str::from_utf8(&bytes[2 * i..2 * i + 2]) {
                out[i] = u8::from_str_radix(s, 16).unwrap_or(0);
            }
        }
    }
    out
}

fn read_header_and_tokens(path: &Path, expected_key: &[u8; 32]) -> Option<Vec<u32>> {
    let mut f = File::open(path).ok()?;
    let mut hdr = [0u8; HEADER_BYTES + 8];
    f.read_exact(&mut hdr).ok()?;
    if &hdr[0..4] != MAGIC {
        return None;
    }
    let ver = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
    if ver != FORMAT_VERSION || &hdr[8..40] != expected_key {
        return None;
    }
    let tok_len = u64::from_le_bytes(hdr[72..80].try_into().ok()?) as usize;
    if tok_len == 0 || tok_len > MAX_TOKENS_PER_ENTRY {
        return None;
    }
    let mut raw_toks = vec![0u8; tok_len * 4];
    f.read_exact(&mut raw_toks).ok()?;
    let tokens = raw_toks
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Some(tokens)
}

fn encode_payload(tokens: &[u32], layers: &[LayerHostSnapshot]) -> Vec<u8> {
    let est = 16 + tokens.len() * 4 + layers.iter().map(|l| 32 + l.bytes()).sum::<usize>();
    let mut out = Vec::with_capacity(est);
    out.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
    for &t in tokens {
        out.extend_from_slice(&t.to_le_bytes());
    }
    out.extend_from_slice(&(layers.len() as u64).to_le_bytes());
    for layer in layers {
        match layer {
            LayerHostSnapshot::Attention { saved_len, k, v } => {
                out.push(0u8);
                out.extend_from_slice(&(*saved_len as u64).to_le_bytes());
                out.extend_from_slice(&(k.len() as u64).to_le_bytes());
                out.extend_from_slice(k);
                out.extend_from_slice(&(v.len() as u64).to_le_bytes());
                out.extend_from_slice(v);
            }
            LayerHostSnapshot::Mla { saved_len, kv } => {
                out.push(1u8);
                out.extend_from_slice(&(*saved_len as u64).to_le_bytes());
                out.extend_from_slice(&(kv.len() as u64).to_le_bytes());
                out.extend_from_slice(kv);
            }
            LayerHostSnapshot::Gdn { state, hist } => {
                out.push(2u8);
                out.extend_from_slice(&(state.len() as u64).to_le_bytes());
                out.extend_from_slice(state);
                out.extend_from_slice(&(hist.len() as u64).to_le_bytes());
                out.extend_from_slice(hist);
            }
        }
    }
    out
}

fn decode_payload(buf: &[u8]) -> Result<(Vec<u32>, Vec<LayerHostSnapshot>)> {
    let mut cur = 0usize;
    let bad = |msg: &str| BawleyError::new(ErrorCode::IntegrityFailure, msg.to_string());
    let read_u8 = |cur: &mut usize| -> Result<u8> {
        let v = *buf.get(*cur).ok_or_else(|| bad("truncated prefix cache"))?;
        *cur += 1;
        Ok(v)
    };
    let read_u64 = |cur: &mut usize| -> Result<u64> {
        let slice = buf
            .get(*cur..*cur + 8)
            .ok_or_else(|| bad("truncated prefix cache u64"))?;
        *cur += 8;
        Ok(u64::from_le_bytes(slice.try_into().unwrap()))
    };
    let read_bytes = |cur: &mut usize| -> Result<Vec<u8>> {
        let len = read_u64(cur)? as usize;
        let slice = buf
            .get(*cur..*cur + len)
            .ok_or_else(|| bad("truncated prefix cache bytes"))?;
        *cur += len;
        Ok(slice.to_vec())
    };

    let tok_len = read_u64(&mut cur)? as usize;
    if tok_len == 0 || tok_len > MAX_TOKENS_PER_ENTRY {
        return Err(bad("invalid prefix cache token count"));
    }
    let tok_bytes = buf
        .get(cur..cur + tok_len * 4)
        .ok_or_else(|| bad("truncated prefix cache tokens"))?;
    cur += tok_len * 4;
    let tokens: Vec<u32> = tok_bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let layer_count = read_u64(&mut cur)? as usize;
    if layer_count > MAX_LAYERS_PER_ENTRY {
        return Err(bad("invalid prefix cache layer count"));
    }
    let mut layers = Vec::with_capacity(layer_count);
    for _ in 0..layer_count {
        match read_u8(&mut cur)? {
            0 => {
                let saved_len = read_u64(&mut cur)? as usize;
                let k = read_bytes(&mut cur)?;
                let v = read_bytes(&mut cur)?;
                layers.push(LayerHostSnapshot::Attention { saved_len, k, v });
            }
            1 => {
                let saved_len = read_u64(&mut cur)? as usize;
                let kv = read_bytes(&mut cur)?;
                layers.push(LayerHostSnapshot::Mla { saved_len, kv });
            }
            2 => {
                let state = read_bytes(&mut cur)?;
                let hist = read_bytes(&mut cur)?;
                layers.push(LayerHostSnapshot::Gdn { state, hist });
            }
            _ => return Err(bad("unknown prefix cache layer tag")),
        }
    }
    if cur != buf.len() {
        return Err(bad("trailing bytes in prefix cache payload"));
    }
    Ok((tokens, layers))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_layers(seed: u8) -> Vec<LayerHostSnapshot> {
        vec![
            LayerHostSnapshot::Attention {
                saved_len: 4,
                k: vec![seed; 64],
                v: vec![seed.wrapping_add(1); 64],
            },
            LayerHostSnapshot::Mla {
                saved_len: 4,
                kv: vec![seed.wrapping_add(2); 48],
            },
            LayerHostSnapshot::Gdn {
                state: vec![seed.wrapping_add(3); 32],
                hist: vec![seed.wrapping_add(4); 16],
            },
        ]
    }

    #[test]
    fn disk_cache_roundtrip_reopen_tamper_and_eviction() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = PrefixDiskConfig {
            dir: dir.path().to_path_buf(),
            cache_key: "artifact-abc:qwen35:f16:2:f32op".into(),
            max_bytes: 16 * 1024,
            max_entries: 4,
        };
        let mut cache = PrefixDiskCache::open(cfg.clone());
        let toks = vec![10u32, 20, 30, 40];
        let layers = sample_layers(7);
        assert!(cache.put(&toks, &layers).unwrap());
        assert_eq!(cache.stats().0, 1);

        // Re-open in a fresh instance (simulates worker restart) and verify hit.
        let mut reopened = PrefixDiskCache::open(cfg.clone());
        assert_eq!(reopened.stats().0, 1);
        let (idx, matched) = reopened
            .find_best(&[10, 20, 30, 40, 50], true)
            .expect("exact prefix hit after restart");
        assert_eq!(matched, 4);
        let (loaded_toks, loaded_layers) = reopened.load_verified(idx).expect("verified load");
        assert_eq!(loaded_toks, toks);
        assert_eq!(loaded_layers, layers);

        // Different cache key never sees entries from another model/kv precision.
        let other = PrefixDiskCache::open(PrefixDiskConfig {
            cache_key: "artifact-abc:qwen35:q8_0:2:f32op".into(),
            ..cfg.clone()
        });
        assert_eq!(other.stats(), (0, 0));

        // Flip 1 byte in the persisted payload -> SHA-256 tamper check deletes it cleanly.
        let bpc_path = reopened.entries[0].path.clone();
        let mut bytes = fs::read(&bpc_path).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0x01;
        fs::write(&bpc_path, bytes).unwrap();
        assert!(reopened.load_verified(0).is_none());
        assert!(!bpc_path.exists(), "tampered file must be deleted");
        assert_eq!(reopened.stats(), (0, 0));

        // Bounded eviction honors max_entries.
        let mut bounded = PrefixDiskCache::open(PrefixDiskConfig {
            max_entries: 2,
            ..cfg
        });
        assert!(bounded.put(&[1, 2], &sample_layers(1)).unwrap());
        assert!(bounded.put(&[3, 4], &sample_layers(2)).unwrap());
        assert!(bounded.put(&[5, 6], &sample_layers(3)).unwrap());
        assert_eq!(bounded.stats().0, 2);
        assert!(bounded.find_best(&[1, 2, 99], false).is_none());
        assert!(bounded.find_best(&[5, 6, 99], false).is_some());
    }

    #[test]
    fn ssd_prefix_cache_tamper_truncation_and_eviction_soak() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = PrefixDiskConfig {
            dir: dir.path().to_path_buf(),
            cache_key: "soak-artifact:qwen35:f16:2:f16op".into(),
            max_bytes: 16 * 1024,
            max_entries: 6,
        };
        let mut cache = PrefixDiskCache::open(cfg.clone());
        for round in 0u32..32 {
            let toks = vec![round + 1, round + 2, round + 3, round + 4];
            let layers = sample_layers((round & 0xff) as u8);
            let _ = cache.put(&toks, &layers).unwrap();
            let (count, bytes) = cache.stats();
            assert!(count <= cfg.max_entries);
            assert!(bytes <= cfg.max_bytes);

            // Periodically simulate crash/truncation or bit-flip on an entry and reopen.
            if round % 5 == 0 && !cache.entries.is_empty() {
                let victim = cache.entries[0].path.clone();
                if round % 10 == 0 {
                    // Truncate to mid-header.
                    let _ = fs::write(&victim, [0x42u8; 20]);
                } else {
                    let mut raw = fs::read(&victim).unwrap();
                    if let Some(b) = raw.last_mut() {
                        *b ^= 0x80;
                    }
                    let _ = fs::write(&victim, raw);
                }
                // Reopen: truncated entry is skipped at scan time; tampered entry fails SHA-256 on load.
                cache = PrefixDiskCache::open(cfg.clone());
                let mut i = 0;
                while i < cache.entries.len() {
                    if cache.entries[i].path == victim {
                        assert!(cache.load_verified(i).is_none());
                        assert!(!victim.exists());
                        break;
                    }
                    i += 1;
                }
            }
        }
        // Final intact insert must survive reopen cleanly.
        let final_toks = vec![900, 901, 902, 903];
        let final_layers = sample_layers(99);
        assert!(cache.put(&final_toks, &final_layers).unwrap());
        let mut reopened = PrefixDiskCache::open(cfg);
        let (idx, matched) = reopened
            .find_best(&[900, 901, 902, 903, 904], true)
            .expect("final intact entry must load after soak");
        assert_eq!(matched, 4);
        assert_eq!(reopened.load_verified(idx).unwrap().1, final_layers);
    }
}
