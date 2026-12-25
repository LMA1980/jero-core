//! Unified zero-copy multi-shard checkpoint containers for split `GGUF` and sharded `SafeTensors`.
//!
//! Enables demand-paged `MAP_SHARED` access across multi-file checkpoints without concatenating
//! shard payloads in RAM.

use std::collections::{BTreeMap, BTreeSet};

use crate::error::K3Error;
use crate::gguf::{GgufFile, GgufValue, ModelMetadata};
use crate::safetensors::{ShardedSafeTensors, validate_shard_filename};
use crate::tensor::{ModelWeights, QuantType, TensorView};

/// Maximum permitted shard count in a single multi-file checkpoint container.
pub const MAX_MODEL_SHARDS: usize = 512;

/// Physical shard ownership metadata for a tensor inside a multi-shard container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardTensorLocation {
    /// Zero-based index of the owning shard in canonical shard order.
    pub shard_index: usize,
    /// Single-directory shard filename owning the tensor payload.
    pub shard_name: String,
    /// Absolute byte offset of the tensor payload inside the owning shard file.
    pub absolute_offset: usize,
    /// Encoded tensor payload size in bytes.
    pub byte_len: usize,
    /// Tensor storage quantization format.
    pub quant: QuantType,
}

/// Parses a split `GGUF` filename of the form `<stem>-<NNNNN>-of-<MMMMM>.gguf`.
///
/// Returns:
/// - `Ok(Some((stem, shard_no, shard_count)))` for valid 5-digit 1-indexed split filenames
///   satisfying `1 <= shard_no <= shard_count <= MAX_MODEL_SHARDS`.
/// - `Ok(None)` for ordinary non-split `.gguf` filenames that pass safe single-filename checks.
///
/// # Errors
/// Returns [`K3Error::TensorBoundsError`] on path traversal, control characters, empty names,
/// invalid split digits, zero indices, `shard_no > shard_count`, or `shard_count > MAX_MODEL_SHARDS`.
pub fn parse_split_gguf_filename(
    filename: &str,
) -> Result<Option<(String, usize, usize)>, K3Error> {
    validate_shard_filename("split_gguf", filename)?;
    let Some(base) = filename.strip_suffix(".gguf") else {
        return Ok(None);
    };
    let Some((prefix, count_str)) = base.rsplit_once("-of-") else {
        return Ok(None);
    };
    let Some((stem, idx_str)) = prefix.rsplit_once('-') else {
        return Ok(None);
    };

    if stem.is_empty()
        || idx_str.len() != 5
        || count_str.len() != 5
        || !idx_str.bytes().all(|b| b.is_ascii_digit())
        || !count_str.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(K3Error::TensorBoundsError {
            tensor_name: filename.to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: 0,
            reason: format!(
                "invalid split GGUF filename '{filename}': expected <stem>-<NNNNN>-of-<MMMMM>.gguf"
            ),
        });
    }

    let shard_no = idx_str
        .parse::<usize>()
        .map_err(|err| K3Error::TensorBoundsError {
            tensor_name: filename.to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: 0,
            reason: format!("invalid split GGUF shard index in '{filename}': {err}"),
        })?;
    let shard_count = count_str
        .parse::<usize>()
        .map_err(|err| K3Error::TensorBoundsError {
            tensor_name: filename.to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: 0,
            reason: format!("invalid split GGUF shard count in '{filename}': {err}"),
        })?;

    if shard_no == 0 || shard_count == 0 || shard_no > shard_count || shard_count > MAX_MODEL_SHARDS
    {
        return Err(K3Error::TensorBoundsError {
            tensor_name: filename.to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: 0,
            reason: format!(
                "invalid split GGUF bounds ({shard_no}/{shard_count}) in '{filename}'; expected 1 <= no <= count <= {MAX_MODEL_SHARDS}"
            ),
        });
    }

    Ok(Some((stem.to_owned(), shard_no, shard_count)))
}

/// Zero-copy [`ModelWeights`] container spanning `1..=MAX_MODEL_SHARDS` split `GGUF` shard buffers.
#[derive(Debug, Clone)]
pub struct SplitGguf<'a> {
    shards: Vec<(String, GgufFile<'a>)>,
    tensor_locations: BTreeMap<String, ShardTensorLocation>,
    metadata: ModelMetadata,
}

impl<'a> SplitGguf<'a> {
    /// Parses and validates a non-empty list of `(shard_name, shard_bytes)` `GGUF` v3 shards.
    ///
    /// Enforces safe single-directory shard filenames, non-duplicate shard names, contiguous
    /// `1..=N` numbering when split filenames or `split.no`/`split.count` metadata are present,
    /// non-duplicate tensor declarations across shards, consistent architecture across shards,
    /// and checked `usize` summation of `total_weight_bytes`.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] or [`K3Error::CapabilityMismatch`] on validation
    /// failure.
    pub fn from_shards(shard_buffers: &[(&str, &'a [u8])]) -> Result<Self, K3Error> {
        if shard_buffers.is_empty() || shard_buffers.len() > MAX_MODEL_SHARDS {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "split_gguf".to_owned(),
                offset: 0,
                byte_len: shard_buffers.len(),
                buffer_len: MAX_MODEL_SHARDS,
                reason: format!(
                    "split GGUF shard count {} must be in 1..={MAX_MODEL_SHARDS}",
                    shard_buffers.len()
                ),
            });
        }

        let mut tracker = SplitShardTracker::default();
        let mut parsed_entries = Vec::with_capacity(shard_buffers.len());

        for &(name, bytes) in shard_buffers {
            let split_info = parse_split_gguf_filename(name)?;
            if !tracker.seen_names.insert(name) {
                return Err(K3Error::TensorBoundsError {
                    tensor_name: name.to_owned(),
                    offset: 0,
                    byte_len: 0,
                    buffer_len: bytes.len(),
                    reason: format!("duplicate split GGUF shard filename '{name}'"),
                });
            }

            let gguf = GgufFile::parse(bytes)?;
            let meta_no = gguf
                .metadata_value("split.no")
                .and_then(GgufValue::as_usize);
            let meta_count = gguf
                .metadata_value("split.count")
                .and_then(GgufValue::as_usize);
            let resolved_idx = tracker.record(
                name,
                bytes.len(),
                split_info,
                meta_no,
                meta_count,
                shard_buffers.len(),
            )?;
            parsed_entries.push((resolved_idx, name.to_owned(), gguf));
        }

        tracker.finalize(&mut parsed_entries)?;
        merge_gguf_shards(parsed_entries)
    }

    /// Returns the merged [`ModelMetadata`] spanning all shards.
    #[must_use]
    pub const fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    /// Returns the model architecture identifier (from shard 0).
    #[must_use]
    pub fn architecture(&self) -> &str {
        self.metadata.architecture()
    }

    /// Returns the number of loaded `GGUF` shards.
    #[must_use]
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    /// Returns the physical shard ownership metadata for `name`, if present.
    #[must_use]
    pub fn tensor_location(&self, name: &str) -> Option<&ShardTensorLocation> {
        self.tensor_locations.get(name)
    }

    /// Returns all `(shard_name, &GgufFile)` entries in canonical shard order.
    #[must_use]
    pub fn shards(&self) -> &[(String, GgufFile<'a>)] {
        &self.shards
    }
}

impl ModelWeights for SplitGguf<'_> {
    fn tensor(&self, name: &str) -> Result<TensorView<'_>, K3Error> {
        let loc = self
            .tensor_locations
            .get(name)
            .ok_or_else(|| K3Error::TensorBoundsError {
                tensor_name: name.to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: 0,
                reason: format!("tensor '{name}' not found in split GGUF shard table"),
            })?;
        self.shards[loc.shard_index].1.tensor(name)
    }

    fn contains_tensor(&self, name: &str) -> bool {
        self.tensor_locations.contains_key(name)
    }

    fn tensor_count(&self) -> usize {
        self.tensor_locations.len()
    }

    fn total_weight_bytes(&self) -> usize {
        self.metadata.total_weight_bytes()
    }
}

/// Unified zero-copy [`ModelWeights`] container spanning either a sharded `SafeTensors` index or
/// a split `GGUF` v3 checkpoint.
#[derive(Debug, Clone)]
pub enum ShardedModelContainer<'a> {
    /// Multi-shard `SafeTensors` checkpoint described by `model.safetensors.index.json`.
    SafeTensors(ShardedSafeTensors<'a>),
    /// Split `GGUF` v3 checkpoint (`<stem>-NNNNN-of-MMMMM.gguf`).
    SplitGguf(Box<SplitGguf<'a>>),
}

#[derive(Default)]
struct SplitShardTracker<'a> {
    seen_names: BTreeSet<&'a str>,
    split_stem: Option<String>,
    expected_count: Option<usize>,
    seen_indices: BTreeSet<usize>,
    saw_split_marker: bool,
}

impl SplitShardTracker<'_> {
    fn record(
        &mut self,
        name: &str,
        buf_len: usize,
        split_info: Option<(String, usize, usize)>,
        meta_no: Option<usize>,
        meta_count: Option<usize>,
        total_shards: usize,
    ) -> Result<Option<usize>, K3Error> {
        let resolved_idx = match (split_info, meta_no, meta_count) {
            (Some((stem, fn_no, fn_cnt)), m_no, m_cnt) => {
                self.saw_split_marker = true;
                self.record_filename_split(name, buf_len, stem, fn_no, fn_cnt, m_no, m_cnt)?;
                Some(fn_no)
            }
            (None, Some(idx0), Some(cnt)) => {
                self.saw_split_marker = true;
                Some(self.record_meta_split(name, idx0, cnt)?)
            }
            (None, None, None) => None,
            (None, _, _) => {
                return Err(K3Error::TensorBoundsError {
                    tensor_name: name.to_owned(),
                    offset: 0,
                    byte_len: 0,
                    buffer_len: buf_len,
                    reason: format!("shard '{name}' specifies only one of split.no or split.count"),
                });
            }
        };
        if let Some(no) = resolved_idx
            && !self.seen_indices.insert(no)
        {
            return Err(K3Error::TensorBoundsError {
                tensor_name: name.to_owned(),
                offset: 0,
                byte_len: no,
                buffer_len: total_shards,
                reason: format!("duplicate split GGUF shard index {no} ('{name}')"),
            });
        }
        Ok(resolved_idx)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "validates filename stem/count against optional GGUF split.no/split.count metadata"
    )]
    fn record_filename_split(
        &mut self,
        name: &str,
        buf_len: usize,
        stem: String,
        fn_no: usize,
        fn_cnt: usize,
        m_no: Option<usize>,
        m_cnt: Option<usize>,
    ) -> Result<(), K3Error> {
        if let Some(cnt) = m_cnt
            && cnt != fn_cnt
        {
            return Err(K3Error::TensorBoundsError {
                tensor_name: name.to_owned(),
                offset: 0,
                byte_len: cnt,
                buffer_len: fn_cnt,
                reason: format!(
                    "shard '{name}' split.count ({cnt}) disagrees with filename count ({fn_cnt})"
                ),
            });
        }
        if let Some(idx0) = m_no
            && idx0.saturating_add(1) != fn_no
        {
            return Err(K3Error::TensorBoundsError {
                tensor_name: name.to_owned(),
                offset: 0,
                byte_len: idx0,
                buffer_len: fn_no,
                reason: format!(
                    "shard '{name}' split.no ({idx0}) disagrees with filename index ({fn_no})"
                ),
            });
        }
        if let Some(prev_stem) = &self.split_stem
            && prev_stem != &stem
        {
            return Err(K3Error::TensorBoundsError {
                tensor_name: name.to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: buf_len,
                reason: format!("inconsistent split GGUF stem '{stem}' (expected '{prev_stem}')"),
            });
        } else if self.split_stem.is_none() {
            self.split_stem = Some(stem);
        }
        self.check_expected_count(name, fn_cnt)
    }

    fn record_meta_split(&mut self, name: &str, idx0: usize, cnt: usize) -> Result<usize, K3Error> {
        let one_based = idx0.saturating_add(1);
        if cnt == 0 || one_based > cnt || cnt > MAX_MODEL_SHARDS {
            return Err(K3Error::TensorBoundsError {
                tensor_name: name.to_owned(),
                offset: 0,
                byte_len: idx0,
                buffer_len: cnt,
                reason: format!("invalid GGUF split metadata split.no={idx0}, split.count={cnt}"),
            });
        }
        self.check_expected_count(name, cnt)?;
        Ok(one_based)
    }

    fn check_expected_count(&mut self, name: &str, cnt: usize) -> Result<(), K3Error> {
        if let Some(prev_cnt) = self.expected_count
            && prev_cnt != cnt
        {
            return Err(K3Error::TensorBoundsError {
                tensor_name: name.to_owned(),
                offset: 0,
                byte_len: cnt,
                buffer_len: prev_cnt,
                reason: format!("inconsistent split GGUF shard count {cnt} (expected {prev_cnt})"),
            });
        }
        self.expected_count = Some(cnt);
        Ok(())
    }

    fn finalize(
        &self,
        parsed_entries: &mut [(Option<usize>, String, GgufFile<'_>)],
    ) -> Result<(), K3Error> {
        if !self.saw_split_marker {
            return Ok(());
        }
        let expected = self.expected_count.unwrap_or(parsed_entries.len());
        if self.seen_indices.len() != parsed_entries.len() || parsed_entries.len() != expected {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "split_gguf".to_owned(),
                offset: 0,
                byte_len: parsed_entries.len(),
                buffer_len: expected,
                reason: format!(
                    "incomplete split GGUF shard set: got {} shards, expected {expected}",
                    parsed_entries.len()
                ),
            });
        }
        for no in 1..=expected {
            if !self.seen_indices.contains(&no) {
                return Err(K3Error::TensorBoundsError {
                    tensor_name: "split_gguf".to_owned(),
                    offset: 0,
                    byte_len: no,
                    buffer_len: expected,
                    reason: format!("missing split GGUF shard index {no} of {expected}"),
                });
            }
        }
        parsed_entries.sort_by_key(|(idx, _, _)| idx.unwrap_or(0));
        Ok(())
    }
}

fn merge_gguf_shards(
    parsed_entries: Vec<(Option<usize>, String, GgufFile<'_>)>,
) -> Result<SplitGguf<'_>, K3Error> {
    let primary_arch = parsed_entries[0].2.architecture().to_owned();
    let mut shards = Vec::with_capacity(parsed_entries.len());
    let mut tensor_locations = BTreeMap::new();
    let mut merged_descriptors = Vec::new();
    let mut total_weight_bytes = 0_usize;

    for (shard_index, (_, shard_name, gguf)) in parsed_entries.into_iter().enumerate() {
        if gguf.architecture() != primary_arch {
            return Err(K3Error::CapabilityMismatch {
                architecture: gguf.architecture().to_owned(),
                reason: format!(
                    "split GGUF shard '{shard_name}' declares architecture '{}' (expected '{primary_arch}')",
                    gguf.architecture()
                ),
            });
        }
        for desc in gguf.metadata().tensors() {
            if tensor_locations.contains_key(desc.name()) {
                return Err(K3Error::TensorBoundsError {
                    tensor_name: desc.name().to_owned(),
                    offset: desc.absolute_offset(),
                    byte_len: desc.byte_len(),
                    buffer_len: gguf.as_bytes().len(),
                    reason: format!(
                        "duplicate tensor '{}' across split GGUF shards (re-declared in '{shard_name}')",
                        desc.name()
                    ),
                });
            }
            tensor_locations.insert(
                desc.name().to_owned(),
                ShardTensorLocation {
                    shard_index,
                    shard_name: shard_name.clone(),
                    absolute_offset: desc.absolute_offset(),
                    byte_len: desc.byte_len(),
                    quant: desc.quant(),
                },
            );
            merged_descriptors.push(desc.clone());
        }
        total_weight_bytes = total_weight_bytes
            .checked_add(gguf.total_weight_bytes())
            .ok_or_else(|| K3Error::TensorBoundsError {
                tensor_name: shard_name.clone(),
                offset: 0,
                byte_len: usize::MAX,
                buffer_len: 0,
                reason: "split GGUF total_weight_bytes overflowed usize".to_owned(),
            })?;
        shards.push((shard_name, gguf));
    }

    let metadata = shards[0]
        .1
        .metadata()
        .with_merged_tensors(merged_descriptors, total_weight_bytes);

    Ok(SplitGguf {
        shards,
        tensor_locations,
        metadata,
    })
}

impl ShardedModelContainer<'_> {
    /// Returns the number of loaded backing shards.
    #[must_use]
    pub fn shard_count(&self) -> usize {
        match self {
            Self::SafeTensors(st) => st.shard_count(),
            Self::SplitGguf(gguf) => gguf.shard_count(),
        }
    }

    /// Returns the resolved architecture identifier.
    #[must_use]
    pub fn architecture(&self) -> &str {
        match self {
            Self::SafeTensors(st) => st.architecture(),
            Self::SplitGguf(gguf) => gguf.architecture(),
        }
    }

    /// Returns the physical shard ownership metadata for `name`, if present.
    #[must_use]
    pub fn tensor_location(&self, name: &str) -> Option<ShardTensorLocation> {
        match self {
            Self::SafeTensors(st) => {
                let (shard_index, shard_name, desc) = st.tensor_shard_location(name)?;
                Some(ShardTensorLocation {
                    shard_index,
                    shard_name: shard_name.to_owned(),
                    absolute_offset: desc.absolute_offset(),
                    byte_len: desc.byte_len(),
                    quant: desc.quant(),
                })
            }
            Self::SplitGguf(gguf) => gguf.tensor_location(name).cloned(),
        }
    }
}

impl ModelWeights for ShardedModelContainer<'_> {
    fn tensor(&self, name: &str) -> Result<TensorView<'_>, K3Error> {
        match self {
            Self::SafeTensors(st) => st.tensor(name),
            Self::SplitGguf(gguf) => gguf.tensor(name),
        }
    }

    fn contains_tensor(&self, name: &str) -> bool {
        match self {
            Self::SafeTensors(st) => st.contains_tensor(name),
            Self::SplitGguf(gguf) => gguf.contains_tensor(name),
        }
    }

    fn tensor_count(&self) -> usize {
        match self {
            Self::SafeTensors(st) => st.tensor_count(),
            Self::SplitGguf(gguf) => gguf.tensor_count(),
        }
    }

    fn total_weight_bytes(&self) -> usize {
        match self {
            Self::SafeTensors(st) => st.total_weight_bytes(),
            Self::SplitGguf(gguf) => gguf.total_weight_bytes(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::GgufValue;
    use crate::gguf::test_helpers::create_synthetic_gguf_v3_with_kvs;
    use crate::safetensors::test_helpers::create_synthetic_safetensors;

    #[test]
    fn parse_split_gguf_filename_valid_and_invalid() {
        assert_eq!(
            parse_split_gguf_filename("llama-70b-00001-of-00004.gguf").unwrap(),
            Some(("llama-70b".to_owned(), 1, 4))
        );
        assert_eq!(parse_split_gguf_filename("single.gguf").unwrap(), None);

        for bad in [
            "../evil-00001-of-00002.gguf",
            "dir/shard-00001-of-00002.gguf",
            "shard-00000-of-00002.gguf",
            "shard-00003-of-00002.gguf",
            "shard-00001-of-00000.gguf",
            "shard-1-of-2.gguf",
            "-00001-of-00002.gguf",
            "shard-00001-of-00513.gguf",
        ] {
            assert!(
                matches!(
                    parse_split_gguf_filename(bad),
                    Err(K3Error::TensorBoundsError { .. })
                ),
                "expected rejection for '{bad}'"
            );
        }
    }

    #[test]
    fn split_gguf_zero_copy_routing_and_error_cases() {
        let s1 = create_synthetic_gguf_v3_with_kvs(
            "llama",
            2,
            &[
                ("split.no", GgufValue::Uint16(0)),
                ("split.count", GgufValue::Uint16(2)),
            ],
            &[("blk.0.attn_q.weight", QuantType::F32, &[4, 2])],
        );
        let s2 = create_synthetic_gguf_v3_with_kvs(
            "llama",
            2,
            &[
                ("split.no", GgufValue::Uint16(1)),
                ("split.count", GgufValue::Uint16(2)),
            ],
            &[("blk.1.ffn_down.weight", QuantType::NVFP4, &[16, 2])],
        );

        // Pass out of order to confirm canonical sort by shard index.
        let split = SplitGguf::from_shards(&[
            ("model-00002-of-00002.gguf", &s2),
            ("model-00001-of-00002.gguf", &s1),
        ])
        .expect("valid split gguf");
        assert_eq!(split.shard_count(), 2);
        assert_eq!(split.architecture(), "llama");
        assert_eq!(split.tensor_count(), 2);
        assert_eq!(split.total_weight_bytes(), 32 + 18);

        let container = ShardedModelContainer::SplitGguf(Box::new(split));
        let q = container.tensor("blk.0.attn_q.weight").unwrap();
        let f = container.tensor("blk.1.ffn_down.weight").unwrap();
        assert!(s1.as_ptr_range().contains(&q.as_bytes().as_ptr()));
        assert!(s2.as_ptr_range().contains(&f.as_bytes().as_ptr()));
        assert_eq!(f.quant(), QuantType::NVFP4);
        assert_eq!(
            container
                .tensor_location("blk.0.attn_q.weight")
                .unwrap()
                .shard_index,
            0
        );
        assert_eq!(
            container
                .tensor_location("blk.1.ffn_down.weight")
                .unwrap()
                .shard_index,
            1
        );

        // Reject missing shard
        assert!(SplitGguf::from_shards(&[("model-00001-of-00002.gguf", &s1)]).is_err());

        // Reject duplicate tensor across shards
        let s2_dup = create_synthetic_gguf_v3_with_kvs(
            "llama",
            2,
            &[
                ("split.no", GgufValue::Uint16(1)),
                ("split.count", GgufValue::Uint16(2)),
            ],
            &[("blk.0.attn_q.weight", QuantType::F32, &[4, 2])],
        );
        assert!(
            SplitGguf::from_shards(&[
                ("model-00001-of-00002.gguf", &s1),
                ("model-00002-of-00002.gguf", &s2_dup),
            ])
            .is_err()
        );

        // Reject mismatched architecture across shards
        let s2_arch = create_synthetic_gguf_v3_with_kvs(
            "qwen2",
            2,
            &[
                ("split.no", GgufValue::Uint16(1)),
                ("split.count", GgufValue::Uint16(2)),
            ],
            &[("blk.1.attn_q.weight", QuantType::F32, &[4, 2])],
        );
        assert!(matches!(
            SplitGguf::from_shards(&[
                ("model-00001-of-00002.gguf", &s1),
                ("model-00002-of-00002.gguf", &s2_arch),
            ]),
            Err(K3Error::CapabilityMismatch { .. })
        ));
    }

    #[test]
    fn sharded_model_container_safetensors_nvfp4_and_mxfp8() {
        let nv = [0x40_u8; 9];
        let mx = [127_u8; 33];
        let st1 = create_synthetic_safetensors(
            &[("model_type", "dory2")],
            &[("w.nvfp4", QuantType::NVFP4, &[16], &nv)],
        );
        let st2 = create_synthetic_safetensors(
            &[("model_type", "dory2")],
            &[("w.mxfp8", QuantType::MXFP8, &[32], &mx)],
        );
        let idx_json = r#"{"metadata":{"total_size":42},"weight_map":{"w.nvfp4":"model-00001-of-00002.safetensors","w.mxfp8":"model-00002-of-00002.safetensors"}}"#;
        let sharded = ShardedSafeTensors::from_bytes_by_name(
            idx_json.as_bytes(),
            &[
                ("model-00001-of-00002.safetensors", &st1),
                ("model-00002-of-00002.safetensors", &st2),
            ],
        )
        .expect("valid sharded safetensors");
        let container = ShardedModelContainer::SafeTensors(sharded);
        assert_eq!(container.shard_count(), 2);
        assert_eq!(container.architecture(), "dory2");
        assert_eq!(container.tensor_count(), 2);
        assert_eq!(container.total_weight_bytes(), 42);
        let loc1 = container.tensor_location("w.nvfp4").unwrap();
        let loc2 = container.tensor_location("w.mxfp8").unwrap();
        assert_eq!(loc1.shard_name, "model-00001-of-00002.safetensors");
        assert_eq!(loc1.quant, QuantType::NVFP4);
        assert_eq!(loc2.shard_name, "model-00002-of-00002.safetensors");
        assert_eq!(loc2.quant, QuantType::MXFP8);
        assert!(
            st1.as_ptr_range()
                .contains(&container.tensor("w.nvfp4").unwrap().as_bytes().as_ptr())
        );
        assert!(
            st2.as_ptr_range()
                .contains(&container.tensor("w.mxfp8").unwrap().as_bytes().as_ptr())
        );
    }
}
