//! Canonical model manifest and composite multi-component pipeline manifest descriptors.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::error::K3Error;

/// Maximum permitted serialized byte size of a [`PipelineManifest`] JSON document (`16 MiB`).
pub const MAX_PIPELINE_MANIFEST_BYTES: usize = 16 * 1024 * 1024;

/// Canonical metadata manifest describing a registered model build (US-18, ADR-035).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelManifest {
    /// Manifest schema format version (default 1).
    pub schema_version: u32,
    /// Model format: "gguf", "safetensors", etc.
    pub format: String,
    /// Architecture identifier (e.g., "synthetic", "qwen3", "llama", "mistral", "mixtral").
    pub architecture_id: String,
    /// Architecture recipe version (e.g., "1.0.0").
    pub recipe_version: String,
    /// Quantization format (e.g., `"Q4_K_M"`, `"Q4_0"`, `"Q8_0"`, `"F32"`).
    pub quantization: String,
    /// Context length trained into weights.
    pub context_length: u64,
    /// Optional license string.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub license: Option<String>,
    /// Optional provenance or download URL.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub origin: Option<String>,
    /// Cryptographic SHA-256 digest of underlying model weights blob.
    pub weight_digest: String,
    /// Size of weights blob in bytes.
    pub weight_size_bytes: u64,
    /// Manifest creation timestamp in epoch seconds.
    pub created_at: u64,
}

impl ModelManifest {
    /// Creates a new model manifest with default schema version 1.
    #[must_use]
    pub fn new(
        format: impl Into<String>,
        architecture_id: impl Into<String>,
        recipe_version: impl Into<String>,
        quantization: impl Into<String>,
        context_length: u64,
        weight_digest: impl Into<String>,
        weight_size_bytes: u64,
    ) -> Self {
        Self {
            schema_version: 1,
            format: format.into(),
            architecture_id: architecture_id.into(),
            recipe_version: recipe_version.into(),
            quantization: quantization.into(),
            context_length,
            license: None,
            origin: None,
            weight_digest: weight_digest.into(),
            weight_size_bytes,
            created_at: 0,
        }
    }

    /// Serializes this manifest to a canonical JSON string.
    ///
    /// # Errors
    /// Returns [`serde_json::Error`] if serialization fails.
    pub fn to_canonical_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

/// Functional role of a sub-model inside a composite [`PipelineManifest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComponentRole {
    /// Text conditioning encoder (e.g. T5, CLIP, `ModernBERT`).
    TextEncoder,
    /// Vision encoder or feature extractor.
    VisionEncoder,
    /// Audio encoder or acoustic front-end.
    AudioEncoder,
    /// Diffusion/flow transformer denoiser (`DiT`, `MMDiT`).
    Denoiser,
    /// Convolutional diffusion U-Net backbone.
    Unet,
    /// 2D variational autoencoder (image).
    Vae2d,
    /// 3D variational autoencoder (video/volumetric).
    Vae3d,
    /// Neural audio vocoder.
    Vocoder,
    /// Neural audio/RVQ codec.
    NeuralCodec,
    /// Cross-modal adapter or projection head.
    Projector,
    /// Reward, judge, or classifier head.
    Classifier,
    /// Tokenizer or front-end pre-processor.
    Tokenizer,
    /// Domain-specific pipeline component.
    Other,
}

/// Sub-model component node inside a [`PipelineManifest`] DAG.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PipelineComponent {
    /// Unique identifier within the parent pipeline.
    pub id: String,
    /// Semantic component role.
    pub role: ComponentRole,
    /// Component model manifest metadata.
    pub manifest: ModelManifest,
    /// Resident weight byte footprint.
    pub weight_bytes: usize,
    /// Scratch/activation working-set byte footprint.
    pub working_bytes: usize,
    /// KV cache or recurrent state byte footprint.
    pub kv_or_state_bytes: usize,
    /// Sequential execution stage index (`0`-based).
    pub stage_index: u32,
    /// Upstream component IDs that must finish before this component executes.
    #[serde(default)]
    pub depends_on: Vec<String>,
    /// Component IDs that must remain resident concurrently with this component.
    #[serde(default)]
    pub co_resident_with: Vec<String>,
}

impl PipelineComponent {
    /// Computes checked total memory bytes (`weight + working + kv_or_state`).
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] on `usize` overflow.
    pub fn total_bytes(&self) -> Result<usize, K3Error> {
        self.weight_bytes
            .checked_add(self.working_bytes)
            .and_then(|s| s.checked_add(self.kv_or_state_bytes))
            .ok_or_else(|| K3Error::TensorBoundsError {
                tensor_name: self.id.clone(),
                offset: 0,
                byte_len: usize::MAX,
                buffer_len: 0,
                reason: format!("component '{}' byte footprint overflowed usize", self.id),
            })
    }
}

/// Validated memory footprint and topological schedule for a [`PipelineManifest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PipelineFootprint {
    /// Checked sum of all components if kept simultaneously resident.
    pub co_resident_bytes: usize,
    /// Peak locked byte footprint across sequential stages (accounting for `co_resident_with`).
    pub peak_staged_bytes: usize,
    /// Active resident bytes per stage index.
    pub stage_bytes: BTreeMap<u32, usize>,
    /// Deterministic topological execution order of component IDs.
    pub execution_order: Vec<String>,
}

/// Composite multi-component pipeline manifest supporting staged and co-resident admission.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PipelineManifest {
    /// Pipeline manifest schema version (default `1`).
    pub schema_version: u32,
    /// Unique pipeline identifier.
    pub pipeline_id: String,
    /// Composite architecture identifier.
    pub architecture_id: String,
    /// Component nodes forming a validated DAG.
    pub components: Vec<PipelineComponent>,
    /// Creation timestamp in epoch seconds.
    pub created_at: u64,
}

impl PipelineManifest {
    /// Parses and validates a bounded JSON [`PipelineManifest`].
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if `json` exceeds [`MAX_PIPELINE_MANIFEST_BYTES`] or
    /// fails JSON decoding, or any validation error from [`Self::validate`].
    pub fn from_json_str(json: &str) -> Result<(Self, PipelineFootprint), K3Error> {
        if json.len() > MAX_PIPELINE_MANIFEST_BYTES {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "pipeline_manifest".to_owned(),
                offset: 0,
                byte_len: json.len(),
                buffer_len: MAX_PIPELINE_MANIFEST_BYTES,
                reason: format!(
                    "pipeline manifest size {} exceeds {MAX_PIPELINE_MANIFEST_BYTES} bytes",
                    json.len()
                ),
            });
        }
        let manifest: Self =
            serde_json::from_str(json).map_err(|err| K3Error::CapabilityMismatch {
                architecture: "pipeline".to_owned(),
                reason: format!("malformed PipelineManifest JSON: {err}"),
            })?;
        let footprint = manifest.validate()?;
        Ok((manifest, footprint))
    }

    /// Serializes this pipeline manifest to canonical pretty JSON.
    ///
    /// # Errors
    /// Returns [`serde_json::Error`] if serialization fails.
    pub fn to_canonical_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    /// Validates DAG acyclicity, component IDs, stage ordering, and checked memlock footprints.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on empty manifests, duplicate/dangling IDs, self
    /// edges, stage inversions, or dependency cycles, and [`K3Error::TensorBoundsError`] on
    /// checked `usize` arithmetic overflow.
    pub fn validate(&self) -> Result<PipelineFootprint, K3Error> {
        if self.pipeline_id.is_empty() || self.components.is_empty() {
            return Err(K3Error::CapabilityMismatch {
                architecture: self.architecture_id.clone(),
                reason: "pipeline_id and components must be non-empty".to_owned(),
            });
        }

        let mut by_id = BTreeMap::<&str, &PipelineComponent>::new();
        let mut component_bytes = BTreeMap::<&str, usize>::new();
        let mut co_resident_bytes = 0_usize;

        for comp in &self.components {
            if comp.id.is_empty() {
                return Err(K3Error::CapabilityMismatch {
                    architecture: self.architecture_id.clone(),
                    reason: "pipeline component id must not be empty".to_owned(),
                });
            }
            if by_id.insert(comp.id.as_str(), comp).is_some() {
                return Err(K3Error::CapabilityMismatch {
                    architecture: self.architecture_id.clone(),
                    reason: format!("duplicate pipeline component id '{}'", comp.id),
                });
            }
            let bytes = comp.total_bytes()?;
            component_bytes.insert(comp.id.as_str(), bytes);
            co_resident_bytes =
                co_resident_bytes
                    .checked_add(bytes)
                    .ok_or_else(|| K3Error::TensorBoundsError {
                        tensor_name: self.pipeline_id.clone(),
                        offset: 0,
                        byte_len: usize::MAX,
                        buffer_len: 0,
                        reason: "co-resident pipeline byte footprint overflowed usize".to_owned(),
                    })?;
        }

        let execution_order = self.topological_sort(&by_id)?;
        let mut stage_members = BTreeMap::<u32, BTreeSet<&str>>::new();
        for comp in &self.components {
            let set = stage_members.entry(comp.stage_index).or_default();
            set.insert(comp.id.as_str());
            for peer in &comp.co_resident_with {
                if peer == &comp.id {
                    continue;
                }
                if !by_id.contains_key(peer.as_str()) {
                    return Err(K3Error::CapabilityMismatch {
                        architecture: self.architecture_id.clone(),
                        reason: format!(
                            "component '{}' references dangling co_resident_with id '{peer}'",
                            comp.id
                        ),
                    });
                }
                set.insert(peer.as_str());
            }
        }

        let mut stage_bytes = BTreeMap::new();
        let mut peak_staged_bytes = 0_usize;
        for (stage, members) in stage_members {
            let mut sum = 0_usize;
            for id in members {
                let b = component_bytes[id];
                sum = sum
                    .checked_add(b)
                    .ok_or_else(|| K3Error::TensorBoundsError {
                        tensor_name: self.pipeline_id.clone(),
                        offset: 0,
                        byte_len: usize::MAX,
                        buffer_len: 0,
                        reason: format!("stage {stage} byte footprint overflowed usize"),
                    })?;
            }
            peak_staged_bytes = peak_staged_bytes.max(sum);
            stage_bytes.insert(stage, sum);
        }

        Ok(PipelineFootprint {
            co_resident_bytes,
            peak_staged_bytes,
            stage_bytes,
            execution_order,
        })
    }

    /// Validates the pipeline and verifies its required footprint fits within available RAM and
    /// `RLIMIT_MEMLOCK`.
    ///
    /// # Errors
    /// Returns [`K3Error::InsufficientLockableMemory`] if required bytes exceed capacity, or any
    /// validation error from [`Self::validate`].
    pub fn check_memlock_budget(
        &self,
        staged: bool,
        available_bytes: u64,
        rlimit_memlock_bytes: u64,
    ) -> Result<PipelineFootprint, K3Error> {
        let footprint = self.validate()?;
        let required = if staged {
            footprint.peak_staged_bytes
        } else {
            footprint.co_resident_bytes
        } as u64;
        if required > available_bytes || required > rlimit_memlock_bytes {
            return Err(K3Error::InsufficientLockableMemory {
                required_bytes: required,
                weight_bytes: required,
                kv_bytes: 0,
                available_bytes,
                rlimit_memlock_bytes,
            });
        }
        Ok(footprint)
    }

    fn topological_sort(
        &self,
        by_id: &BTreeMap<&str, &PipelineComponent>,
    ) -> Result<Vec<String>, K3Error> {
        let mut indegree = BTreeMap::<&str, usize>::new();
        let mut dependents = BTreeMap::<&str, Vec<&str>>::new();
        for &id in by_id.keys() {
            indegree.insert(id, 0);
            dependents.insert(id, Vec::new());
        }
        for comp in &self.components {
            let mut seen_deps = BTreeSet::new();
            for dep in &comp.depends_on {
                if dep == &comp.id {
                    return Err(K3Error::CapabilityMismatch {
                        architecture: self.architecture_id.clone(),
                        reason: format!("component '{}' cannot depend on itself", comp.id),
                    });
                }
                let Some(dep_comp) = by_id.get(dep.as_str()) else {
                    return Err(K3Error::CapabilityMismatch {
                        architecture: self.architecture_id.clone(),
                        reason: format!(
                            "component '{}' references dangling dependency '{dep}'",
                            comp.id
                        ),
                    });
                };
                if dep_comp.stage_index > comp.stage_index {
                    return Err(K3Error::CapabilityMismatch {
                        architecture: self.architecture_id.clone(),
                        reason: format!(
                            "component '{}' (stage {}) depends on later component '{dep}' (stage {})",
                            comp.id, comp.stage_index, dep_comp.stage_index
                        ),
                    });
                }
                if seen_deps.insert(dep.as_str()) {
                    dependents
                        .get_mut(dep.as_str())
                        .unwrap()
                        .push(comp.id.as_str());
                    *indegree.get_mut(comp.id.as_str()).unwrap() += 1;
                }
            }
        }

        let mut ready: BTreeSet<&str> = indegree
            .iter()
            .filter_map(|(&id, &deg)| (deg == 0).then_some(id))
            .collect();
        let mut order = Vec::with_capacity(self.components.len());
        while let Some(node) = ready.pop_first() {
            order.push(node.to_owned());
            if let Some(children) = dependents.get(node) {
                for &child in children {
                    let deg = indegree.get_mut(child).unwrap();
                    *deg -= 1;
                    if *deg == 0 {
                        ready.insert(child);
                    }
                }
            }
        }

        if order.len() != self.components.len() {
            return Err(K3Error::CapabilityMismatch {
                architecture: self.architecture_id.clone(),
                reason: "pipeline component dependency graph contains a cycle".to_owned(),
            });
        }
        Ok(order)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_manifest(arch: &str) -> ModelManifest {
        ModelManifest::new("safetensors", arch, "1.0.0", "F16", 64, "abc", 1024)
    }

    #[test]
    fn pipeline_manifest_staged_vs_coresident_and_cycle_detection() {
        let manifest = PipelineManifest {
            schema_version: 1,
            pipeline_id: "synth-t2i".to_owned(),
            architecture_id: "composite-t2i".to_owned(),
            components: vec![
                PipelineComponent {
                    id: "text_enc".to_owned(),
                    role: ComponentRole::TextEncoder,
                    manifest: sample_manifest("t5"),
                    weight_bytes: 200,
                    working_bytes: 50,
                    kv_or_state_bytes: 0,
                    stage_index: 0,
                    depends_on: vec![],
                    co_resident_with: vec![],
                },
                PipelineComponent {
                    id: "dit".to_owned(),
                    role: ComponentRole::Denoiser,
                    manifest: sample_manifest("dit"),
                    weight_bytes: 500,
                    working_bytes: 100,
                    kv_or_state_bytes: 0,
                    stage_index: 1,
                    depends_on: vec!["text_enc".to_owned()],
                    co_resident_with: vec![],
                },
                PipelineComponent {
                    id: "vae".to_owned(),
                    role: ComponentRole::Vae2d,
                    manifest: sample_manifest("vae"),
                    weight_bytes: 150,
                    working_bytes: 50,
                    kv_or_state_bytes: 0,
                    stage_index: 2,
                    depends_on: vec!["dit".to_owned()],
                    co_resident_with: vec![],
                },
            ],
            created_at: 1,
        };
        let fp = manifest.validate().expect("valid pipeline");
        assert_eq!(fp.co_resident_bytes, 1050);
        assert_eq!(fp.peak_staged_bytes, 600);
        assert_eq!(fp.execution_order, vec!["text_enc", "dit", "vae"]);
        assert!(manifest.check_memlock_budget(true, 700, 700).is_ok());
        assert!(matches!(
            manifest.check_memlock_budget(false, 700, 700),
            Err(K3Error::InsufficientLockableMemory { .. })
        ));

        let json = manifest.to_canonical_json().expect("serialize");
        let (_, round_trip_fp) = PipelineManifest::from_json_str(&json).expect("deserialize");
        assert_eq!(round_trip_fp, fp);

        // Cyclic graph rejected
        let mut cyclic = manifest.clone();
        cyclic.components[0].depends_on.push("vae".to_owned());
        assert!(cyclic.validate().is_err());

        // Dangling dependency rejected
        let mut dangling = manifest.clone();
        dangling.components[1].depends_on.push("missing".to_owned());
        assert!(dangling.validate().is_err());

        // Checked overflow rejected
        let mut overflow = manifest;
        overflow.components[0].weight_bytes = usize::MAX;
        assert!(matches!(
            overflow.validate(),
            Err(K3Error::TensorBoundsError { .. })
        ));
    }
}
