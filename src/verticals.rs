//! Specialized vertical contracts: robotics `SE(3)` trajectory chunks, skeletal/blendshape
//! animation frames, cryptographic media provenance envelopes, zero-PHI 3D volumetric medical and
//! multi-lead biosignal tensors, multi-spectral geospatial tiles, combinatorial optimization specs,
//! and split-conformal prediction intervals.

use serde::{Deserialize, Serialize};

use crate::error::K3Error;
use crate::qoe::is_valid_sha256_hex;

/// Exact joint count per hand in [`SkeletalBlendshapeFrame`].
pub const HAND_JOINT_COUNT: usize = 21;

/// Exact ARKit-style facial blendshape channel count in [`SkeletalBlendshapeFrame`].
pub const BLENDSHAPE_CHANNEL_COUNT: usize = 52;

/// Maximum permitted tolerance for unit-quaternion norm validation (`|norm - 1.0|`).
pub const QUATERNION_NORM_TOLERANCE: f32 = 1e-3;

/// Validated `SE(3)` rigid-body pose (`translation_m`, unit `quaternion_xyzw`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Se3Pose {
    /// Cartesian translation `[x, y, z]` in meters.
    pub translation_m: [f32; 3],
    /// Unit quaternion `[x, y, z, w]`.
    pub quaternion_xyzw: [f32; 4],
}

impl Se3Pose {
    /// Validates finite translation and unit quaternion normalization.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] on non-finite components or denormalized quaternion.
    pub fn validate(&self) -> Result<(), K3Error> {
        if !self.translation_m.iter().all(|v| v.is_finite())
            || !self.quaternion_xyzw.iter().all(|v| v.is_finite())
        {
            return Err(vert_err("se3_pose", "pose contains non-finite component"));
        }
        let norm_sq: f32 = self.quaternion_xyzw.iter().map(|v| v * v).sum();
        let norm = norm_sq.sqrt();
        if (norm - 1.0).abs() > QUATERNION_NORM_TOLERANCE {
            return Err(vert_err(
                "se3_pose",
                format!(
                    "quaternion norm ({norm}) deviates from 1.0 beyond {QUATERNION_NORM_TOLERANCE}"
                ),
            ));
        }
        Ok(())
    }
}

/// Single step in a visuomotor [`Se3TrajectoryChunk`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Se3TrajectoryStep {
    /// End-effector `SE(3)` pose.
    pub pose: Se3Pose,
    /// Joint position targets in radians.
    pub joint_positions_rad: Vec<f32>,
    /// Normalized gripper actuation state in `[0.0, 1.0]`.
    pub gripper_state: f32,
}

/// Bounded `SE(3)` robotics action chunk executed at `30–100 Hz`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Se3TrajectoryChunk {
    /// Control loop frequency in Hertz (`30..=100`).
    pub control_rate_hz: u32,
    /// Lower joint angle limits in radians.
    pub joint_lower_limits_rad: Vec<f32>,
    /// Upper joint angle limits in radians.
    pub joint_upper_limits_rad: Vec<f32>,
    /// Ordered trajectory action steps.
    pub steps: Vec<Se3TrajectoryStep>,
}

impl Se3TrajectoryChunk {
    /// Validates control frequency, joint limit arrays, unit quaternions, and joint clamps.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if any invariant is violated.
    pub fn validate(&self) -> Result<(), K3Error> {
        if !(30..=100).contains(&self.control_rate_hz) {
            return Err(vert_err(
                "se3_trajectory",
                format!(
                    "control_rate_hz ({}) must be in 30..=100",
                    self.control_rate_hz
                ),
            ));
        }
        let dof = self.joint_lower_limits_rad.len();
        if dof == 0 || self.joint_upper_limits_rad.len() != dof || self.steps.is_empty() {
            return Err(vert_err(
                "se3_trajectory",
                "non-empty matching joint limits and at least one trajectory step required",
            ));
        }
        for (&lo, &hi) in self
            .joint_lower_limits_rad
            .iter()
            .zip(self.joint_upper_limits_rad.iter())
        {
            if !(lo.is_finite() && hi.is_finite() && lo <= hi) {
                return Err(vert_err("se3_trajectory", "invalid joint limit bounds"));
            }
        }
        for (idx, step) in self.steps.iter().enumerate() {
            step.pose.validate()?;
            if !(step.gripper_state.is_finite() && (0.0..=1.0).contains(&step.gripper_state)) {
                return Err(vert_err(
                    "se3_trajectory",
                    format!("step {idx} gripper_state outside [0.0, 1.0]"),
                ));
            }
            if step.joint_positions_rad.len() != dof {
                return Err(vert_err(
                    "se3_trajectory",
                    format!(
                        "step {idx} joint count {} != declared dof {dof}",
                        step.joint_positions_rad.len()
                    ),
                ));
            }
            for (j, (&q, (&lo, &hi))) in step
                .joint_positions_rad
                .iter()
                .zip(
                    self.joint_lower_limits_rad
                        .iter()
                        .zip(self.joint_upper_limits_rad.iter()),
                )
                .enumerate()
            {
                if !(q.is_finite() && q >= lo && q <= hi) {
                    return Err(vert_err(
                        "se3_trajectory",
                        format!("step {idx} joint {j} ({q}) outside [{lo}, {hi}]"),
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Skeletal pose, 21-joint hands, and 52-channel ARKit-style facial blendshape frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkeletalBlendshapeFrame {
    /// Zero-based animation frame index.
    pub frame_index: u32,
    /// Frame timestamp in milliseconds.
    pub timestamp_ms: u64,
    /// Body joint 3D positions in meters.
    pub body_pose_xyz: Vec<[f32; 3]>,
    /// Left hand 21-joint 3D positions (`len == 21`).
    pub left_hand_xyz: Vec<[f32; 3]>,
    /// Right hand 21-joint 3D positions (`len == 21`).
    pub right_hand_xyz: Vec<[f32; 3]>,
    /// 52-channel facial blendshape weights (`len == 52`, each in `[0.0, 1.0]`).
    pub facial_blendshapes: Vec<f32>,
}

impl SkeletalBlendshapeFrame {
    /// Validates exact joint/blendshape counts, finiteness, and `[0.0, 1.0]` blendshape bounds.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] on invalid array lengths or values.
    pub fn validate(&self) -> Result<(), K3Error> {
        if self.left_hand_xyz.len() != HAND_JOINT_COUNT
            || self.right_hand_xyz.len() != HAND_JOINT_COUNT
        {
            return Err(vert_err(
                "skeletal_blendshape",
                format!("both hands must contain exactly {HAND_JOINT_COUNT} joints"),
            ));
        }
        if self.facial_blendshapes.len() != BLENDSHAPE_CHANNEL_COUNT {
            return Err(vert_err(
                "skeletal_blendshape",
                format!(
                    "facial_blendshapes must contain exactly {BLENDSHAPE_CHANNEL_COUNT} channels"
                ),
            ));
        }
        for joint in self
            .body_pose_xyz
            .iter()
            .chain(self.left_hand_xyz.iter())
            .chain(self.right_hand_xyz.iter())
        {
            if !joint.iter().all(|v| v.is_finite()) {
                return Err(vert_err(
                    "skeletal_blendshape",
                    "joint coordinate contains non-finite value",
                ));
            }
        }
        for (i, &w) in self.facial_blendshapes.iter().enumerate() {
            if !(w.is_finite() && (0.0..=1.0).contains(&w)) {
                return Err(vert_err(
                    "skeletal_blendshape",
                    format!("blendshape[{i}]={w} must be finite in [0.0, 1.0]"),
                ));
            }
        }
        Ok(())
    }
}

/// Supported embedded media watermark algorithms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WatermarkScheme {
    /// `AudioSeal` localized audio watermarking.
    AudioSeal,
    /// Watermark Anything Model (WAM) image/video watermarking.
    Wam,
    /// Custom provenance watermarking scheme.
    Other,
}

/// Cryptographic C2PA manifest digest paired with embedded watermark verification payload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MediaProvenanceEnvelope {
    /// Full 64-character hexadecimal SHA-256 digest of the C2PA manifest store.
    pub c2pa_manifest_sha256: String,
    /// Watermarking scheme used to embed/verify `payload_bytes`.
    pub watermark_scheme: WatermarkScheme,
    /// Exact bit length of the embedded watermark payload.
    pub payload_bit_len: u32,
    /// Packed watermark payload bytes (`len == payload_bit_len.div_ceil(8)`).
    pub payload_bytes: Vec<u8>,
    /// Detector verification confidence in `[0.0, 1.0]`.
    pub verification_confidence: f32,
    /// Overall verification result.
    pub verified: bool,
}

impl MediaProvenanceEnvelope {
    /// Validates full SHA-256 digest length, packed watermark bit length, and confidence bounds.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] on truncated digests, length mismatch, or invalid confidence.
    pub fn validate(&self) -> Result<(), K3Error> {
        if !is_valid_sha256_hex(&self.c2pa_manifest_sha256) {
            return Err(vert_err(
                "media_provenance",
                "c2pa_manifest_sha256 must be a full 64-character hex SHA-256 digest",
            ));
        }
        let expected_bytes = (self.payload_bit_len as usize).div_ceil(8);
        if self.payload_bytes.len() != expected_bytes {
            return Err(vert_err(
                "media_provenance",
                format!(
                    "payload_bytes length {} does not match ceil({}/8)={expected_bytes}",
                    self.payload_bytes.len(),
                    self.payload_bit_len
                ),
            ));
        }
        if !(self.verification_confidence.is_finite()
            && (0.0..=1.0).contains(&self.verification_confidence))
        {
            return Err(vert_err(
                "media_provenance",
                format!(
                    "verification_confidence ({}) must be finite in [0.0, 1.0]",
                    self.verification_confidence
                ),
            ));
        }
        Ok(())
    }
}

/// Supported zero-PHI 16-bit medical volume encodings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VolumetricModality {
    /// 16-bit de-identified DICOM volume header.
    Dicom16,
    /// 16-bit de-identified `NIfTI` volume header.
    Nifti16,
}

/// Strictly zero-PHI 3D 16-bit volumetric medical tensor descriptor (contains no patient,
/// accession, institution, or free-text identifying metadata fields).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VolumetricMedicalTensor {
    /// Source volumetric encoding.
    pub modality: VolumetricModality,
    /// Volume dimensions `[x, y, z]` in voxels.
    pub dims_xyz: [u32; 3],
    /// Physical voxel spacing `[dx, dy, dz]` in millimeters.
    pub voxel_spacing_mm: [f32; 3],
    /// Bit depth per voxel (must equal `16`).
    pub bits_allocated: u32,
    /// Linear rescale slope.
    pub rescale_slope: f32,
    /// Linear rescale intercept.
    pub rescale_intercept: f32,
    /// Display intensity window center.
    pub window_center: f32,
    /// Display intensity window width (`> 0.0`).
    pub window_width: f32,
    /// SHA-256 hex digest of the raw voxel payload.
    pub payload_sha256: String,
}

impl VolumetricMedicalTensor {
    /// Validates zero-PHI numeric geometry, 16-bit depth, finite rescale/window, and SHA-256.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if validation fails.
    pub fn validate(&self) -> Result<(), K3Error> {
        if self.dims_xyz.contains(&0) {
            return Err(vert_err("volumetric_medical", "dims_xyz must be non-zero"));
        }
        if !self
            .voxel_spacing_mm
            .iter()
            .all(|v| v.is_finite() && *v > 0.0)
        {
            return Err(vert_err(
                "volumetric_medical",
                "voxel_spacing_mm values must be finite and > 0.0",
            ));
        }
        if self.bits_allocated != 16 {
            return Err(vert_err(
                "volumetric_medical",
                format!("bits_allocated must be 16, got {}", self.bits_allocated),
            ));
        }
        if !(self.rescale_slope.is_finite()
            && self.rescale_intercept.is_finite()
            && self.window_center.is_finite()
            && self.window_width.is_finite()
            && self.window_width > 0.0)
        {
            return Err(vert_err(
                "volumetric_medical",
                "rescale/window parameters must be finite with window_width > 0.0",
            ));
        }
        if !is_valid_sha256_hex(&self.payload_sha256) {
            return Err(vert_err(
                "volumetric_medical",
                "payload_sha256 must be a 64-character hex SHA-256 digest",
            ));
        }
        Ok(())
    }
}

/// Supported physiological biosignal modality categories.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BiosignalKind {
    /// Electrocardiogram.
    Ecg,
    /// Electroencephalogram.
    Eeg,
    /// Photoplethysmogram.
    Ppg,
    /// Electromyogram.
    Emg,
}

/// Strictly zero-PHI multi-lead physiological biosignal window frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiLeadBiosignalFrame {
    /// Biosignal sensor modality.
    pub kind: BiosignalKind,
    /// Number of synchronized leads/channels (`> 0`).
    pub lead_count: u32,
    /// Sampling frequency in Hertz (`> 0`).
    pub sample_rate_hz: u32,
    /// Samples per lead in this window (`> 0`).
    pub sample_count: u32,
    /// Physical unit scale factor (finite and `> 0.0`).
    pub unit_scale: f32,
    /// Planar `[lead_count, sample_count]` finite samples.
    pub samples: Vec<f32>,
}

impl MultiLeadBiosignalFrame {
    /// Validates geometry, checked product, positive scale, and finiteness.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if validation fails.
    pub fn validate(&self) -> Result<(), K3Error> {
        if self.lead_count == 0 || self.sample_rate_hz == 0 || self.sample_count == 0 {
            return Err(vert_err(
                "biosignal_frame",
                "lead_count, sample_rate_hz, and sample_count must be non-zero",
            ));
        }
        if !(self.unit_scale.is_finite() && self.unit_scale > 0.0) {
            return Err(vert_err(
                "biosignal_frame",
                "unit_scale must be finite and > 0.0",
            ));
        }
        let expected = (self.lead_count as usize)
            .checked_mul(self.sample_count as usize)
            .ok_or_else(|| vert_err("biosignal_frame", "sample count overflowed usize"))?;
        if self.samples.len() != expected {
            return Err(vert_err(
                "biosignal_frame",
                format!(
                    "samples length {} does not match {}x{} ({expected})",
                    self.samples.len(),
                    self.lead_count,
                    self.sample_count
                ),
            ));
        }
        if !self.samples.iter().all(|v| v.is_finite()) {
            return Err(vert_err(
                "biosignal_frame",
                "biosignal samples contain non-finite value",
            ));
        }
        Ok(())
    }
}

/// Multi-spectral geospatial `GeoTIFF` tile descriptor (`6..=13` spectral bands).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultispectralGeoTile {
    /// Coordinate Reference System EPSG identifier (`> 0`).
    pub epsg_code: u32,
    /// Spectral band count (`6..=13`).
    pub band_count: u32,
    /// Raster tile width in pixels (`> 0`).
    pub width_px: u32,
    /// Raster tile height in pixels (`> 0`).
    pub height_px: u32,
    /// 6-element GDAL affine geotransform `[c, a, b, f, d, e]`.
    pub geo_transform: [f64; 6],
    /// Minimum projected CRS bounding box corner `[min_x, min_y]`.
    pub bounds_min_xy: [f64; 2],
    /// Maximum projected CRS bounding box corner `[max_x, max_y]`.
    pub bounds_max_xy: [f64; 2],
    /// Optional finite nodata sentinel value.
    pub nodata_value: Option<f32>,
    /// Acquisition timestamp in Unix epoch seconds.
    pub acquisition_epoch_secs: u64,
}

impl MultispectralGeoTile {
    /// Validates EPSG code, `6..=13` band invariant, pixel dims, non-singular affine transform,
    /// and CRS bounding box ordering.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if validation fails.
    pub fn validate(&self) -> Result<(), K3Error> {
        if self.epsg_code == 0 {
            return Err(vert_err("geotile", "epsg_code must be non-zero"));
        }
        if !(6..=13).contains(&self.band_count) {
            return Err(vert_err(
                "geotile",
                format!("band_count ({}) must be in 6..=13", self.band_count),
            ));
        }
        if self.width_px == 0 || self.height_px == 0 {
            return Err(vert_err(
                "geotile",
                "tile pixel dimensions must be non-zero",
            ));
        }
        if !self.geo_transform.iter().all(|v| v.is_finite()) {
            return Err(vert_err(
                "geotile",
                "geo_transform contains non-finite value",
            ));
        }
        let det = self.geo_transform[1] * self.geo_transform[5]
            - self.geo_transform[2] * self.geo_transform[4];
        if !(det.is_finite() && det.abs() > 0.0) {
            return Err(vert_err(
                "geotile",
                "geo_transform must be invertible (non-zero determinant)",
            ));
        }
        for i in 0..2 {
            let lo = self.bounds_min_xy[i];
            let hi = self.bounds_max_xy[i];
            if !(lo.is_finite() && hi.is_finite() && lo < hi) {
                return Err(vert_err(
                    "geotile",
                    format!("invalid CRS bounds axis {i}: [{lo}, {hi}]"),
                ));
            }
        }
        if let Some(nd) = self.nodata_value
            && !nd.is_finite()
        {
            return Err(vert_err("geotile", "nodata_value must be finite"));
        }
        Ok(())
    }
}

/// Combinatorial optimization problem family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CombinatorialProblemKind {
    /// Vehicle Routing Problem (VRP).
    Vrp,
    /// 2D cutting/packing nesting optimization.
    Nesting2d,
    /// Precedence-constrained DAG scheduling.
    DagScheduling,
}

/// Bounded combinatorial optimization problem specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CombinatorialProblemSpec {
    /// Problem class.
    pub kind: CombinatorialProblemKind,
    /// Number of nodes, items, or tasks (`> 0`).
    pub node_count: u32,
    /// Number of edges or precedence constraints.
    pub edge_count: u32,
    /// Optional scalar capacity limit.
    pub capacity_limit: Option<u64>,
    /// Non-empty finite non-negative objective weights.
    pub objective_weights: Vec<f64>,
    /// Solver wall-clock budget in milliseconds (`> 0`).
    pub time_budget_ms: u32,
}

impl CombinatorialProblemSpec {
    /// Validates node count, non-empty finite non-negative weights, and time budget.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if validation fails.
    pub fn validate(&self) -> Result<(), K3Error> {
        if self.node_count == 0 || self.time_budget_ms == 0 {
            return Err(vert_err(
                "combinatorial_spec",
                "node_count and time_budget_ms must be non-zero",
            ));
        }
        if self.objective_weights.is_empty()
            || !self
                .objective_weights
                .iter()
                .all(|w| w.is_finite() && *w >= 0.0)
        {
            return Err(vert_err(
                "combinatorial_spec",
                "objective_weights must be non-empty, finite, and >= 0.0",
            ));
        }
        Ok(())
    }
}

/// Distribution-free `(1 - alpha)` split-conformal prediction interval.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ConformalPredictionInterval {
    /// Miscoverage level strictly in `(0.0, 1.0)`.
    pub alpha: f64,
    /// Lower prediction bound (`<= point_estimate`).
    pub lower: f64,
    /// Central point estimate (`lower <= point_estimate <= upper`).
    pub point_estimate: f64,
    /// Upper prediction bound (`>= point_estimate`).
    pub upper: f64,
    /// Number of calibration samples used to compute the quantile (`> 0`).
    pub calibration_sample_count: u32,
    /// Empirical nonconformity score quantile (`>= 0.0`).
    pub nonconformity_quantile: f64,
}

impl ConformalPredictionInterval {
    /// Validates `0.0 < alpha < 1.0`, `lower <= point_estimate <= upper`, and finite calibration metadata.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if any ordering or coverage invariant is violated.
    pub fn validate(&self) -> Result<(), K3Error> {
        if !(self.alpha.is_finite() && self.alpha > 0.0 && self.alpha < 1.0) {
            return Err(vert_err(
                "conformal_interval",
                format!(
                    "alpha ({}) must be finite and strictly in (0.0, 1.0)",
                    self.alpha
                ),
            ));
        }
        if !(self.lower.is_finite()
            && self.point_estimate.is_finite()
            && self.upper.is_finite()
            && self.lower <= self.point_estimate
            && self.point_estimate <= self.upper)
        {
            return Err(vert_err(
                "conformal_interval",
                format!(
                    "interval ordering violated: lower={}, point={}, upper={}",
                    self.lower, self.point_estimate, self.upper
                ),
            ));
        }
        if self.calibration_sample_count == 0
            || !(self.nonconformity_quantile.is_finite() && self.nonconformity_quantile >= 0.0)
        {
            return Err(vert_err(
                "conformal_interval",
                "calibration_sample_count must be > 0 and nonconformity_quantile finite >= 0.0",
            ));
        }
        Ok(())
    }

    /// Returns the nominal coverage level `1.0 - alpha`.
    #[must_use]
    pub const fn coverage_level(&self) -> f64 {
        1.0 - self.alpha
    }
}

fn vert_err(tensor_name: &str, reason: impl Into<String>) -> K3Error {
    K3Error::TensorBoundsError {
        tensor_name: tensor_name.to_owned(),
        offset: 0,
        byte_len: 0,
        buffer_len: 0,
        reason: reason.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHA: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    #[test]
    fn robotics_blendshape_and_provenance() {
        let chunk = Se3TrajectoryChunk {
            control_rate_hz: 50,
            joint_lower_limits_rad: vec![-1.5, -1.5],
            joint_upper_limits_rad: vec![1.5, 1.5],
            steps: vec![Se3TrajectoryStep {
                pose: Se3Pose {
                    translation_m: [0.1, 0.2, 0.3],
                    quaternion_xyzw: [0.0, 0.0, 0.0, 1.0],
                },
                joint_positions_rad: vec![0.0, 0.5],
                gripper_state: 0.75,
            }],
        };
        chunk.validate().expect("valid trajectory");

        let mut bad_quat = chunk.clone();
        bad_quat.steps[0].pose.quaternion_xyzw = [0.0, 0.0, 0.0, 2.0];
        assert!(bad_quat.validate().is_err());

        let mut bad_joint = chunk;
        bad_joint.steps[0].joint_positions_rad[1] = 2.0;
        assert!(bad_joint.validate().is_err());

        let frame = SkeletalBlendshapeFrame {
            frame_index: 1,
            timestamp_ms: 33,
            body_pose_xyz: vec![[0.0, 0.0, 0.0]; 17],
            left_hand_xyz: vec![[0.0, 0.0, 0.0]; HAND_JOINT_COUNT],
            right_hand_xyz: vec![[0.0, 0.0, 0.0]; HAND_JOINT_COUNT],
            facial_blendshapes: vec![0.5; BLENDSHAPE_CHANNEL_COUNT],
        };
        frame.validate().expect("valid frame");
        let mut bad_bs = frame;
        bad_bs.facial_blendshapes[0] = 1.2;
        assert!(bad_bs.validate().is_err());

        let prov = MediaProvenanceEnvelope {
            c2pa_manifest_sha256: SHA.to_owned(),
            watermark_scheme: WatermarkScheme::AudioSeal,
            payload_bit_len: 16,
            payload_bytes: vec![0xAB, 0xCD],
            verification_confidence: 0.98,
            verified: true,
        };
        prov.validate().expect("valid provenance");
        assert!(
            MediaProvenanceEnvelope {
                c2pa_manifest_sha256: "abcd".to_owned(),
                ..prov
            }
            .validate()
            .is_err()
        );
    }

    #[test]
    fn medical_biosignal_geotile_combinatorial_and_conformal() {
        let vol = VolumetricMedicalTensor {
            modality: VolumetricModality::Nifti16,
            dims_xyz: [64, 64, 32],
            voxel_spacing_mm: [1.0, 1.0, 2.0],
            bits_allocated: 16,
            rescale_slope: 1.0,
            rescale_intercept: -1024.0,
            window_center: 40.0,
            window_width: 400.0,
            payload_sha256: SHA.to_owned(),
        };
        vol.validate().expect("valid volume");
        assert!(
            VolumetricMedicalTensor {
                bits_allocated: 8,
                ..vol
            }
            .validate()
            .is_err()
        );

        let bio = MultiLeadBiosignalFrame {
            kind: BiosignalKind::Ecg,
            lead_count: 12,
            sample_rate_hz: 250,
            sample_count: 4,
            unit_scale: 0.001,
            samples: vec![0.0; 48],
        };
        bio.validate().expect("valid biosignal");

        let tile = MultispectralGeoTile {
            epsg_code: 32618,
            band_count: 10,
            width_px: 256,
            height_px: 256,
            geo_transform: [500_000.0, 10.0, 0.0, 4_500_000.0, 0.0, -10.0],
            bounds_min_xy: [500_000.0, 4_497_440.0],
            bounds_max_xy: [502_560.0, 4_500_000.0],
            nodata_value: Some(-9999.0),
            acquisition_epoch_secs: 1_700_000_000,
        };
        tile.validate().expect("valid geotile");
        assert!(
            MultispectralGeoTile {
                band_count: 4,
                ..tile.clone()
            }
            .validate()
            .is_err()
        );
        assert!(
            MultispectralGeoTile {
                band_count: 14,
                ..tile.clone()
            }
            .validate()
            .is_err()
        );
        assert!(
            MultispectralGeoTile {
                geo_transform: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                ..tile
            }
            .validate()
            .is_err()
        );

        let comb = CombinatorialProblemSpec {
            kind: CombinatorialProblemKind::Vrp,
            node_count: 16,
            edge_count: 32,
            capacity_limit: Some(100),
            objective_weights: vec![1.0, 0.25],
            time_budget_ms: 500,
        };
        comb.validate().expect("valid combinatorial");

        let ci = ConformalPredictionInterval {
            alpha: 0.1,
            lower: 1.0,
            point_estimate: 2.0,
            upper: 3.0,
            calibration_sample_count: 100,
            nonconformity_quantile: 0.9,
        };
        ci.validate().expect("valid conformal");
        assert!((ci.coverage_level() - 0.9).abs() < 1e-12);
        assert!(
            ConformalPredictionInterval { alpha: 1.0, ..ci }
                .validate()
                .is_err()
        );
        assert!(
            ConformalPredictionInterval {
                point_estimate: 4.0,
                ..ci
            }
            .validate()
            .is_err()
        );
    }
}
