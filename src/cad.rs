//! Parametric CAD (`OpenSCAD` Customizer, immutable `vXX` revision lineage, ISO-10303-21
//! B-Rep/STEP topology), 3D-printability DFM reports, and PCB DRC finding contracts.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::error::K3Error;
use crate::qoe::is_valid_sha256_hex;

/// Maximum permitted identifier length for Customizer parameter and module names.
pub const MAX_CAD_IDENTIFIER_LEN: usize = 64;

/// Supported literal `OpenSCAD` Customizer parameter definitions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum CustomizerParamKind {
    /// Floating-point range parameter with strictly positive step.
    NumericRange {
        /// Minimum allowed value.
        min: f64,
        /// Maximum allowed value.
        max: f64,
        /// Step increment (`> 0.0`).
        step: f64,
        /// Default literal value (`min <= default <= max`).
        default: f64,
    },
    /// Signed integer range parameter with non-zero step.
    IntegerRange {
        /// Minimum allowed value.
        min: i32,
        /// Maximum allowed value.
        max: i32,
        /// Step increment (`> 0`).
        step: u32,
        /// Default literal value (`min <= default <= max`).
        default: i32,
    },
    /// Discrete string dropdown options.
    EnumDropdown {
        /// Non-empty unique literal option list.
        options: Vec<String>,
        /// Default literal value (must exist in `options`).
        default: String,
    },
    /// Boolean toggle literal.
    Boolean {
        /// Default boolean literal.
        default: bool,
    },
}

/// Single `OpenSCAD` Customizer parameter entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CustomizerParam {
    /// ASCII identifier (`[A-Za-z_][A-Za-z0-9_]*`, bounded by [`MAX_CAD_IDENTIFIER_LEN`]).
    pub name: String,
    /// Customizer section group name.
    pub group: String,
    /// Human-readable parameter description.
    pub description: String,
    /// Typed parameter domain and literal default.
    pub kind: CustomizerParamKind,
}

impl CustomizerParam {
    /// Validates identifier syntax and literal default domain constraints.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on invalid identifiers, non-finite floats, invalid
    /// ranges, non-positive steps, or defaults outside declared bounds.
    pub fn validate(&self) -> Result<(), K3Error> {
        if !is_valid_cad_identifier(&self.name) {
            return Err(cad_err(format!(
                "invalid Customizer parameter name '{}'",
                self.name
            )));
        }
        if self.group.len() > MAX_CAD_IDENTIFIER_LEN {
            return Err(cad_err(format!(
                "Customizer group '{}' exceeds {MAX_CAD_IDENTIFIER_LEN} bytes",
                self.group
            )));
        }
        match &self.kind {
            CustomizerParamKind::NumericRange {
                min,
                max,
                step,
                default,
            } => {
                if !(min.is_finite()
                    && max.is_finite()
                    && step.is_finite()
                    && default.is_finite()
                    && *min <= *max
                    && *step > 0.0
                    && *default >= *min
                    && *default <= *max)
                {
                    return Err(cad_err(format!(
                        "invalid numeric range for '{}' (min={min}, max={max}, step={step}, default={default})",
                        self.name
                    )));
                }
            }
            CustomizerParamKind::IntegerRange {
                min,
                max,
                step,
                default,
            } => {
                if *min > *max || *step == 0 || *default < *min || *default > *max {
                    return Err(cad_err(format!(
                        "invalid integer range for '{}' (min={min}, max={max}, step={step}, default={default})",
                        self.name
                    )));
                }
            }
            CustomizerParamKind::EnumDropdown { options, default } => {
                if options.is_empty() {
                    return Err(cad_err(format!(
                        "enum parameter '{}' must define at least one option",
                        self.name
                    )));
                }
                let mut seen = BTreeSet::new();
                for opt in options {
                    if opt.is_empty() || !seen.insert(opt.as_str()) {
                        return Err(cad_err(format!(
                            "empty or duplicate enum option '{opt}' in '{}'",
                            self.name
                        )));
                    }
                }
                if !seen.contains(default.as_str()) {
                    return Err(cad_err(format!(
                        "enum default '{default}' for '{}' is not listed in options",
                        self.name
                    )));
                }
            }
            CustomizerParamKind::Boolean { .. } => {}
        }
        Ok(())
    }
}

/// Complete `OpenSCAD` Customizer schema for a parametric CAD part.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpenScadCustomizerSpec {
    /// Schema format version (default `1`).
    pub schema_version: u32,
    /// Top-level module or part identifier.
    pub module_name: String,
    /// Ordered list of validated Customizer parameters.
    pub parameters: Vec<CustomizerParam>,
}

impl OpenScadCustomizerSpec {
    /// Validates module identifier, uniqueness, and all parameter definitions.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on invalid identifiers, duplicates, or invalid domains.
    pub fn validate(&self) -> Result<(), K3Error> {
        if !is_valid_cad_identifier(&self.module_name) {
            return Err(cad_err(format!(
                "invalid OpenSCAD module_name '{}'",
                self.module_name
            )));
        }
        let mut seen = BTreeSet::new();
        for param in &self.parameters {
            param.validate()?;
            if !seen.insert(param.name.as_str()) {
                return Err(cad_err(format!(
                    "duplicate Customizer parameter '{}'",
                    param.name
                )));
            }
        }
        Ok(())
    }
}

/// Immutable `vXX` revision provenance link binding CAD source and exported mesh digests.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CadRevisionLink {
    /// Immutable version tag formatted as `v` followed by at least two ASCII digits (e.g. `v01`).
    pub revision_id: String,
    /// Optional parent revision identifier for non-root revisions.
    pub parent_revision_id: Option<String>,
    /// SHA-256 hex digest of the CAD source file.
    pub source_sha256: String,
    /// SHA-256 hex digest of the parent CAD source file (must match `parent_revision_id` presence).
    pub parent_source_sha256: Option<String>,
    /// SHA-256 hex digest of the compiled mesh artifact (e.g. STL/3MF).
    pub mesh_sha256: String,
    /// Creation timestamp in Unix epoch seconds.
    pub created_epoch_secs: u64,
}

impl CadRevisionLink {
    /// Validates `vXX` syntax, parent pairing, self-reference prohibition, and SHA-256 digests.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if any provenance field is malformed.
    pub fn validate(&self) -> Result<(), K3Error> {
        parse_revision_number(&self.revision_id)?;
        if !is_valid_sha256_hex(&self.source_sha256) || !is_valid_sha256_hex(&self.mesh_sha256) {
            return Err(cad_err(format!(
                "revision '{}' requires 64-character hex source_sha256 and mesh_sha256",
                self.revision_id
            )));
        }
        match (&self.parent_revision_id, &self.parent_source_sha256) {
            (None, None) => Ok(()),
            (Some(parent_id), Some(parent_digest)) => {
                parse_revision_number(parent_id)?;
                if parent_id == &self.revision_id {
                    return Err(cad_err(format!(
                        "revision '{}' cannot reference itself as parent",
                        self.revision_id
                    )));
                }
                if !is_valid_sha256_hex(parent_digest) {
                    return Err(cad_err(format!(
                        "revision '{}' has invalid parent_source_sha256",
                        self.revision_id
                    )));
                }
                Ok(())
            }
            _ => Err(cad_err(format!(
                "revision '{}' must provide both parent_revision_id and parent_source_sha256, or neither",
                self.revision_id
            ))),
        }
    }

    /// Validates an ordered immutable lineage chain ensuring unique revision IDs, strictly
    /// increasing version numbers, and matching parent source SHA-256 digests.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if the chain is empty, duplicated, non-monotonic,
    /// or breaks parent digest integrity.
    pub fn validate_lineage_chain(chain: &[Self]) -> Result<(), K3Error> {
        if chain.is_empty() {
            return Err(cad_err("CAD revision lineage chain must not be empty"));
        }
        let mut by_id = std::collections::BTreeMap::<&str, &str>::new();
        let mut prev_num: Option<u32> = None;
        for link in chain {
            link.validate()?;
            let num = parse_revision_number(&link.revision_id)?;
            if let Some(prev) = prev_num
                && num <= prev
            {
                return Err(cad_err(format!(
                    "CAD revision lineage must strictly increase ({} after v{prev:02})",
                    link.revision_id
                )));
            }
            if by_id.contains_key(link.revision_id.as_str()) {
                return Err(cad_err(format!(
                    "duplicate immutable CAD revision '{}'",
                    link.revision_id
                )));
            }
            if let (Some(pid), Some(pdigest)) =
                (&link.parent_revision_id, &link.parent_source_sha256)
            {
                let Some(&recorded) = by_id.get(pid.as_str()) else {
                    return Err(cad_err(format!(
                        "parent revision '{pid}' not found earlier in lineage for '{}'",
                        link.revision_id
                    )));
                };
                if recorded != pdigest.as_str() {
                    return Err(cad_err(format!(
                        "parent_source_sha256 mismatch for '{}' referencing '{pid}'",
                        link.revision_id
                    )));
                }
            }
            by_id.insert(link.revision_id.as_str(), link.source_sha256.as_str());
            prev_num = Some(num);
        }
        Ok(())
    }
}

/// ISO-10303-21 B-Rep/STEP face-edge-vertex topology descriptor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrepStepTopologyDescriptor {
    /// Standard identifier (e.g. `"ISO-10303-21"`).
    pub standard: String,
    /// Number of B-Rep solids.
    pub solid_count: u32,
    /// Number of topological shells.
    pub shell_count: u32,
    /// Number of trimmed faces.
    pub face_count: u32,
    /// Number of topological edges.
    pub edge_count: u32,
    /// Number of topological vertices.
    pub vertex_count: u32,
    /// Whether all shells form closed solids.
    pub is_closed_shell: bool,
    /// Minimum axis-aligned bounding box corner in millimeters.
    pub bounding_box_min_mm: [f64; 3],
    /// Maximum axis-aligned bounding box corner in millimeters.
    pub bounding_box_max_mm: [f64; 3],
    /// SHA-256 hex digest of the STEP artifact.
    pub step_sha256: String,
}

impl BrepStepTopologyDescriptor {
    /// Validates STEP standard identifier, topological consistency, finite bbox, and SHA-256.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if any invariant fails.
    pub fn validate(&self) -> Result<(), K3Error> {
        if self.standard.is_empty() {
            return Err(cad_err("STEP standard identifier must not be empty"));
        }
        if !is_valid_sha256_hex(&self.step_sha256) {
            return Err(cad_err("step_sha256 must be a 64-character hex digest"));
        }
        if self.solid_count > 0 && self.face_count == 0 {
            return Err(cad_err("non-zero solid_count requires non-zero face_count"));
        }
        for i in 0..3 {
            let lo = self.bounding_box_min_mm[i];
            let hi = self.bounding_box_max_mm[i];
            if !(lo.is_finite() && hi.is_finite() && lo <= hi) {
                return Err(cad_err(format!(
                    "invalid STEP bounding box axis {i}: [{lo}, {hi}]"
                )));
            }
        }
        Ok(())
    }
}

/// Supported additive manufacturing material presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrintMaterial {
    /// Polylactic acid.
    Pla,
    /// Polyethylene terephthalate glycol.
    Petg,
    /// Acrylonitrile butadiene styrene.
    Abs,
    /// Acrylonitrile styrene acrylate.
    Asa,
    /// Thermoplastic polyurethane.
    Tpu,
    /// Photopolymer resin.
    Resin,
}

/// Articulated hinge or moving-joint interference check at a discrete angle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HingeAngleCheck {
    /// Articulation angle in degrees (typically `0`, `45`, or `90`; bounded to `0..=180`).
    pub angle_deg: u32,
    /// Solid intersection volume in cubic millimeters (`>= 0.0`).
    pub intersection_volume_mm3: f64,
    /// Minimum measured clearance between moving shells in millimeters (`>= 0.0`).
    pub min_clearance_mm: f64,
    /// Pass verdict consistent with zero intersection and positive clearance.
    pub passed: bool,
}

/// Volumetric difference between two immutable compiled mesh revisions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VolumetricStlDiff {
    /// Baseline immutable `vXX` revision ID.
    pub baseline_revision_id: String,
    /// Candidate immutable `vXX` revision ID.
    pub candidate_revision_id: String,
    /// Added material volume in cubic millimeters (`>= 0.0`).
    pub added_volume_mm3: f64,
    /// Removed material volume in cubic millimeters (`>= 0.0`).
    pub removed_volume_mm3: f64,
    /// Maximum symmetric Hausdorff distance in millimeters (`>= 0.0`).
    pub max_hausdorff_mm: f64,
}

/// Compiled-mesh 3D-printability Design-for-Manufacturing (DFM) report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrintabilityDfmReport {
    /// Target filament or resin material.
    pub material: PrintMaterial,
    /// Nozzle diameter in millimeters (`> 0.0`).
    pub nozzle_mm: f64,
    /// Layer height in millimeters (`> 0.0` and `<= nozzle_mm`).
    pub layer_height_mm: f64,
    /// Whether the compiled mesh is strictly 2-manifold and watertight.
    pub is_two_manifold: bool,
    /// Minimum measured wall thickness in millimeters (`>= 0.0`).
    pub min_wall_thickness_mm: f64,
    /// Minimum measured inter-part clearance in millimeters (`>= 0.0`).
    pub min_clearance_mm: f64,
    /// Fraction of downward-facing triangles exceeding a 45-degree overhang (`[0.0, 1.0]`).
    pub overhang_fraction_gt_45deg: f64,
    /// Hinge interference evaluations across unique angles (e.g. `0`, `45`, `90` degrees).
    pub hinge_checks: Vec<HingeAngleCheck>,
    /// Solid thread intersection volume in cubic millimeters (`>= 0.0`).
    pub thread_interference_mm3: f64,
    /// Optional volumetric STL diff against a baseline `vXX` revision.
    pub stl_diff: Option<VolumetricStlDiff>,
    /// Normalized or non-zero print orientation up-vector `[x, y, z]`.
    pub print_orientation: [f64; 3],
    /// SHA-256 hex digest of the evaluated mesh.
    pub mesh_sha256: String,
}

impl PrintabilityDfmReport {
    /// Validates structural well-formedness of all DFM metrics, volumes, and angle lists.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if any measurement is non-finite, negative, out of
    /// range, or contains invalid/duplicate hinge angles.
    pub fn validate(&self) -> Result<(), K3Error> {
        if !(self.nozzle_mm.is_finite() && self.nozzle_mm > 0.0) {
            return Err(dfm_err("nozzle_mm must be finite and > 0.0"));
        }
        if !(self.layer_height_mm.is_finite()
            && self.layer_height_mm > 0.0
            && self.layer_height_mm <= self.nozzle_mm)
        {
            return Err(dfm_err(
                "layer_height_mm must be finite in (0.0, nozzle_mm]",
            ));
        }
        if !(self.min_wall_thickness_mm.is_finite() && self.min_wall_thickness_mm >= 0.0) {
            return Err(dfm_err("min_wall_thickness_mm must be finite and >= 0.0"));
        }
        if !(self.min_clearance_mm.is_finite() && self.min_clearance_mm >= 0.0) {
            return Err(dfm_err("min_clearance_mm must be finite and >= 0.0"));
        }
        if !(self.overhang_fraction_gt_45deg.is_finite()
            && (0.0..=1.0).contains(&self.overhang_fraction_gt_45deg))
        {
            return Err(dfm_err(
                "overhang_fraction_gt_45deg must be finite in [0.0, 1.0]",
            ));
        }
        if !(self.thread_interference_mm3.is_finite() && self.thread_interference_mm3 >= 0.0) {
            return Err(dfm_err("thread_interference_mm3 must be finite and >= 0.0"));
        }
        if !is_valid_sha256_hex(&self.mesh_sha256) {
            return Err(dfm_err("mesh_sha256 must be a 64-character hex digest"));
        }
        let norm_sq: f64 = self.print_orientation.iter().map(|v| v * v).sum();
        if !(norm_sq.is_finite() && norm_sq > 0.0) {
            return Err(dfm_err(
                "print_orientation must be a finite non-zero vector",
            ));
        }

        let mut angles = BTreeSet::new();
        for check in &self.hinge_checks {
            if check.angle_deg > 180 || !angles.insert(check.angle_deg) {
                return Err(dfm_err(format!(
                    "invalid or duplicate hinge angle {} deg (must be unique in 0..=180)",
                    check.angle_deg
                )));
            }
            if !(check.intersection_volume_mm3.is_finite()
                && check.intersection_volume_mm3 >= 0.0
                && check.min_clearance_mm.is_finite()
                && check.min_clearance_mm >= 0.0)
            {
                return Err(dfm_err(format!(
                    "invalid hinge check metrics at {} deg",
                    check.angle_deg
                )));
            }
        }
        if !self.hinge_checks.is_empty() {
            for required in [0_u32, 45, 90] {
                if !angles.contains(&required) {
                    return Err(dfm_err(format!(
                        "non-empty hinge_checks must include {required}-deg evaluation"
                    )));
                }
            }
        }
        if let Some(diff) = &self.stl_diff {
            parse_revision_number(&diff.baseline_revision_id)?;
            parse_revision_number(&diff.candidate_revision_id)?;
            if !(diff.added_volume_mm3.is_finite()
                && diff.added_volume_mm3 >= 0.0
                && diff.removed_volume_mm3.is_finite()
                && diff.removed_volume_mm3 >= 0.0
                && diff.max_hausdorff_mm.is_finite()
                && diff.max_hausdorff_mm >= 0.0)
            {
                return Err(dfm_err(
                    "stl_diff volumes and Hausdorff distance must be finite and >= 0.0",
                ));
            }
        }
        Ok(())
    }

    /// Fails closed if the report schema is invalid or the part fails printability checks
    /// (non-manifold mesh, wall thinner than nozzle, hinge/thread interference).
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] on schema failure or printability violation.
    pub fn validate_printable(&self) -> Result<(), K3Error> {
        self.validate()?;
        if !self.is_two_manifold {
            return Err(dfm_err("mesh is not 2-manifold"));
        }
        if self.min_wall_thickness_mm < self.nozzle_mm {
            return Err(dfm_err(format!(
                "min_wall_thickness_mm ({}) is below nozzle_mm ({})",
                self.min_wall_thickness_mm, self.nozzle_mm
            )));
        }
        if self.thread_interference_mm3 > 0.0 {
            return Err(dfm_err(format!(
                "thread solid interference detected ({} mm^3)",
                self.thread_interference_mm3
            )));
        }
        for check in &self.hinge_checks {
            if !check.passed || check.intersection_volume_mm3 > 0.0 {
                return Err(dfm_err(format!(
                    "hinge check failed at {} deg (intersection={} mm^3)",
                    check.angle_deg, check.intersection_volume_mm3
                )));
            }
        }
        Ok(())
    }
}

/// Severity level for a [`PcbDrcFinding`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PcbDrcSeverity {
    /// Non-blocking rule warning.
    Warning,
    /// Rule violation requiring layout fix.
    Error,
    /// Fabrication-blocking fatal DRC violation.
    Fatal,
}

/// Printed circuit board Design Rule Check (DRC) finding record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PcbDrcFinding {
    /// DRC rule code (e.g. `"clearance"`, `"track_width"`, `"annular_ring"`).
    pub rule_code: String,
    /// Severity level.
    pub severity: PcbDrcSeverity,
    /// Board layer name (e.g. `"F.Cu"`, `"B.Cu"`).
    pub layer: String,
    /// Optional first net name involved in the violation.
    pub net_a: Option<String>,
    /// Optional second net name involved in the violation.
    pub net_b: Option<String>,
    /// Measured clearance or dimension in millimeters (`>= 0.0`).
    pub measured_mm: f64,
    /// Required rule minimum in millimeters (`>= 0.0`).
    pub required_mm: f64,
    /// Board coordinate `[x_mm, y_mm]`.
    pub position_mm: [f64; 2],
    /// Concise diagnostic message.
    pub message: String,
}

impl PcbDrcFinding {
    /// Validates non-empty rule/layer names and finite mm coordinates/measurements.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if validation fails.
    pub fn validate(&self) -> Result<(), K3Error> {
        if self.rule_code.is_empty() || self.layer.is_empty() {
            return Err(dfm_err("PCB DRC rule_code and layer must not be empty"));
        }
        if !(self.measured_mm.is_finite()
            && self.measured_mm >= 0.0
            && self.required_mm.is_finite()
            && self.required_mm >= 0.0
            && self.position_mm[0].is_finite()
            && self.position_mm[1].is_finite())
        {
            return Err(dfm_err(
                "PCB DRC measurements and coordinates must be finite",
            ));
        }
        Ok(())
    }
}

fn is_valid_cad_identifier(name: &str) -> bool {
    let bytes = name.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= MAX_CAD_IDENTIFIER_LEN
        && (bytes[0].is_ascii_alphabetic() || bytes[0] == b'_')
        && bytes
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || b == b'_')
}

fn parse_revision_number(rev: &str) -> Result<u32, K3Error> {
    let Some(digits) = rev.strip_prefix('v') else {
        return Err(cad_err(format!("revision '{rev}' must start with 'v'")));
    };
    if digits.len() < 2 || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Err(cad_err(format!(
            "revision '{rev}' must match immutable vXX digit format"
        )));
    }
    digits
        .parse::<u32>()
        .map_err(|_| cad_err(format!("revision '{rev}' overflows u32")))
}

fn cad_err(reason: impl Into<String>) -> K3Error {
    K3Error::CapabilityMismatch {
        architecture: "parametric_cad".to_owned(),
        reason: reason.into(),
    }
}

fn dfm_err(reason: impl Into<String>) -> K3Error {
    K3Error::TensorBoundsError {
        tensor_name: "printability_dfm".to_owned(),
        offset: 0,
        byte_len: 0,
        buffer_len: 0,
        reason: reason.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHA_A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const SHA_B: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

    #[test]
    fn customizer_lineage_and_step_validation() {
        let spec = OpenScadCustomizerSpec {
            schema_version: 1,
            module_name: "hinge_box".to_owned(),
            parameters: vec![
                CustomizerParam {
                    name: "wall_mm".to_owned(),
                    group: "Dimensions".to_owned(),
                    description: "Wall thickness".to_owned(),
                    kind: CustomizerParamKind::NumericRange {
                        min: 1.2,
                        max: 6.0,
                        step: 0.2,
                        default: 2.4,
                    },
                },
                CustomizerParam {
                    name: "profile".to_owned(),
                    group: "Print".to_owned(),
                    description: "Fit profile".to_owned(),
                    kind: CustomizerParamKind::EnumDropdown {
                        options: vec!["snug".to_owned(), "loose".to_owned()],
                        default: "snug".to_owned(),
                    },
                },
            ],
        };
        spec.validate().expect("valid customizer");
        let mut bad_spec = spec;
        bad_spec.parameters.push(bad_spec.parameters[0].clone());
        assert!(bad_spec.validate().is_err());

        let v01 = CadRevisionLink {
            revision_id: "v01".to_owned(),
            parent_revision_id: None,
            source_sha256: SHA_A.to_owned(),
            parent_source_sha256: None,
            mesh_sha256: SHA_B.to_owned(),
            created_epoch_secs: 100,
        };
        let v02 = CadRevisionLink {
            revision_id: "v02".to_owned(),
            parent_revision_id: Some("v01".to_owned()),
            source_sha256: SHA_B.to_owned(),
            parent_source_sha256: Some(SHA_A.to_owned()),
            mesh_sha256: SHA_A.to_owned(),
            created_epoch_secs: 200,
        };
        CadRevisionLink::validate_lineage_chain(&[v01.clone(), v02.clone()]).expect("valid chain");
        assert!(CadRevisionLink::validate_lineage_chain(&[v02, v01]).is_err());

        let step = BrepStepTopologyDescriptor {
            standard: "ISO-10303-21".to_owned(),
            solid_count: 1,
            shell_count: 1,
            face_count: 6,
            edge_count: 12,
            vertex_count: 8,
            is_closed_shell: true,
            bounding_box_min_mm: [0.0, 0.0, 0.0],
            bounding_box_max_mm: [10.0, 20.0, 30.0],
            step_sha256: SHA_A.to_owned(),
        };
        step.validate().expect("valid step");
        assert!(
            BrepStepTopologyDescriptor {
                bounding_box_min_mm: [15.0, 0.0, 0.0],
                ..step
            }
            .validate()
            .is_err()
        );
    }

    #[test]
    fn dfm_report_and_pcb_drc_validation() {
        let report = PrintabilityDfmReport {
            material: PrintMaterial::Petg,
            nozzle_mm: 0.4,
            layer_height_mm: 0.2,
            is_two_manifold: true,
            min_wall_thickness_mm: 1.6,
            min_clearance_mm: 0.25,
            overhang_fraction_gt_45deg: 0.08,
            hinge_checks: vec![
                HingeAngleCheck {
                    angle_deg: 0,
                    intersection_volume_mm3: 0.0,
                    min_clearance_mm: 0.25,
                    passed: true,
                },
                HingeAngleCheck {
                    angle_deg: 45,
                    intersection_volume_mm3: 0.0,
                    min_clearance_mm: 0.24,
                    passed: true,
                },
                HingeAngleCheck {
                    angle_deg: 90,
                    intersection_volume_mm3: 0.0,
                    min_clearance_mm: 0.26,
                    passed: true,
                },
            ],
            thread_interference_mm3: 0.0,
            stl_diff: Some(VolumetricStlDiff {
                baseline_revision_id: "v01".to_owned(),
                candidate_revision_id: "v02".to_owned(),
                added_volume_mm3: 120.5,
                removed_volume_mm3: 45.2,
                max_hausdorff_mm: 0.35,
            }),
            print_orientation: [0.0, 0.0, 1.0],
            mesh_sha256: SHA_A.to_owned(),
        };
        report.validate_printable().expect("printable");

        // Non-manifold rejected
        assert!(
            PrintabilityDfmReport {
                is_two_manifold: false,
                ..report.clone()
            }
            .validate_printable()
            .is_err()
        );

        // Intersecting hinge rejected
        let mut intersecting = report.clone();
        intersecting.hinge_checks[1].intersection_volume_mm3 = 1.5;
        assert!(intersecting.validate_printable().is_err());

        // Missing 90-deg angle rejected
        let mut missing_angle = report;
        missing_angle.hinge_checks.pop();
        assert!(missing_angle.validate().is_err());

        let drc = PcbDrcFinding {
            rule_code: "clearance".to_owned(),
            severity: PcbDrcSeverity::Error,
            layer: "F.Cu".to_owned(),
            net_a: Some("GND".to_owned()),
            net_b: Some("VCC".to_owned()),
            measured_mm: 0.12,
            required_mm: 0.20,
            position_mm: [12.5, 8.0],
            message: "Trace clearance below minimum".to_owned(),
        };
        drc.validate().expect("valid drc");
    }
}
