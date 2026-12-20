//! Perceptual Quality-of-Experience (`QoE`) scoring contracts, human-preference reward descriptors,
//! spoiler-bounded session horizons, UI accessibility audit findings, and cursor-anchored edit
//! patch descriptors.

use serde::{Deserialize, Serialize};

use crate::error::K3Error;

/// Maximum permitted byte length of a [`NextEditPatch::replacement`] payload (`1 MiB`).
pub const MAX_NEXT_EDIT_PATCH_BYTES: usize = 1024 * 1024;

/// Optimization direction for a perceptual quality metric.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetricDirection {
    /// Higher raw values indicate better perceptual quality.
    HigherIsBetter,
    /// Lower raw values indicate better perceptual quality (e.g. distance/error metrics).
    LowerIsBetter,
}

/// Supported visual, audio, and narrative/preference perceptual judges.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PerceptualMetricKind {
    /// Learned Perceptual Image Patch Similarity (lower is better).
    Lpips,
    /// Deep Image Structure and Texture Similarity (lower is better).
    Dists,
    /// Video Multi-method Assessment Fusion (higher is better).
    Vmaf,
    /// Human Preference Score v2 for visual generation (higher is better).
    HpsV2,
    /// `ImageReward` text-to-image alignment/preference score (higher is better).
    ImageReward,
    /// `UTMOSv2` speech naturalness mean opinion score predictor (higher is better).
    UtmosV2,
    /// DNSMOS speech denoising quality score (higher is better).
    DnsMos,
    /// Audiobox Aesthetics multi-axis audio quality score (higher is better).
    AudioboxAesthetics,
    /// Fréchet Audio Distance (lower is better).
    Fad,
    /// `ArmoRM` multi-objective human-preference reward score (higher is better).
    ArmoRm,
}

impl PerceptualMetricKind {
    /// Returns the canonical snake-case identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lpips => "lpips",
            Self::Dists => "dists",
            Self::Vmaf => "vmaf",
            Self::HpsV2 => "hps_v2",
            Self::ImageReward => "image_reward",
            Self::UtmosV2 => "utmos_v2",
            Self::DnsMos => "dns_mos",
            Self::AudioboxAesthetics => "audiobox_aesthetics",
            Self::Fad => "fad",
            Self::ArmoRm => "armo_rm",
        }
    }

    /// Returns `true` when higher raw metric values indicate better quality.
    #[must_use]
    pub const fn higher_is_better(self) -> bool {
        !matches!(self, Self::Lpips | Self::Dists | Self::Fad)
    }

    /// Returns the canonical [`MetricDirection`] for this metric.
    #[must_use]
    pub const fn direction(self) -> MetricDirection {
        if self.higher_is_better() {
            MetricDirection::HigherIsBetter
        } else {
            MetricDirection::LowerIsBetter
        }
    }
}

/// Validates a lowercase/uppercase 64-character hexadecimal SHA-256 digest string.
#[must_use]
pub fn is_valid_sha256_hex(digest: &str) -> bool {
    digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Single calibrated perceptual or human-preference score entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibratedPreferenceScore {
    /// Quality axis label (e.g. `"sharpness"`, `"naturalness"`, `"coherence"`).
    pub axis: String,
    /// Judge metric family producing this score.
    pub metric: PerceptualMetricKind,
    /// Optimization direction matching `metric.direction()`.
    pub direction: MetricDirection,
    /// Metric-native finite raw score.
    pub raw_value: f32,
    /// Calibrated normalized score strictly in `[0.0, 1.0]` where `1.0` is best.
    pub calibrated_score: f32,
    /// SHA-256 hex digest of the judge model artifact.
    pub model_digest: String,
}

impl CalibratedPreferenceScore {
    /// Validates finiteness, `[0.0, 1.0]` calibration bounds, direction consistency, and digest.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if any invariant is violated.
    pub fn validate(&self) -> Result<(), K3Error> {
        if self.axis.is_empty() {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "qoe_score".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: 0,
                reason: "axis name must not be empty".to_owned(),
            });
        }
        if self.direction != self.metric.direction() {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "qoe_score".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: 0,
                reason: format!(
                    "direction {:?} does not match canonical direction {:?} for {}",
                    self.direction,
                    self.metric.direction(),
                    self.metric.as_str()
                ),
            });
        }
        if !self.raw_value.is_finite() {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "qoe_score".to_owned(),
                offset: 0,
                byte_len: 4,
                buffer_len: 4,
                reason: format!("non-finite raw_value ({})", self.raw_value),
            });
        }
        if !(self.calibrated_score.is_finite() && (0.0..=1.0).contains(&self.calibrated_score)) {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "qoe_score".to_owned(),
                offset: 0,
                byte_len: 4,
                buffer_len: 4,
                reason: format!(
                    "calibrated_score ({}) must be finite in [0.0, 1.0]",
                    self.calibrated_score
                ),
            });
        }
        if !is_valid_sha256_hex(&self.model_digest) {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "qoe_score".to_owned(),
                offset: 0,
                byte_len: self.model_digest.len(),
                buffer_len: 64,
                reason: "model_digest must be a 64-character hexadecimal SHA-256 string".to_owned(),
            });
        }
        Ok(())
    }
}

/// Multi-axis perceptual Quality-of-Experience scorecard.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QoeScorecard {
    /// Logical subject or artifact identifier being evaluated.
    pub subject_id: String,
    /// Per-axis calibrated scores.
    pub scores: Vec<CalibratedPreferenceScore>,
    /// Aggregate normalized score in `[0.0, 1.0]`.
    pub aggregate_score: f32,
    /// Minimum required aggregate score in `[0.0, 1.0]`.
    pub threshold: f32,
    /// Explicit calibration schema version identifier.
    pub calibration_version: String,
    /// Pass/fail gate verdict matching `aggregate_score >= threshold`.
    pub passed: bool,
}

impl QoeScorecard {
    /// Validates every entry, `[0.0, 1.0]` aggregate bounds, and verdict consistency.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if validation fails.
    pub fn validate(&self) -> Result<(), K3Error> {
        if self.subject_id.is_empty() || self.calibration_version.is_empty() {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "qoe_scorecard".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: 0,
                reason: "subject_id and calibration_version must not be empty".to_owned(),
            });
        }
        if self.scores.is_empty() {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "qoe_scorecard".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: 0,
                reason: "qoe_scorecard must contain at least one score entry".to_owned(),
            });
        }
        for score in &self.scores {
            score.validate()?;
        }
        if !(self.aggregate_score.is_finite() && (0.0..=1.0).contains(&self.aggregate_score)) {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "qoe_scorecard".to_owned(),
                offset: 0,
                byte_len: 4,
                buffer_len: 4,
                reason: format!(
                    "aggregate_score ({}) must be finite in [0.0, 1.0]",
                    self.aggregate_score
                ),
            });
        }
        if !(self.threshold.is_finite() && (0.0..=1.0).contains(&self.threshold)) {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "qoe_scorecard".to_owned(),
                offset: 0,
                byte_len: 4,
                buffer_len: 4,
                reason: format!(
                    "threshold ({}) must be finite in [0.0, 1.0]",
                    self.threshold
                ),
            });
        }
        let expected_pass = self.aggregate_score >= self.threshold;
        if self.passed != expected_pass {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "qoe_scorecard".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: 0,
                reason: format!(
                    "passed ({}) conflicts with aggregate_score ({}) vs threshold ({})",
                    self.passed, self.aggregate_score, self.threshold
                ),
            });
        }
        Ok(())
    }
}

/// Narrative or media spoiler horizon restricting retrieval and KV reuse.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpoilerBoundary {
    /// Logical media or work identifier.
    pub work_id: String,
    /// Maximum permitted chapter index (inclusive).
    pub max_chapter: Option<u32>,
    /// Maximum permitted paragraph index within `max_chapter` (inclusive).
    pub max_paragraph: Option<u32>,
    /// Maximum permitted media playback timestamp in milliseconds (inclusive).
    pub max_media_timestamp_ms: Option<u64>,
}

impl SpoilerBoundary {
    /// Validates that `work_id` is non-empty and at least one finite horizon bound is enforced.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if `work_id` is empty, no horizon bound is set, or
    /// `max_paragraph` is supplied without `max_chapter`.
    pub fn validate(&self) -> Result<(), K3Error> {
        if self.work_id.is_empty() {
            return Err(K3Error::CapabilityMismatch {
                architecture: "spoiler_boundary".to_owned(),
                reason: "work_id must not be empty".to_owned(),
            });
        }
        if self.max_chapter.is_none() && self.max_media_timestamp_ms.is_none() {
            return Err(K3Error::CapabilityMismatch {
                architecture: "spoiler_boundary".to_owned(),
                reason: "spoiler boundary requires at least max_chapter or max_media_timestamp_ms"
                    .to_owned(),
            });
        }
        if self.max_paragraph.is_some() && self.max_chapter.is_none() {
            return Err(K3Error::CapabilityMismatch {
                architecture: "spoiler_boundary".to_owned(),
                reason: "max_paragraph requires max_chapter to be set".to_owned(),
            });
        }
        Ok(())
    }

    /// Returns `true` if a chunk located at `(chapter, paragraph, timestamp_ms)` stays within this
    /// boundary.
    #[must_use]
    pub const fn allows_chunk(
        &self,
        chapter: Option<u32>,
        paragraph: Option<u32>,
        timestamp_ms: Option<u64>,
    ) -> bool {
        if let (Some(max_ch), Some(ch)) = (self.max_chapter, chapter) {
            if ch > max_ch {
                return false;
            }
            if ch == max_ch
                && let (Some(max_p), Some(p)) = (self.max_paragraph, paragraph)
                && p > max_p
            {
                return false;
            }
        }
        if let (Some(max_ts), Some(ts)) = (self.max_media_timestamp_ms, timestamp_ms)
            && ts > max_ts
        {
            return false;
        }
        true
    }
}

/// Severity classification for a [`UiAccessibilityFinding`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AccessibilitySeverity {
    /// Informational suggestion.
    Info,
    /// Non-blocking usability warning.
    Warning,
    /// Standards violation requiring remediation.
    Error,
    /// Severe blocker preventing core task completion.
    Critical,
}

/// Accessibility audit rule category.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AccessibilityRuleKind {
    /// WCAG relative luminance contrast ratio.
    WcagContrast,
    /// APCA perceptual contrast (`Lc`).
    ApcaContrast,
    /// Minimum interactive touch/tap target size in logical pixels.
    TapTargetSize,
    /// Minimum readable font size.
    FontSize,
    /// Missing or invalid accessible name/label.
    AriaLabel,
    /// Focus traversal order defect.
    FocusOrder,
    /// Domain-specific accessibility rule.
    Other,
}

/// UI accessibility audit finding anchored to a viewport bounding box.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UiAccessibilityFinding {
    /// Rule identifier (e.g. `"wcag-1.4.3"`, `"apca-lc-60"`).
    pub rule_id: String,
    /// Category of the audited rule.
    pub kind: AccessibilityRuleKind,
    /// Severity level.
    pub severity: AccessibilitySeverity,
    /// Measured metric value (e.g. contrast ratio, `Lc`, or pixel dimension).
    pub measured_value: f32,
    /// Threshold value required by the rule.
    pub required_value: f32,
    /// Element bounding box left X coordinate in viewport pixels.
    pub x: u32,
    /// Element bounding box top Y coordinate in viewport pixels.
    pub y: u32,
    /// Element width in viewport pixels.
    pub width: u32,
    /// Element height in viewport pixels.
    pub height: u32,
    /// Total viewport width in pixels (`> 0`).
    pub viewport_width: u32,
    /// Total viewport height in pixels (`> 0`).
    pub viewport_height: u32,
    /// Concise remediation message.
    pub message: String,
}

impl UiAccessibilityFinding {
    /// Validates finite measurements and checked viewport bounding box coordinates.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if `rule_id` is empty, values are non-finite, or the
    /// bounding box overflows or exceeds the viewport.
    pub fn validate(&self) -> Result<(), K3Error> {
        if self.rule_id.is_empty() {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "ui_a11y_finding".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: 0,
                reason: "rule_id must not be empty".to_owned(),
            });
        }
        if !self.measured_value.is_finite() || !self.required_value.is_finite() {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "ui_a11y_finding".to_owned(),
                offset: 0,
                byte_len: 4,
                buffer_len: 4,
                reason: "measured_value and required_value must be finite".to_owned(),
            });
        }
        if self.viewport_width == 0 || self.viewport_height == 0 {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "ui_a11y_finding".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: 0,
                reason: "viewport dimensions must be non-zero".to_owned(),
            });
        }
        let x_end = self.x.checked_add(self.width);
        let y_end = self.y.checked_add(self.height);
        if x_end.is_none_or(|e| e > self.viewport_width)
            || y_end.is_none_or(|e| e > self.viewport_height)
        {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "ui_a11y_finding".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: 0,
                reason: format!(
                    "box ({}, {}, {}x{}) exceeds viewport {}x{}",
                    self.x,
                    self.y,
                    self.width,
                    self.height,
                    self.viewport_width,
                    self.viewport_height
                ),
            });
        }
        Ok(())
    }
}

/// Cursor-anchored next-edit diff suggestion bounded by `u32` byte offsets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NextEditPatch {
    /// Relative repository file path (rejects absolute paths and `..` traversal).
    pub file_path: String,
    /// Cursor byte offset inside the original buffer.
    pub cursor_byte_offset: u32,
    /// Inclusive replacement start byte offset.
    pub replace_start_byte: u32,
    /// Exclusive replacement end byte offset.
    pub replace_end_byte: u32,
    /// Total byte length of the original buffer.
    pub original_len_bytes: u32,
    /// Proposed UTF-8 replacement text.
    pub replacement: String,
    /// Model confidence score in `[0.0, 1.0]`.
    pub confidence: f32,
}

impl NextEditPatch {
    /// Validates path safety, byte span ordering, replacement bound, and confidence range.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if path traversal is detected, byte offsets are
    /// inverted or exceed `original_len_bytes`, replacement exceeds [`MAX_NEXT_EDIT_PATCH_BYTES`],
    /// or confidence is outside `[0.0, 1.0]` / non-finite.
    pub fn validate(&self) -> Result<(), K3Error> {
        if self.file_path.is_empty()
            || self.file_path.starts_with('/')
            || self.file_path.starts_with('\\')
            || self.file_path.contains('\0')
            || self.file_path.split(['/', '\\']).any(|seg| seg == "..")
        {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "next_edit_patch".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: 0,
                reason: format!("unsafe or empty file_path '{}'", self.file_path),
            });
        }
        if self.replace_start_byte > self.replace_end_byte
            || self.replace_end_byte > self.original_len_bytes
            || self.cursor_byte_offset > self.original_len_bytes
        {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "next_edit_patch".to_owned(),
                offset: self.replace_start_byte as usize,
                byte_len: self
                    .replace_end_byte
                    .saturating_sub(self.replace_start_byte) as usize,
                buffer_len: self.original_len_bytes as usize,
                reason: format!(
                    "patch span [{}..{}) or cursor {} exceeds original_len_bytes {}",
                    self.replace_start_byte,
                    self.replace_end_byte,
                    self.cursor_byte_offset,
                    self.original_len_bytes
                ),
            });
        }
        if self.replacement.len() > MAX_NEXT_EDIT_PATCH_BYTES {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "next_edit_patch".to_owned(),
                offset: 0,
                byte_len: self.replacement.len(),
                buffer_len: MAX_NEXT_EDIT_PATCH_BYTES,
                reason: format!(
                    "replacement length {} exceeds {MAX_NEXT_EDIT_PATCH_BYTES}",
                    self.replacement.len()
                ),
            });
        }
        if !(self.confidence.is_finite() && (0.0..=1.0).contains(&self.confidence)) {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "next_edit_patch".to_owned(),
                offset: 0,
                byte_len: 4,
                buffer_len: 4,
                reason: format!(
                    "confidence ({}) must be finite in [0.0, 1.0]",
                    self.confidence
                ),
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DIGEST: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    #[test]
    fn qoe_scorecard_round_trip_and_rejection() {
        let entry = CalibratedPreferenceScore {
            axis: "visual_fidelity".to_owned(),
            metric: PerceptualMetricKind::Lpips,
            direction: MetricDirection::LowerIsBetter,
            raw_value: 0.12,
            calibrated_score: 0.88,
            model_digest: DIGEST.to_owned(),
        };
        let card = QoeScorecard {
            subject_id: "frame-0001".to_owned(),
            scores: vec![entry.clone()],
            aggregate_score: 0.88,
            threshold: 0.80,
            calibration_version: "1.0.0".to_owned(),
            passed: true,
        };
        card.validate().expect("valid scorecard");
        let json = serde_json::to_string(&card).expect("serialize");
        let decoded: QoeScorecard = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(decoded, card);

        assert!(!PerceptualMetricKind::Lpips.higher_is_better());
        assert!(!PerceptualMetricKind::Dists.higher_is_better());
        assert!(!PerceptualMetricKind::Fad.higher_is_better());
        assert!(PerceptualMetricKind::Vmaf.higher_is_better());
        assert!(PerceptualMetricKind::HpsV2.higher_is_better());
        assert!(PerceptualMetricKind::UtmosV2.higher_is_better());
        assert!(PerceptualMetricKind::AudioboxAesthetics.higher_is_better());
        assert!(PerceptualMetricKind::ArmoRm.higher_is_better());

        let mut bad_nan = entry.clone();
        bad_nan.raw_value = f32::NAN;
        assert!(bad_nan.validate().is_err());

        let mut bad_range = entry.clone();
        bad_range.calibrated_score = 1.05;
        assert!(bad_range.validate().is_err());

        let mut bad_dir = entry;
        bad_dir.direction = MetricDirection::HigherIsBetter;
        assert!(bad_dir.validate().is_err());
    }

    #[test]
    fn spoiler_a11y_and_patch_validation() {
        let sb = SpoilerBoundary {
            work_id: "series-a".to_owned(),
            max_chapter: Some(5),
            max_paragraph: Some(12),
            max_media_timestamp_ms: Some(1_200_000),
        };
        sb.validate().expect("valid boundary");
        assert!(sb.allows_chunk(Some(5), Some(12), Some(1_200_000)));
        assert!(!sb.allows_chunk(Some(5), Some(13), Some(100)));
        assert!(!sb.allows_chunk(Some(6), Some(0), Some(100)));
        assert!(!sb.allows_chunk(Some(1), Some(0), Some(1_200_001)));

        let unbounded = SpoilerBoundary {
            work_id: "series-a".to_owned(),
            max_chapter: None,
            max_paragraph: None,
            max_media_timestamp_ms: None,
        };
        assert!(unbounded.validate().is_err());

        let finding = UiAccessibilityFinding {
            rule_id: "apca-lc-60".to_owned(),
            kind: AccessibilityRuleKind::ApcaContrast,
            severity: AccessibilitySeverity::Error,
            measured_value: 42.5,
            required_value: 60.0,
            x: 10,
            y: 20,
            width: 44,
            height: 44,
            viewport_width: 390,
            viewport_height: 844,
            message: "Increase foreground contrast".to_owned(),
        };
        finding.validate().expect("valid finding");
        assert!(
            UiAccessibilityFinding {
                width: 400,
                ..finding
            }
            .validate()
            .is_err()
        );

        let patch = NextEditPatch {
            file_path: "src/lib.rs".to_owned(),
            cursor_byte_offset: 10,
            replace_start_byte: 8,
            replace_end_byte: 12,
            original_len_bytes: 32,
            replacement: "foo".to_owned(),
            confidence: 0.91,
        };
        patch.validate().expect("valid patch");
        assert!(
            NextEditPatch {
                file_path: "../etc/passwd".to_owned(),
                ..patch.clone()
            }
            .validate()
            .is_err()
        );
        assert!(
            NextEditPatch {
                replace_start_byte: 15,
                ..patch
            }
            .validate()
            .is_err()
        );
    }
}
