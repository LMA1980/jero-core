//! Typed zero-allocation generative media attachments for [`crate::ExecutionContext`].
//!
//! Covers waveform synthesis, residual vector quantization (RVQ) codebook grids, denoising step
//! schedules, 2D/3D diffusion latents, 3D triplane/mesh output buffers, and sanitized SVG grammar
//! constraints. All domain metadata uses fixed-width `u32` integers while collection lengths and
//! byte offsets use `usize`.

use core::mem::{size_of, size_of_val};
use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::error::K3Error;

/// Maximum permitted audio sample count (`sample_count * channels`) per buffer (`64 Mi` samples).
pub const MAX_AUDIO_SAMPLES: usize = 64 * 1024 * 1024;

/// Maximum permitted RVQ codebook grid element count (`codebook_count * frame_count`).
pub const MAX_RVQ_GRID_ELEMENTS: usize = 16 * 1024 * 1024;

/// Maximum permitted 2D/3D diffusion latent element count.
pub const MAX_LATENT_ELEMENTS: usize = 64 * 1024 * 1024;

/// Maximum permitted vertex count in a [`TriplaneMesh3dSlot`].
pub const MAX_MESH_VERTICES: u32 = 4_194_304;

/// Maximum permitted triangle face count in a [`TriplaneMesh3dSlot`].
pub const MAX_MESH_FACES: u32 = 8_388_608;

/// Maximum permitted triplane tensor element count (`3 * channels * res * res`).
pub const MAX_TRIPLANE_ELEMENTS: usize = 64 * 1024 * 1024;

/// Maximum permitted SVG allowlist entry count for elements or attributes.
pub const MAX_SVG_ALLOWLIST_ENTRIES: usize = 256;

/// Safe default SVG elements allowed by [`SvgGrammarConstraint::default_sanitized`].
pub const DEFAULT_SAFE_SVG_ELEMENTS: &[&str] = &[
    "svg",
    "g",
    "path",
    "circle",
    "ellipse",
    "rect",
    "line",
    "polyline",
    "polygon",
    "defs",
    "linearGradient",
    "radialGradient",
    "stop",
    "clipPath",
    "title",
    "desc",
];

/// Safe default SVG attributes allowed by [`SvgGrammarConstraint::default_sanitized`].
pub const DEFAULT_SAFE_SVG_ATTRIBUTES: &[&str] = &[
    "id",
    "viewBox",
    "xmlns",
    "width",
    "height",
    "x",
    "y",
    "x1",
    "y1",
    "x2",
    "y2",
    "cx",
    "cy",
    "r",
    "rx",
    "ry",
    "d",
    "points",
    "fill",
    "fill-opacity",
    "fill-rule",
    "stroke",
    "stroke-width",
    "stroke-opacity",
    "stroke-linecap",
    "stroke-linejoin",
    "stroke-dasharray",
    "opacity",
    "transform",
    "offset",
    "stop-color",
    "stop-opacity",
];

/// Dangerous SVG element names rejected unconditionally under sanitized presets.
const FORBIDDEN_SVG_ELEMENTS: &[&str] = &[
    "script",
    "foreignobject",
    "iframe",
    "object",
    "embed",
    "applet",
    "animate",
    "set",
];

#[derive(Debug)]
enum FloatSlice<'a> {
    ReadOnly(&'a [f32]),
    Mutable(&'a mut [f32]),
}

impl FloatSlice<'_> {
    fn as_slice(&self) -> &[f32] {
        match self {
            Self::ReadOnly(buf) => buf,
            Self::Mutable(buf) => buf,
        }
    }

    fn as_mut_slice(&mut self) -> Option<&mut [f32]> {
        match self {
            Self::ReadOnly(_) => None,
            Self::Mutable(buf) => Some(buf),
        }
    }
}

#[derive(Debug)]
enum U32Slice<'a> {
    ReadOnly(&'a [u32]),
    Mutable(&'a mut [u32]),
}

impl U32Slice<'_> {
    fn as_slice(&self) -> &[u32] {
        match self {
            Self::ReadOnly(buf) => buf,
            Self::Mutable(buf) => buf,
        }
    }

    fn as_mut_slice(&mut self) -> Option<&mut [u32]> {
        match self {
            Self::ReadOnly(_) => None,
            Self::Mutable(buf) => Some(buf),
        }
    }
}

pub(crate) fn bounds_err(
    tensor_name: &str,
    offset: usize,
    byte_len: usize,
    buffer_len: usize,
    reason: impl Into<String>,
) -> K3Error {
    K3Error::TensorBoundsError {
        tensor_name: tensor_name.to_owned(),
        offset,
        byte_len,
        buffer_len,
        reason: reason.into(),
    }
}

pub(crate) fn checked_product_u32(tensor_name: &str, dims: &[u32]) -> Result<usize, K3Error> {
    if dims.is_empty() || dims.contains(&0) {
        return Err(bounds_err(
            tensor_name,
            0,
            0,
            0,
            format!("{tensor_name} dimensions ({dims:?}) must all be non-zero"),
        ));
    }
    let mut acc = 1usize;
    for &d in dims {
        let d_usize = usize::try_from(d).map_err(|_| {
            bounds_err(
                tensor_name,
                0,
                usize::MAX,
                0,
                format!("{tensor_name} dimension {d} overflows usize"),
            )
        })?;
        acc = acc.checked_mul(d_usize).ok_or_else(|| {
            bounds_err(
                tensor_name,
                0,
                usize::MAX,
                0,
                format!("{tensor_name} dimensions ({dims:?}) overflow usize"),
            )
        })?;
    }
    Ok(acc)
}

pub(crate) fn validate_finite_f32_slice(tensor_name: &str, data: &[f32]) -> Result<(), K3Error> {
    for (idx, &val) in data.iter().enumerate() {
        if !val.is_finite() {
            return Err(bounds_err(
                tensor_name,
                idx.saturating_mul(size_of::<f32>()),
                size_of::<f32>(),
                size_of_val(data),
                format!("non-finite f32 value ({val}) in {tensor_name} at index {idx}"),
            ));
        }
    }
    Ok(())
}

/// Bounded interleaved PCM waveform buffer for TTS, TTA, `MusicGen`, and speech-to-speech recipes.
#[derive(Debug)]
pub struct AudioWaveformBuffer<'a> {
    sample_rate_hz: u32,
    channels: u32,
    samples: FloatSlice<'a>,
}

impl<'a> AudioWaveformBuffer<'a> {
    /// Constructs a validated read-only waveform buffer.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if `sample_rate_hz == 0`, `channels == 0`,
    /// `samples` is empty, `samples.len()` exceeds [`MAX_AUDIO_SAMPLES`] or is not divisible by
    /// `channels`, or any sample is non-finite.
    pub fn from_slice(
        sample_rate_hz: u32,
        channels: u32,
        samples: &'a [f32],
    ) -> Result<Self, K3Error> {
        validate_audio_waveform(sample_rate_hz, channels, samples)?;
        Ok(Self {
            sample_rate_hz,
            channels,
            samples: FloatSlice::ReadOnly(samples),
        })
    }

    /// Constructs a validated mutable waveform buffer allowing zero-allocation writes during
    /// decode or vocoder steps.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if `sample_rate_hz == 0`, `channels == 0`,
    /// `samples` is empty, `samples.len()` exceeds [`MAX_AUDIO_SAMPLES`] or is not divisible by
    /// `channels`, or any sample is non-finite.
    pub fn from_mut_slice(
        sample_rate_hz: u32,
        channels: u32,
        samples: &'a mut [f32],
    ) -> Result<Self, K3Error> {
        validate_audio_waveform(sample_rate_hz, channels, samples)?;
        Ok(Self {
            sample_rate_hz,
            channels,
            samples: FloatSlice::Mutable(samples),
        })
    }

    /// Returns the audio sample rate in Hertz.
    #[must_use]
    pub const fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    /// Returns the interleaved channel count.
    #[must_use]
    pub const fn channels(&self) -> u32 {
        self.channels
    }

    /// Returns the number of multi-channel frames (`samples.len() / channels`).
    #[must_use]
    pub fn frame_count(&self) -> usize {
        self.samples.as_slice().len() / (self.channels as usize)
    }

    /// Returns an immutable view of the interleaved PCM samples.
    #[must_use]
    pub fn samples(&self) -> &[f32] {
        self.samples.as_slice()
    }

    /// Returns a mutable view of the interleaved PCM samples when backed by a mutable slice.
    pub fn samples_mut(&mut self) -> Option<&mut [f32]> {
        self.samples.as_mut_slice()
    }
}

fn validate_audio_waveform(
    sample_rate_hz: u32,
    channels: u32,
    samples: &[f32],
) -> Result<(), K3Error> {
    if sample_rate_hz == 0 || channels == 0 {
        return Err(bounds_err(
            "audio_waveform",
            0,
            0,
            size_of_val(samples),
            "sample_rate_hz and channels must be non-zero",
        ));
    }
    if samples.is_empty() || samples.len() > MAX_AUDIO_SAMPLES {
        return Err(bounds_err(
            "audio_waveform",
            0,
            size_of_val(samples),
            MAX_AUDIO_SAMPLES.saturating_mul(size_of::<f32>()),
            format!(
                "audio_waveform length {} must be in 1..={MAX_AUDIO_SAMPLES}",
                samples.len()
            ),
        ));
    }
    let ch = usize::try_from(channels).map_err(|_| {
        bounds_err(
            "audio_waveform",
            0,
            usize::MAX,
            size_of_val(samples),
            "channels overflows usize",
        )
    })?;
    if samples.len() % ch != 0 {
        return Err(bounds_err(
            "audio_waveform",
            0,
            size_of_val(samples),
            size_of_val(samples),
            format!(
                "audio_waveform sample count {} is not divisible by channels {channels}",
                samples.len()
            ),
        ));
    }
    validate_finite_f32_slice("audio_waveform", samples)
}

/// Bounded residual vector quantization (RVQ) codebook token grid (`[codebook_count, frame_count]`)
/// for TTS, TTA, `MusicGen`, and speech-to-speech neural codec pipelines.
#[derive(Debug)]
pub struct RvqCodebookSlot<'a> {
    codebook_count: u32,
    codebook_size: u32,
    frame_count: u32,
    codes: U32Slice<'a>,
}

impl<'a> RvqCodebookSlot<'a> {
    /// Constructs a validated read-only RVQ codebook grid.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if any dimension is zero, the product overflows or
    /// exceeds [`MAX_RVQ_GRID_ELEMENTS`], `codes.len()` mismatches, or any token ID is
    /// `>= codebook_size`.
    pub fn from_slice(
        codebook_count: u32,
        codebook_size: u32,
        frame_count: u32,
        codes: &'a [u32],
    ) -> Result<Self, K3Error> {
        validate_rvq_grid(codebook_count, codebook_size, frame_count, codes)?;
        Ok(Self {
            codebook_count,
            codebook_size,
            frame_count,
            codes: U32Slice::ReadOnly(codes),
        })
    }

    /// Constructs a validated mutable RVQ codebook grid allowing zero-allocation writes.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] on invalid dimensions, length mismatch, or
    /// out-of-range codebook IDs.
    pub fn from_mut_slice(
        codebook_count: u32,
        codebook_size: u32,
        frame_count: u32,
        codes: &'a mut [u32],
    ) -> Result<Self, K3Error> {
        validate_rvq_grid(codebook_count, codebook_size, frame_count, codes)?;
        Ok(Self {
            codebook_count,
            codebook_size,
            frame_count,
            codes: U32Slice::Mutable(codes),
        })
    }

    /// Returns the number of RVQ codebook levels.
    #[must_use]
    pub const fn codebook_count(&self) -> u32 {
        self.codebook_count
    }

    /// Returns the vocabulary size per codebook level.
    #[must_use]
    pub const fn codebook_size(&self) -> u32 {
        self.codebook_size
    }

    /// Returns the number of temporal codec frames.
    #[must_use]
    pub const fn frame_count(&self) -> u32 {
        self.frame_count
    }

    /// Returns an immutable slice of flattened `[codebook_count, frame_count]` token IDs.
    #[must_use]
    pub fn codes(&self) -> &[u32] {
        self.codes.as_slice()
    }

    /// Returns a mutable slice of flattened token IDs when backed by a mutable slice.
    pub fn codes_mut(&mut self) -> Option<&mut [u32]> {
        self.codes.as_mut_slice()
    }

    /// Looks up a single codebook token ID without allocation.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if `codebook >= codebook_count` or
    /// `frame >= frame_count`.
    pub fn get(&self, codebook: u32, frame: u32) -> Result<u32, K3Error> {
        let idx = self.flat_index(codebook, frame)?;
        Ok(self.codes.as_slice()[idx])
    }

    /// Writes a single codebook token ID without allocation when backed by a mutable buffer.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if the slot is read-only, indices are out of bounds,
    /// or `code_id >= codebook_size`.
    pub fn set(&mut self, codebook: u32, frame: u32, code_id: u32) -> Result<(), K3Error> {
        if code_id >= self.codebook_size {
            return Err(bounds_err(
                "rvq_codebook",
                0,
                size_of::<u32>(),
                self.codes.as_slice().len().saturating_mul(size_of::<u32>()),
                format!(
                    "code_id {code_id} exceeds codebook_size {}",
                    self.codebook_size
                ),
            ));
        }
        let idx = self.flat_index(codebook, frame)?;
        let buf = self.codes.as_mut_slice().ok_or_else(|| {
            bounds_err(
                "rvq_codebook",
                idx.saturating_mul(size_of::<u32>()),
                size_of::<u32>(),
                0,
                "rvq_codebook slot is read-only",
            )
        })?;
        buf[idx] = code_id;
        Ok(())
    }

    fn flat_index(&self, codebook: u32, frame: u32) -> Result<usize, K3Error> {
        if codebook >= self.codebook_count || frame >= self.frame_count {
            return Err(bounds_err(
                "rvq_codebook",
                0,
                size_of::<u32>(),
                size_of_val(self.codes.as_slice()),
                format!(
                    "index (codebook={codebook}, frame={frame}) out of bounds for ({}, {})",
                    self.codebook_count, self.frame_count
                ),
            ));
        }
        let row = usize::try_from(codebook).unwrap_or(usize::MAX);
        let cols = usize::try_from(self.frame_count).unwrap_or(usize::MAX);
        let col = usize::try_from(frame).unwrap_or(usize::MAX);
        row.checked_mul(cols)
            .and_then(|base| base.checked_add(col))
            .ok_or_else(|| {
                bounds_err(
                    "rvq_codebook",
                    usize::MAX,
                    size_of::<u32>(),
                    size_of_val(self.codes.as_slice()),
                    "rvq_codebook flat index overflowed usize",
                )
            })
    }
}

fn validate_rvq_grid(
    codebook_count: u32,
    codebook_size: u32,
    frame_count: u32,
    codes: &[u32],
) -> Result<(), K3Error> {
    if codebook_size == 0 {
        return Err(bounds_err(
            "rvq_codebook",
            0,
            0,
            size_of_val(codes),
            "codebook_size must be non-zero",
        ));
    }
    let expected = checked_product_u32("rvq_codebook", &[codebook_count, frame_count])?;
    if expected > MAX_RVQ_GRID_ELEMENTS {
        return Err(bounds_err(
            "rvq_codebook",
            0,
            expected.saturating_mul(size_of::<u32>()),
            MAX_RVQ_GRID_ELEMENTS.saturating_mul(size_of::<u32>()),
            format!("rvq_codebook element count {expected} exceeds {MAX_RVQ_GRID_ELEMENTS}"),
        ));
    }
    if codes.len() != expected {
        return Err(bounds_err(
            "rvq_codebook",
            0,
            expected.saturating_mul(size_of::<u32>()),
            size_of_val(codes),
            format!(
                "rvq_codebook length {} does not match {codebook_count}x{frame_count} ({expected})",
                codes.len()
            ),
        ));
    }
    for (idx, &code) in codes.iter().enumerate() {
        if code >= codebook_size {
            return Err(bounds_err(
                "rvq_codebook",
                idx.saturating_mul(size_of::<u32>()),
                size_of::<u32>(),
                size_of_val(codes),
                format!("codebook entry {code} at index {idx} >= codebook_size {codebook_size}"),
            ));
        }
    }
    Ok(())
}

/// Parameters for a single denoising or flow-matching solver step.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DenoisingStepSchedule {
    /// Zero-based index of the current denoising step (`< total_steps`).
    pub step_index: u32,
    /// Total number of scheduled solver steps (`> 0`).
    pub total_steps: u32,
    /// Continuous or discrete timestep value (must be finite).
    pub timestep: f32,
    /// Noise level sigma (must be finite and `>= 0.0`).
    pub sigma: f32,
    /// Classifier-free guidance scale (must be finite and `>= 0.0`).
    pub cfg_scale: f32,
}

impl DenoisingStepSchedule {
    /// Constructs and validates a [`DenoisingStepSchedule`].
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if `total_steps == 0`, `step_index >= total_steps`,
    /// `timestep` is non-finite, or `sigma`/`cfg_scale` is non-finite or negative.
    pub fn new(
        step_index: u32,
        total_steps: u32,
        timestep: f32,
        sigma: f32,
        cfg_scale: f32,
    ) -> Result<Self, K3Error> {
        let sched = Self {
            step_index,
            total_steps,
            timestep,
            sigma,
            cfg_scale,
        };
        sched.validate()?;
        Ok(sched)
    }

    /// Validates all step bounds and finiteness invariants.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] on invalid step bounds or non-finite/negative floats.
    pub fn validate(&self) -> Result<(), K3Error> {
        if self.total_steps == 0 || self.step_index >= self.total_steps {
            return Err(bounds_err(
                "denoising_schedule",
                0,
                0,
                0,
                format!(
                    "step_index {} must be strictly less than non-zero total_steps {}",
                    self.step_index, self.total_steps
                ),
            ));
        }
        if !self.timestep.is_finite() {
            return Err(bounds_err(
                "denoising_schedule",
                0,
                size_of::<f32>(),
                size_of::<f32>(),
                format!("non-finite timestep ({})", self.timestep),
            ));
        }
        if !(self.sigma.is_finite() && self.sigma >= 0.0) {
            return Err(bounds_err(
                "denoising_schedule",
                0,
                size_of::<f32>(),
                size_of::<f32>(),
                format!("sigma ({}) must be finite and >= 0.0", self.sigma),
            ));
        }
        if !(self.cfg_scale.is_finite() && self.cfg_scale >= 0.0) {
            return Err(bounds_err(
                "denoising_schedule",
                0,
                size_of::<f32>(),
                size_of::<f32>(),
                format!("cfg_scale ({}) must be finite and >= 0.0", self.cfg_scale),
            ));
        }
        Ok(())
    }
}

/// Bounded 2D diffusion latent view laid out as `[channels, height, width]`.
#[derive(Debug)]
pub struct LatentTensor2d<'a> {
    channels: u32,
    height: u32,
    width: u32,
    data: FloatSlice<'a>,
}

impl<'a> LatentTensor2d<'a> {
    /// Constructs a validated read-only 2D latent tensor.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] on zero/overflowing dimensions, length mismatch,
    /// exceeding [`MAX_LATENT_ELEMENTS`], or non-finite values.
    pub fn from_slice(
        channels: u32,
        height: u32,
        width: u32,
        data: &'a [f32],
    ) -> Result<Self, K3Error> {
        validate_latent("latent_2d", &[channels, height, width], data)?;
        Ok(Self {
            channels,
            height,
            width,
            data: FloatSlice::ReadOnly(data),
        })
    }

    /// Constructs a validated mutable 2D latent tensor.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] on invalid dimensions, length mismatch, or non-finite values.
    pub fn from_mut_slice(
        channels: u32,
        height: u32,
        width: u32,
        data: &'a mut [f32],
    ) -> Result<Self, K3Error> {
        validate_latent("latent_2d", &[channels, height, width], data)?;
        Ok(Self {
            channels,
            height,
            width,
            data: FloatSlice::Mutable(data),
        })
    }

    /// Returns `(channels, height, width)`.
    #[must_use]
    pub const fn dims(&self) -> (u32, u32, u32) {
        (self.channels, self.height, self.width)
    }

    /// Returns an immutable slice of the CHW latent buffer.
    #[must_use]
    pub fn as_slice(&self) -> &[f32] {
        self.data.as_slice()
    }

    /// Returns a mutable slice of the CHW latent buffer when backed by a mutable slice.
    pub fn as_mut_slice(&mut self) -> Option<&mut [f32]> {
        self.data.as_mut_slice()
    }

    /// Reads latent element `(channel, y, x)`.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if coordinates are out of bounds.
    pub fn get(&self, channel: u32, y: u32, x: u32) -> Result<f32, K3Error> {
        let idx = self.flat_index(channel, y, x)?;
        Ok(self.data.as_slice()[idx])
    }

    /// Writes a finite latent element at `(channel, y, x)`.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if read-only, out of bounds, or `value` is non-finite.
    pub fn set(&mut self, channel: u32, y: u32, x: u32, value: f32) -> Result<(), K3Error> {
        if !value.is_finite() {
            return Err(bounds_err(
                "latent_2d",
                0,
                size_of::<f32>(),
                size_of_val(self.data.as_slice()),
                format!("non-finite latent value ({value})"),
            ));
        }
        let idx = self.flat_index(channel, y, x)?;
        let buf = self
            .data
            .as_mut_slice()
            .ok_or_else(|| bounds_err("latent_2d", idx, 4, 0, "latent_2d slot is read-only"))?;
        buf[idx] = value;
        Ok(())
    }

    fn flat_index(&self, channel: u32, y: u32, x: u32) -> Result<usize, K3Error> {
        if channel >= self.channels || y >= self.height || x >= self.width {
            return Err(bounds_err(
                "latent_2d",
                0,
                size_of::<f32>(),
                size_of_val(self.data.as_slice()),
                format!(
                    "index ({channel}, {y}, {x}) out of bounds for ({}, {}, {})",
                    self.channels, self.height, self.width
                ),
            ));
        }
        let ch_idx = channel as usize;
        let row_idx = y as usize;
        let col_idx = x as usize;
        let height = self.height as usize;
        let width = self.width as usize;
        ch_idx
            .checked_mul(height)
            .and_then(|t| t.checked_add(row_idx))
            .and_then(|t| t.checked_mul(width))
            .and_then(|t| t.checked_add(col_idx))
            .ok_or_else(|| {
                bounds_err(
                    "latent_2d",
                    usize::MAX,
                    size_of::<f32>(),
                    size_of_val(self.data.as_slice()),
                    "latent_2d flat index overflowed usize",
                )
            })
    }
}

/// Bounded 3D video/volumetric diffusion latent view laid out as `[channels, frames, height, width]`.
#[derive(Debug)]
pub struct LatentTensor3d<'a> {
    channels: u32,
    frames: u32,
    height: u32,
    width: u32,
    data: FloatSlice<'a>,
}

impl<'a> LatentTensor3d<'a> {
    /// Constructs a validated read-only 3D latent tensor.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] on zero/overflowing dimensions, length mismatch,
    /// exceeding [`MAX_LATENT_ELEMENTS`], or non-finite values.
    pub fn from_slice(
        channels: u32,
        frames: u32,
        height: u32,
        width: u32,
        data: &'a [f32],
    ) -> Result<Self, K3Error> {
        validate_latent("latent_3d", &[channels, frames, height, width], data)?;
        Ok(Self {
            channels,
            frames,
            height,
            width,
            data: FloatSlice::ReadOnly(data),
        })
    }

    /// Constructs a validated mutable 3D latent tensor.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] on invalid dimensions, length mismatch, or non-finite values.
    pub fn from_mut_slice(
        channels: u32,
        frames: u32,
        height: u32,
        width: u32,
        data: &'a mut [f32],
    ) -> Result<Self, K3Error> {
        validate_latent("latent_3d", &[channels, frames, height, width], data)?;
        Ok(Self {
            channels,
            frames,
            height,
            width,
            data: FloatSlice::Mutable(data),
        })
    }

    /// Returns `(channels, frames, height, width)`.
    #[must_use]
    pub const fn dims(&self) -> (u32, u32, u32, u32) {
        (self.channels, self.frames, self.height, self.width)
    }

    /// Returns an immutable slice of the CFHW latent buffer.
    #[must_use]
    pub fn as_slice(&self) -> &[f32] {
        self.data.as_slice()
    }

    /// Returns a mutable slice of the CFHW latent buffer when backed by a mutable slice.
    pub fn as_mut_slice(&mut self) -> Option<&mut [f32]> {
        self.data.as_mut_slice()
    }

    /// Reads latent element `(channel, frame, y, x)`.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if coordinates are out of bounds.
    pub fn get(&self, channel: u32, frame: u32, y: u32, x: u32) -> Result<f32, K3Error> {
        let idx = self.flat_index(channel, frame, y, x)?;
        Ok(self.data.as_slice()[idx])
    }

    /// Writes a finite latent element at `(channel, frame, y, x)`.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if read-only, out of bounds, or `value` is non-finite.
    pub fn set(
        &mut self,
        channel: u32,
        frame: u32,
        y: u32,
        x: u32,
        value: f32,
    ) -> Result<(), K3Error> {
        if !value.is_finite() {
            return Err(bounds_err(
                "latent_3d",
                0,
                size_of::<f32>(),
                size_of_val(self.data.as_slice()),
                format!("non-finite latent value ({value})"),
            ));
        }
        let idx = self.flat_index(channel, frame, y, x)?;
        let buf = self
            .data
            .as_mut_slice()
            .ok_or_else(|| bounds_err("latent_3d", idx, 4, 0, "latent_3d slot is read-only"))?;
        buf[idx] = value;
        Ok(())
    }

    fn flat_index(&self, channel: u32, frame: u32, y: u32, x: u32) -> Result<usize, K3Error> {
        if channel >= self.channels || frame >= self.frames || y >= self.height || x >= self.width {
            return Err(bounds_err(
                "latent_3d",
                0,
                size_of::<f32>(),
                size_of_val(self.data.as_slice()),
                format!(
                    "index ({channel}, {frame}, {y}, {x}) out of bounds for ({}, {}, {}, {})",
                    self.channels, self.frames, self.height, self.width
                ),
            ));
        }
        let c = channel as usize;
        let f = frame as usize;
        let yy = y as usize;
        let xx = x as usize;
        c.checked_mul(self.frames as usize)
            .and_then(|t| t.checked_add(f))
            .and_then(|t| t.checked_mul(self.height as usize))
            .and_then(|t| t.checked_add(yy))
            .and_then(|t| t.checked_mul(self.width as usize))
            .and_then(|t| t.checked_add(xx))
            .ok_or_else(|| {
                bounds_err(
                    "latent_3d",
                    usize::MAX,
                    size_of::<f32>(),
                    size_of_val(self.data.as_slice()),
                    "latent_3d flat index overflowed usize",
                )
            })
    }
}

fn validate_latent(name: &str, dims: &[u32], data: &[f32]) -> Result<(), K3Error> {
    let expected = checked_product_u32(name, dims)?;
    if expected > MAX_LATENT_ELEMENTS {
        return Err(bounds_err(
            name,
            0,
            expected.saturating_mul(size_of::<f32>()),
            MAX_LATENT_ELEMENTS.saturating_mul(size_of::<f32>()),
            format!("{name} element count {expected} exceeds {MAX_LATENT_ELEMENTS}"),
        ));
    }
    if data.len() != expected {
        return Err(bounds_err(
            name,
            0,
            expected.saturating_mul(size_of::<f32>()),
            size_of_val(data),
            format!(
                "{name} length {} does not match shape {dims:?} ({expected})",
                data.len()
            ),
        ));
    }
    validate_finite_f32_slice(name, data)
}

/// Target serialization format for extracted 3D mesh buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MeshExportFormat {
    /// Binary glTF 2.0 container (`.glb`).
    Glb,
    /// Polygon File Format (`.ply`).
    Ply,
}

/// Zero-copy 3D triplane feature tensor paired with mutable vertex/index mesh output buffers.
#[derive(Debug)]
pub struct TriplaneMesh3dSlot<'a> {
    format: MeshExportFormat,
    triplane_channels: u32,
    triplane_resolution: u32,
    vertex_count: u32,
    face_count: u32,
    triplanes: &'a [f32],
    vertices: &'a mut [f32],
    indices: &'a mut [u32],
}

impl<'a> TriplaneMesh3dSlot<'a> {
    /// Constructs a validated 3D triplane and mesh output slot.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if triplane/vertex/face counts are zero or exceed
    /// bounds, slice lengths mismatch, any float is non-finite, or any triangle index is
    /// `>= vertex_count`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        format: MeshExportFormat,
        triplane_channels: u32,
        triplane_resolution: u32,
        vertex_count: u32,
        face_count: u32,
        triplanes: &'a [f32],
        vertices: &'a mut [f32],
        indices: &'a mut [u32],
    ) -> Result<Self, K3Error> {
        let triplane_len = checked_product_u32(
            "triplane_mesh.triplanes",
            &[
                3,
                triplane_channels,
                triplane_resolution,
                triplane_resolution,
            ],
        )?;
        if triplane_len > MAX_TRIPLANE_ELEMENTS || triplanes.len() != triplane_len {
            return Err(bounds_err(
                "triplane_mesh.triplanes",
                0,
                triplane_len.saturating_mul(size_of::<f32>()),
                size_of_val(triplanes),
                format!(
                    "triplanes length {} does not match bounded 3x{triplane_channels}x{triplane_resolution}x{triplane_resolution} ({triplane_len})",
                    triplanes.len()
                ),
            ));
        }
        validate_finite_f32_slice("triplane_mesh.triplanes", triplanes)?;

        if vertex_count == 0 || vertex_count > MAX_MESH_VERTICES {
            return Err(bounds_err(
                "triplane_mesh.vertices",
                0,
                0,
                size_of_val(vertices),
                format!("vertex_count {vertex_count} must be in 1..={MAX_MESH_VERTICES}"),
            ));
        }
        if face_count == 0 || face_count > MAX_MESH_FACES {
            return Err(bounds_err(
                "triplane_mesh.indices",
                0,
                0,
                size_of_val(indices),
                format!("face_count {face_count} must be in 1..={MAX_MESH_FACES}"),
            ));
        }
        let expected_vertices = checked_product_u32("triplane_mesh.vertices", &[vertex_count, 3])?;
        if vertices.len() != expected_vertices {
            return Err(bounds_err(
                "triplane_mesh.vertices",
                0,
                expected_vertices.saturating_mul(size_of::<f32>()),
                size_of_val(vertices),
                format!(
                    "vertices length {} does not match vertex_count*3 ({expected_vertices})",
                    vertices.len()
                ),
            ));
        }
        validate_finite_f32_slice("triplane_mesh.vertices", vertices)?;

        let expected_indices = checked_product_u32("triplane_mesh.indices", &[face_count, 3])?;
        if indices.len() != expected_indices {
            return Err(bounds_err(
                "triplane_mesh.indices",
                0,
                expected_indices.saturating_mul(size_of::<u32>()),
                size_of_val(indices),
                format!(
                    "indices length {} does not match face_count*3 ({expected_indices})",
                    indices.len()
                ),
            ));
        }
        for (i, &vi) in indices.iter().enumerate() {
            if vi >= vertex_count {
                return Err(bounds_err(
                    "triplane_mesh.indices",
                    i.saturating_mul(size_of::<u32>()),
                    size_of::<u32>(),
                    size_of_val(indices),
                    format!("triangle index {vi} at slot {i} >= vertex_count {vertex_count}"),
                ));
            }
        }

        Ok(Self {
            format,
            triplane_channels,
            triplane_resolution,
            vertex_count,
            face_count,
            triplanes,
            vertices,
            indices,
        })
    }

    /// Returns the target export format ([`MeshExportFormat::Glb`] or [`MeshExportFormat::Ply`]).
    #[must_use]
    pub const fn format(&self) -> MeshExportFormat {
        self.format
    }

    /// Returns `(triplane_channels, triplane_resolution)`.
    #[must_use]
    pub const fn triplane_dims(&self) -> (u32, u32) {
        (self.triplane_channels, self.triplane_resolution)
    }

    /// Returns the vertex count (`vertices.len() / 3`).
    #[must_use]
    pub const fn vertex_count(&self) -> u32 {
        self.vertex_count
    }

    /// Returns the triangle face count (`indices.len() / 3`).
    #[must_use]
    pub const fn face_count(&self) -> u32 {
        self.face_count
    }

    /// Returns the immutable triplane feature slice.
    #[must_use]
    pub const fn triplanes(&self) -> &'a [f32] {
        self.triplanes
    }

    /// Returns the immutable vertex XYZ slice.
    #[must_use]
    pub const fn vertices(&self) -> &[f32] {
        self.vertices
    }

    /// Returns the mutable vertex XYZ slice.
    pub const fn vertices_mut(&mut self) -> &mut [f32] {
        self.vertices
    }

    /// Returns the immutable triangle index slice.
    #[must_use]
    pub const fn indices(&self) -> &[u32] {
        self.indices
    }

    /// Returns the mutable triangle index slice.
    pub const fn indices_mut(&mut self) -> &mut [u32] {
        self.indices
    }
}

/// Sanitized SVG grammar constraint specifying explicit element/attribute allowlists and bounds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SvgGrammarConstraint {
    /// Explicitly allowlisted SVG element names.
    pub allowed_elements: Vec<String>,
    /// Explicitly allowlisted SVG attribute names.
    pub allowed_attributes: Vec<String>,
    /// Maximum permitted SVG elements in a generated document (`> 0`).
    pub max_elements: u32,
    /// Maximum permitted DOM nesting depth (`> 0`).
    pub max_depth: u32,
    /// Maximum permitted UTF-8 byte length (`> 0`).
    pub max_bytes: u32,
    /// Whether external URI references (`href`, `xlink:href`) are permitted (must remain `false` for sanitized profiles).
    pub allow_external_refs: bool,
    /// Whether scriptable/active elements are permitted (must remain `false`).
    pub allow_scripts: bool,
}

impl SvgGrammarConstraint {
    /// Returns a strict default sanitized SVG constraint profile with safe geometric elements.
    #[must_use]
    pub fn default_sanitized() -> Self {
        Self {
            allowed_elements: DEFAULT_SAFE_SVG_ELEMENTS
                .iter()
                .map(|&s| s.to_owned())
                .collect(),
            allowed_attributes: DEFAULT_SAFE_SVG_ATTRIBUTES
                .iter()
                .map(|&s| s.to_owned())
                .collect(),
            max_elements: 4096,
            max_depth: 16,
            max_bytes: 256 * 1024,
            allow_external_refs: false,
            allow_scripts: false,
        }
    }

    /// Validates allowlist entries, security posture, and structural bounds fail-closed.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if `allow_scripts` is `true`, forbidden active
    /// elements or event-handler attributes (`on*`) are allowlisted, external refs are disallowed
    /// while `href`/`xlink:href` are listed, lists are empty/oversized/duplicated, or bounds are zero.
    pub fn validate(&self) -> Result<(), K3Error> {
        if self.allow_scripts {
            return Err(K3Error::CapabilityMismatch {
                architecture: "svg_grammar".to_owned(),
                reason: "allow_scripts must be false for sanitized SVG grammars".to_owned(),
            });
        }
        if self.max_elements == 0 || self.max_depth == 0 || self.max_bytes == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: "svg_grammar".to_owned(),
                reason: "max_elements, max_depth, and max_bytes must all be non-zero".to_owned(),
            });
        }
        validate_svg_name_list("allowed_elements", &self.allowed_elements)?;
        validate_svg_name_list("allowed_attributes", &self.allowed_attributes)?;

        for elem in &self.allowed_elements {
            let lower = elem.to_ascii_lowercase();
            if FORBIDDEN_SVG_ELEMENTS.contains(&lower.as_str()) {
                return Err(K3Error::CapabilityMismatch {
                    architecture: "svg_grammar".to_owned(),
                    reason: format!("forbidden active SVG element '{elem}' in allowlist"),
                });
            }
        }
        for attr in &self.allowed_attributes {
            let lower = attr.to_ascii_lowercase();
            if lower.starts_with("on") {
                return Err(K3Error::CapabilityMismatch {
                    architecture: "svg_grammar".to_owned(),
                    reason: format!(
                        "event-handler attribute '{attr}' is forbidden in SVG allowlist"
                    ),
                });
            }
            if !self.allow_external_refs && matches!(lower.as_str(), "href" | "xlink:href" | "src")
            {
                return Err(K3Error::CapabilityMismatch {
                    architecture: "svg_grammar".to_owned(),
                    reason: format!(
                        "external reference attribute '{attr}' is forbidden when allow_external_refs=false"
                    ),
                });
            }
        }
        Ok(())
    }

    /// Checks whether `(element, attribute)` is permitted under this validated grammar constraint.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if the grammar itself is invalid or either name is
    /// not explicitly allowlisted.
    pub fn validate_element_attr(&self, element: &str, attribute: &str) -> Result<(), K3Error> {
        self.validate()?;
        if !self.allowed_elements.iter().any(|e| e == element) {
            return Err(K3Error::CapabilityMismatch {
                architecture: "svg_grammar".to_owned(),
                reason: format!("SVG element '{element}' is not in the allowlist"),
            });
        }
        if !self.allowed_attributes.iter().any(|a| a == attribute) {
            return Err(K3Error::CapabilityMismatch {
                architecture: "svg_grammar".to_owned(),
                reason: format!("SVG attribute '{attribute}' is not in the allowlist"),
            });
        }
        Ok(())
    }
}

fn validate_svg_name_list(field: &str, entries: &[String]) -> Result<(), K3Error> {
    if entries.is_empty() || entries.len() > MAX_SVG_ALLOWLIST_ENTRIES {
        return Err(K3Error::CapabilityMismatch {
            architecture: "svg_grammar".to_owned(),
            reason: format!(
                "{field} count {} must be in 1..={MAX_SVG_ALLOWLIST_ENTRIES}",
                entries.len()
            ),
        });
    }
    let mut seen = BTreeSet::new();
    for entry in entries {
        if entry.is_empty()
            || !entry
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b':' || b == b'_')
        {
            return Err(K3Error::CapabilityMismatch {
                architecture: "svg_grammar".to_owned(),
                reason: format!("invalid identifier '{entry}' in {field}"),
            });
        }
        if !seen.insert(entry.as_str()) {
            return Err(K3Error::CapabilityMismatch {
                architecture: "svg_grammar".to_owned(),
                reason: format!("duplicate entry '{entry}' in {field}"),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_waveform_and_rvq_validation() {
        let mut pcm = [0.0_f32, 0.25, -0.25, 0.5];
        let mut wav = AudioWaveformBuffer::from_mut_slice(16_000, 2, &mut pcm).expect("valid wav");
        assert_eq!(wav.sample_rate_hz(), 16_000);
        assert_eq!(wav.channels(), 2);
        assert_eq!(wav.frame_count(), 2);
        wav.samples_mut().expect("mutable")[0] = 0.1;

        assert!(AudioWaveformBuffer::from_slice(0, 1, &[0.0]).is_err());
        assert!(AudioWaveformBuffer::from_slice(16_000, 2, &[0.0, 0.1, 0.2]).is_err());
        assert!(AudioWaveformBuffer::from_slice(16_000, 1, &[f32::NAN]).is_err());

        let mut codes = [0_u32, 3, 1, 7];
        let mut rvq = RvqCodebookSlot::from_mut_slice(2, 8, 2, &mut codes).expect("valid rvq");
        assert_eq!(rvq.get(1, 1).expect("get"), 7);
        rvq.set(0, 1, 5).expect("set");
        assert_eq!(rvq.get(0, 1).expect("updated"), 5);
        assert!(rvq.set(0, 1, 8).is_err());
        assert!(RvqCodebookSlot::from_slice(2, 8, 2, &[0, 8, 0, 0]).is_err());
        assert!(RvqCodebookSlot::from_slice(2, 8, 2, &[0, 1, 2]).is_err());
    }

    #[test]
    fn denoising_schedule_and_latents() {
        let s = DenoisingStepSchedule::new(0, 20, 999.0, 14.6, 7.5).expect("valid schedule");
        assert_eq!(s.total_steps, 20);
        assert!(DenoisingStepSchedule::new(20, 20, 1.0, 0.5, 1.0).is_err());
        assert!(DenoisingStepSchedule::new(0, 20, f32::NAN, 0.5, 1.0).is_err());
        assert!(DenoisingStepSchedule::new(0, 20, 1.0, f32::INFINITY, 1.0).is_err());
        assert!(DenoisingStepSchedule::new(0, 20, 1.0, -0.1, 1.0).is_err());
        assert!(DenoisingStepSchedule::new(0, 20, 1.0, 0.5, -1.0).is_err());

        let mut l2_buf = [0.0_f32; 12];
        let mut l2 = LatentTensor2d::from_mut_slice(2, 2, 3, &mut l2_buf).expect("valid latent2d");
        l2.set(1, 1, 2, 3.5).expect("write");
        assert!((l2.get(1, 1, 2).expect("read") - 3.5).abs() <= f32::EPSILON);
        assert!(l2.get(2, 0, 0).is_err());
        assert!(l2.set(0, 0, 0, f32::NAN).is_err());

        let mut l3_buf = [0.0_f32; 16];
        let mut l3 =
            LatentTensor3d::from_mut_slice(2, 2, 2, 2, &mut l3_buf).expect("valid latent3d");
        l3.set(1, 0, 1, 1, -2.0).expect("write");
        assert!((l3.get(1, 0, 1, 1).expect("read") + 2.0).abs() <= f32::EPSILON);
        assert!(LatentTensor3d::from_slice(0, 2, 2, 2, &[]).is_err());
        assert!(LatentTensor3d::from_slice(u32::MAX, u32::MAX, 2, 2, &[]).is_err());
    }

    #[test]
    fn triplane_mesh_and_svg_grammar() {
        let triplanes = [0.5_f32; 3 * 2 * 2 * 2];
        let mut verts = [0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let mut idxs = [0_u32, 1, 2];
        let slot = TriplaneMesh3dSlot::new(
            MeshExportFormat::Glb,
            2,
            2,
            3,
            1,
            &triplanes,
            &mut verts,
            &mut idxs,
        )
        .expect("valid mesh slot");
        assert_eq!(slot.vertex_count(), 3);
        assert_eq!(slot.face_count(), 1);
        assert_eq!(slot.format(), MeshExportFormat::Glb);

        let mut bad_idxs = [0_u32, 1, 3];
        assert!(
            TriplaneMesh3dSlot::new(
                MeshExportFormat::Ply,
                2,
                2,
                3,
                1,
                &triplanes,
                &mut verts,
                &mut bad_idxs,
            )
            .is_err()
        );

        let svg = SvgGrammarConstraint::default_sanitized();
        svg.validate_element_attr("path", "d").expect("safe path");
        assert!(svg.validate_element_attr("script", "d").is_err());
        assert!(svg.validate_element_attr("path", "onclick").is_err());

        let mut bad_svg = svg.clone();
        bad_svg.allowed_elements.push("script".to_owned());
        assert!(bad_svg.validate().is_err());

        let mut href_svg = svg;
        href_svg.allowed_attributes.push("xlink:href".to_owned());
        assert!(href_svg.validate().is_err());
    }
}
