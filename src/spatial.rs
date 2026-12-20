//! Dense spatial vision, OCR, token classification, sparse graph (CSR/COO), and PDE grid
//! attachments for [`crate::ExecutionContext`].

use core::mem::{size_of, size_of_val};

use serde::{Deserialize, Serialize};

use crate::error::K3Error;
use crate::multimodal::{bounds_err, checked_product_u32, validate_finite_f32_slice};

/// Maximum permitted node or edge count for a [`SparseGraphView`].
pub const MAX_SPARSE_GRAPH_ELEMENTS: usize = 64 * 1024 * 1024;

/// Maximum permitted grid element count for a [`PdeGridTensor`].
pub const MAX_PDE_GRID_ELEMENTS: usize = 64 * 1024 * 1024;

/// Axis-aligned object detection bounding box (`x1 <= x2 <= image_width`, `y1 <= y2 <= image_height`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DetectionBox {
    /// Class identifier predicted by the detector (e.g. YOLO / RT-DETR).
    pub class_id: u32,
    /// Calibrated detection confidence score in `[0.0, 1.0]`.
    pub score: f32,
    /// Inclusive left X pixel coordinate.
    pub x1: u32,
    /// Inclusive top Y pixel coordinate.
    pub y1: u32,
    /// Exclusive or inclusive right X pixel coordinate (`>= x1`, `<= image_width`).
    pub x2: u32,
    /// Exclusive or inclusive bottom Y pixel coordinate (`>= y1`, `<= image_height`).
    pub y2: u32,
    /// Source image width in pixels (`> 0`).
    pub image_width: u32,
    /// Source image height in pixels (`> 0`).
    pub image_height: u32,
}

impl DetectionBox {
    /// Validates box ordering, coordinate bounds, and calibrated confidence score.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if image dimensions are zero, coordinates are
    /// inverted or out of bounds, or `score` is non-finite or outside `[0.0, 1.0]`.
    pub fn validate(&self) -> Result<(), K3Error> {
        if self.image_width == 0 || self.image_height == 0 {
            return Err(bounds_err(
                "detection_box",
                0,
                0,
                0,
                "image_width and image_height must be non-zero",
            ));
        }
        if self.x1 > self.x2 || self.x2 > self.image_width {
            return Err(bounds_err(
                "detection_box",
                0,
                0,
                0,
                format!(
                    "invalid X range [{}..{}] for image_width {}",
                    self.x1, self.x2, self.image_width
                ),
            ));
        }
        if self.y1 > self.y2 || self.y2 > self.image_height {
            return Err(bounds_err(
                "detection_box",
                0,
                0,
                0,
                format!(
                    "invalid Y range [{}..{}] for image_height {}",
                    self.y1, self.y2, self.image_height
                ),
            ));
        }
        if !(self.score.is_finite() && (0.0..=1.0).contains(&self.score)) {
            return Err(bounds_err(
                "detection_box",
                0,
                size_of::<f32>(),
                size_of::<f32>(),
                format!(
                    "detection score ({}) must be finite in [0.0, 1.0]",
                    self.score
                ),
            ));
        }
        Ok(())
    }
}

/// Interactive segmentation mask prompt (e.g. SAM 2) with foreground/background points, optional
/// box prompt, and finite dense mask buffer.
#[derive(Debug)]
pub struct SegmentationMaskPrompt<'a> {
    image_width: u32,
    image_height: u32,
    points: &'a [(u32, u32, u32)],
    box_prompt: Option<DetectionBox>,
    mask: &'a [f32],
}

impl<'a> SegmentationMaskPrompt<'a> {
    /// Constructs and validates a segmentation mask prompt.
    ///
    /// Each point tuple is `(x, y, label)` where `label` is `0` (background) or `1` (foreground).
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if image dimensions are zero or overflow, any point
    /// is out of image bounds or has `label > 1`, `box_prompt` is invalid or mismatches image
    /// dimensions, or `mask` mismatches `image_width * image_height` or contains non-finite values.
    pub fn new(
        image_width: u32,
        image_height: u32,
        points: &'a [(u32, u32, u32)],
        box_prompt: Option<DetectionBox>,
        mask: &'a [f32],
    ) -> Result<Self, K3Error> {
        let expected_mask = checked_product_u32("segmentation_mask", &[image_width, image_height])?;
        if mask.len() != expected_mask {
            return Err(bounds_err(
                "segmentation_mask",
                0,
                expected_mask.saturating_mul(size_of::<f32>()),
                size_of_val(mask),
                format!(
                    "mask length {} does not match {image_width}x{image_height} ({expected_mask})",
                    mask.len()
                ),
            ));
        }
        validate_finite_f32_slice("segmentation_mask", mask)?;
        for (idx, &(x, y, label)) in points.iter().enumerate() {
            if x >= image_width || y >= image_height || label > 1 {
                return Err(bounds_err(
                    "segmentation_mask.points",
                    idx,
                    size_of::<(u32, u32, u32)>(),
                    size_of_val(points),
                    format!(
                        "invalid prompt point ({x}, {y}, label={label}) at index {idx} for {image_width}x{image_height}"
                    ),
                ));
            }
        }
        if let Some(b) = box_prompt {
            b.validate()?;
            if b.image_width != image_width || b.image_height != image_height {
                return Err(bounds_err(
                    "segmentation_mask.box_prompt",
                    0,
                    0,
                    0,
                    "box_prompt image dimensions do not match segmentation mask dimensions",
                ));
            }
        }
        Ok(Self {
            image_width,
            image_height,
            points,
            box_prompt,
            mask,
        })
    }

    /// Returns `(image_width, image_height)`.
    #[must_use]
    pub const fn dims(&self) -> (u32, u32) {
        (self.image_width, self.image_height)
    }

    /// Returns the prompt point tuples `(x, y, label)`.
    #[must_use]
    pub const fn points(&self) -> &'a [(u32, u32, u32)] {
        self.points
    }

    /// Returns the optional box prompt.
    #[must_use]
    pub const fn box_prompt(&self) -> Option<DetectionBox> {
        self.box_prompt
    }

    /// Returns the validated dense mask slice.
    #[must_use]
    pub const fn mask(&self) -> &'a [f32] {
        self.mask
    }
}

/// Bounded dense monocular depth map buffer (e.g. Depth Anything V2).
#[derive(Debug)]
pub struct DepthMapBuffer<'a> {
    width: u32,
    height: u32,
    min_depth: f32,
    max_depth: f32,
    values: &'a [f32],
}

impl<'a> DepthMapBuffer<'a> {
    /// Constructs and validates a read-only depth map buffer.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if dimensions are zero or overflow, `values.len()`
    /// mismatches `width * height`, depth range bounds are invalid/non-finite, or any depth value
    /// is non-finite or outside `[min_depth, max_depth]`.
    pub fn new(
        width: u32,
        height: u32,
        min_depth: f32,
        max_depth: f32,
        values: &'a [f32],
    ) -> Result<Self, K3Error> {
        let expected = checked_product_u32("depth_map", &[width, height])?;
        if values.len() != expected {
            return Err(bounds_err(
                "depth_map",
                0,
                expected.saturating_mul(size_of::<f32>()),
                size_of_val(values),
                format!(
                    "depth_map length {} does not match {width}x{height} ({expected})",
                    values.len()
                ),
            ));
        }
        if !(min_depth.is_finite()
            && max_depth.is_finite()
            && min_depth >= 0.0
            && min_depth <= max_depth)
        {
            return Err(bounds_err(
                "depth_map",
                0,
                size_of::<f32>(),
                size_of_val(values),
                format!("invalid depth range [{min_depth}, {max_depth}]"),
            ));
        }
        for (idx, &d) in values.iter().enumerate() {
            if !(d.is_finite() && d >= min_depth && d <= max_depth) {
                return Err(bounds_err(
                    "depth_map",
                    idx.saturating_mul(size_of::<f32>()),
                    size_of::<f32>(),
                    size_of_val(values),
                    format!(
                        "depth value ({d}) at index {idx} is non-finite or outside [{min_depth}, {max_depth}]"
                    ),
                ));
            }
        }
        Ok(Self {
            width,
            height,
            min_depth,
            max_depth,
            values,
        })
    }

    /// Returns `(width, height)`.
    #[must_use]
    pub const fn dims(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Returns `(min_depth, max_depth)`.
    #[must_use]
    pub const fn depth_range(&self) -> (f32, f32) {
        (self.min_depth, self.max_depth)
    }

    /// Returns the validated depth values.
    #[must_use]
    pub const fn values(&self) -> &'a [f32] {
        self.values
    }
}

/// Recognized OCR text span anchored to image pixel coordinates and character offsets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OcrSpan {
    /// Recognized UTF-8 text content.
    pub text: String,
    /// Calibrated recognition confidence score in `[0.0, 1.0]`.
    pub confidence: f32,
    /// Inclusive starting character offset within the document/page stream.
    pub char_start: u32,
    /// Exclusive ending character offset (`>= char_start`).
    pub char_end: u32,
    /// Bounding box left X coordinate.
    pub x1: u32,
    /// Bounding box top Y coordinate.
    pub y1: u32,
    /// Bounding box right X coordinate (`>= x1`, `<= image_width`).
    pub x2: u32,
    /// Bounding box bottom Y coordinate (`>= y1`, `<= image_height`).
    pub y2: u32,
    /// Source page/image width in pixels (`> 0`).
    pub image_width: u32,
    /// Source page/image height in pixels (`> 0`).
    pub image_height: u32,
    /// Zero-based page index.
    pub page_index: u32,
}

impl OcrSpan {
    /// Validates span offsets, bounding box ordering, and finite confidence in `[0.0, 1.0]`.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if offsets/coordinates are inverted or out of bounds
    /// or `confidence` is outside `[0.0, 1.0]` / non-finite.
    pub fn validate(&self) -> Result<(), K3Error> {
        if self.char_start > self.char_end {
            return Err(bounds_err(
                "ocr_span",
                0,
                0,
                0,
                format!(
                    "char_start ({}) exceeds char_end ({})",
                    self.char_start, self.char_end
                ),
            ));
        }
        let bbox = DetectionBox {
            class_id: 0,
            score: self.confidence,
            x1: self.x1,
            y1: self.y1,
            x2: self.x2,
            y2: self.y2,
            image_width: self.image_width,
            image_height: self.image_height,
        };
        bbox.validate()
    }
}

/// Zero-copy per-token classification logits buffer (`[token_count, num_labels]`) for NER/PII
/// tagging and extractive QA spans.
#[derive(Debug)]
pub struct TokenClassLogits<'a> {
    token_count: u32,
    num_labels: u32,
    logits: &'a [f32],
}

impl<'a> TokenClassLogits<'a> {
    /// Constructs a validated token-classification logits view.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if dimensions are zero or overflow, slice length
    /// mismatches `token_count * num_labels`, or any logit is non-finite.
    pub fn new(token_count: u32, num_labels: u32, logits: &'a [f32]) -> Result<Self, K3Error> {
        let expected = checked_product_u32("token_class_logits", &[token_count, num_labels])?;
        if logits.len() != expected {
            return Err(bounds_err(
                "token_class_logits",
                0,
                expected.saturating_mul(size_of::<f32>()),
                size_of_val(logits),
                format!(
                    "logits length {} does not match {token_count}x{num_labels} ({expected})",
                    logits.len()
                ),
            ));
        }
        validate_finite_f32_slice("token_class_logits", logits)?;
        Ok(Self {
            token_count,
            num_labels,
            logits,
        })
    }

    /// Returns `(token_count, num_labels)`.
    #[must_use]
    pub const fn dims(&self) -> (u32, u32) {
        (self.token_count, self.num_labels)
    }

    /// Validates that `label_id < self.num_labels`.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if `label_id >= num_labels`.
    pub fn validate_label_id(&self, label_id: u32) -> Result<(), K3Error> {
        if label_id >= self.num_labels {
            return Err(bounds_err(
                "token_class_logits",
                0,
                size_of::<f32>(),
                size_of_val(self.logits),
                format!(
                    "label_id {label_id} out of range for num_labels={}",
                    self.num_labels
                ),
            ));
        }
        Ok(())
    }

    /// Returns the logits slice for a single `token_index`.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if `token_index >= token_count`.
    pub fn token_logits(&self, token_index: u32) -> Result<&'a [f32], K3Error> {
        if token_index >= self.token_count {
            return Err(bounds_err(
                "token_class_logits",
                0,
                size_of::<f32>(),
                size_of_val(self.logits),
                format!(
                    "token_index {token_index} out of range for token_count={}",
                    self.token_count
                ),
            ));
        }
        let cols = self.num_labels as usize;
        let start = (token_index as usize) * cols;
        Ok(&self.logits[start..start + cols])
    }

    /// Returns `(label_id, max_logit)` for `token_index`.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if `token_index >= token_count`.
    pub fn argmax_label(&self, token_index: u32) -> Result<(u32, f32), K3Error> {
        let row = self.token_logits(token_index)?;
        let mut best_idx = 0_u32;
        let mut best_val = row[0];
        for (i, &val) in row.iter().enumerate().skip(1) {
            if val > best_val {
                best_val = val;
                best_idx = u32::try_from(i).unwrap_or(u32::MAX);
            }
        }
        Ok((best_idx, best_val))
    }
}

/// Sparse adjacency encoding for [`SparseGraphView`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum SparseGraphFormat {
    /// Compressed Sparse Row (`row_ptr[0..=num_nodes]`, `col_idx[0..num_edges]`).
    Csr = 0,
    /// Coordinate list (`src_idx[0..num_edges]`, `dst_idx[0..num_edges]`).
    Coo = 1,
}

/// Zero-copy validated CSR or COO sparse graph view with `u32` node and edge indices.
#[derive(Debug)]
pub struct SparseGraphView<'a> {
    format: SparseGraphFormat,
    num_nodes: u32,
    row_ptr_or_src: &'a [u32],
    col_or_dst: &'a [u32],
    node_features: &'a [f32],
    node_feature_dim: u32,
    edge_features: Option<&'a [f32]>,
    edge_feature_dim: u32,
}

impl<'a> SparseGraphView<'a> {
    /// Constructs and validates a CSR sparse graph view.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if `num_nodes == 0`, `row_ptr.len() != num_nodes + 1`,
    /// `row_ptr[0] != 0`, `row_ptr` is non-monotonic, `*row_ptr.last() != col_idx.len()`, any
    /// column index is `>= num_nodes`, or node/edge feature lengths mismatch or contain non-finite values.
    #[allow(clippy::too_many_arguments)]
    pub fn from_csr(
        num_nodes: u32,
        row_ptr: &'a [u32],
        col_idx: &'a [u32],
        node_features: &'a [f32],
        node_feature_dim: u32,
        edge_features: Option<&'a [f32]>,
        edge_feature_dim: u32,
    ) -> Result<Self, K3Error> {
        validate_csr_topology(num_nodes, row_ptr, col_idx)?;
        let edge_count_u32 = u32::try_from(col_idx.len()).map_err(|_| {
            bounds_err(
                "sparse_graph.csr",
                0,
                usize::MAX,
                size_of_val(col_idx),
                "edge count overflows u32",
            )
        })?;
        validate_graph_features(
            num_nodes,
            edge_count_u32,
            node_features,
            node_feature_dim,
            edge_features,
            edge_feature_dim,
        )?;
        Ok(Self {
            format: SparseGraphFormat::Csr,
            num_nodes,
            row_ptr_or_src: row_ptr,
            col_or_dst: col_idx,
            node_features,
            node_feature_dim,
            edge_features,
            edge_feature_dim,
        })
    }

    /// Constructs and validates a COO sparse graph view.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if `num_nodes == 0`, `src_idx.len() != dst_idx.len()`,
    /// any index is `>= num_nodes`, edge count exceeds bounds, or feature arrays fail validation.
    #[allow(clippy::too_many_arguments)]
    pub fn from_coo(
        num_nodes: u32,
        src_idx: &'a [u32],
        dst_idx: &'a [u32],
        node_features: &'a [f32],
        node_feature_dim: u32,
        edge_features: Option<&'a [f32]>,
        edge_feature_dim: u32,
    ) -> Result<Self, K3Error> {
        if num_nodes == 0 {
            return Err(bounds_err(
                "sparse_graph.coo",
                0,
                0,
                0,
                "num_nodes must be non-zero",
            ));
        }
        if src_idx.len() != dst_idx.len() {
            return Err(bounds_err(
                "sparse_graph.coo",
                0,
                size_of_val(src_idx),
                size_of_val(dst_idx),
                format!(
                    "COO length mismatch: src_idx={} != dst_idx={}",
                    src_idx.len(),
                    dst_idx.len()
                ),
            ));
        }
        if src_idx.len() > MAX_SPARSE_GRAPH_ELEMENTS {
            return Err(bounds_err(
                "sparse_graph.coo",
                0,
                size_of_val(src_idx),
                MAX_SPARSE_GRAPH_ELEMENTS.saturating_mul(size_of::<u32>()),
                format!(
                    "edge count {} exceeds {MAX_SPARSE_GRAPH_ELEMENTS}",
                    src_idx.len()
                ),
            ));
        }
        let edge_count_u32 = u32::try_from(src_idx.len()).map_err(|_| {
            bounds_err(
                "sparse_graph.coo",
                0,
                usize::MAX,
                size_of_val(src_idx),
                "edge count overflows u32",
            )
        })?;
        for (i, (&s, &d)) in src_idx.iter().zip(dst_idx.iter()).enumerate() {
            if s >= num_nodes || d >= num_nodes {
                return Err(bounds_err(
                    "sparse_graph.coo",
                    i.saturating_mul(size_of::<u32>()),
                    size_of::<u32>(),
                    size_of_val(src_idx),
                    format!(
                        "COO edge ({s}, {d}) at index {i} out of bounds for num_nodes={num_nodes}"
                    ),
                ));
            }
        }
        validate_graph_features(
            num_nodes,
            edge_count_u32,
            node_features,
            node_feature_dim,
            edge_features,
            edge_feature_dim,
        )?;
        Ok(Self {
            format: SparseGraphFormat::Coo,
            num_nodes,
            row_ptr_or_src: src_idx,
            col_or_dst: dst_idx,
            node_features,
            node_feature_dim,
            edge_features,
            edge_feature_dim,
        })
    }

    /// Returns the sparse encoding format.
    #[must_use]
    pub const fn format(&self) -> SparseGraphFormat {
        self.format
    }

    /// Returns the node count (`num_nodes`).
    #[must_use]
    pub const fn num_nodes(&self) -> u32 {
        self.num_nodes
    }

    /// Returns the total edge count.
    #[must_use]
    pub const fn edge_count(&self) -> usize {
        self.col_or_dst.len()
    }

    /// Returns the per-node feature vector width.
    #[must_use]
    pub const fn node_feature_dim(&self) -> u32 {
        self.node_feature_dim
    }

    /// Returns the validated node feature buffer.
    #[must_use]
    pub const fn node_features(&self) -> &'a [f32] {
        self.node_features
    }

    /// Returns the optional edge feature buffer and width.
    #[must_use]
    pub const fn edge_features(&self) -> Option<(&'a [f32], u32)> {
        match self.edge_features {
            Some(buf) => Some((buf, self.edge_feature_dim)),
            None => None,
        }
    }

    /// Returns the outgoing neighbor slice for `node` in O(1) when encoded as CSR.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if the graph is not CSR-encoded or
    /// `node >= num_nodes`.
    pub fn neighbors_csr(&self, node: u32) -> Result<&'a [u32], K3Error> {
        if self.format != SparseGraphFormat::Csr {
            return Err(bounds_err(
                "sparse_graph.csr",
                0,
                0,
                0,
                "neighbors_csr requires CSR encoding",
            ));
        }
        if node >= self.num_nodes {
            return Err(bounds_err(
                "sparse_graph.csr",
                0,
                size_of::<u32>(),
                size_of_val(self.row_ptr_or_src),
                format!("node {node} out of bounds for num_nodes={}", self.num_nodes),
            ));
        }
        let n = node as usize;
        let start = self.row_ptr_or_src[n] as usize;
        let end = self.row_ptr_or_src[n + 1] as usize;
        Ok(&self.col_or_dst[start..end])
    }
}

fn validate_csr_topology(num_nodes: u32, row_ptr: &[u32], col_idx: &[u32]) -> Result<(), K3Error> {
    if num_nodes == 0 {
        return Err(bounds_err(
            "sparse_graph.csr",
            0,
            0,
            0,
            "num_nodes must be non-zero",
        ));
    }
    let expected_row_ptr = usize::try_from(num_nodes)
        .ok()
        .and_then(|n| n.checked_add(1))
        .ok_or_else(|| {
            bounds_err(
                "sparse_graph.csr",
                0,
                usize::MAX,
                size_of_val(row_ptr),
                "num_nodes + 1 overflows usize",
            )
        })?;
    if row_ptr.len() != expected_row_ptr {
        return Err(bounds_err(
            "sparse_graph.csr",
            0,
            expected_row_ptr.saturating_mul(size_of::<u32>()),
            size_of_val(row_ptr),
            format!(
                "row_ptr length {} must equal num_nodes + 1 ({expected_row_ptr})",
                row_ptr.len()
            ),
        ));
    }
    if col_idx.len() > MAX_SPARSE_GRAPH_ELEMENTS {
        return Err(bounds_err(
            "sparse_graph.csr",
            0,
            size_of_val(col_idx),
            MAX_SPARSE_GRAPH_ELEMENTS.saturating_mul(size_of::<u32>()),
            format!(
                "edge count {} exceeds {MAX_SPARSE_GRAPH_ELEMENTS}",
                col_idx.len()
            ),
        ));
    }
    if row_ptr[0] != 0 {
        return Err(bounds_err(
            "sparse_graph.csr",
            0,
            size_of::<u32>(),
            size_of_val(row_ptr),
            format!("CSR row_ptr[0] must be 0, got {}", row_ptr[0]),
        ));
    }
    for pair in row_ptr.windows(2) {
        if pair[1] < pair[0] {
            return Err(bounds_err(
                "sparse_graph.csr",
                0,
                size_of::<u32>(),
                size_of_val(row_ptr),
                format!("CSR row_ptr is non-monotonic: {} > {}", pair[0], pair[1]),
            ));
        }
    }
    let edge_count_u32 = u32::try_from(col_idx.len()).map_err(|_| {
        bounds_err(
            "sparse_graph.csr",
            0,
            usize::MAX,
            size_of_val(col_idx),
            "edge count overflows u32",
        )
    })?;
    let last_ptr = row_ptr[row_ptr.len() - 1];
    if last_ptr != edge_count_u32 {
        return Err(bounds_err(
            "sparse_graph.csr",
            0,
            size_of::<u32>(),
            size_of_val(row_ptr),
            format!(
                "CSR row_ptr end ({last_ptr}) does not match col_idx length ({edge_count_u32})"
            ),
        ));
    }
    for (i, &col) in col_idx.iter().enumerate() {
        if col >= num_nodes {
            return Err(bounds_err(
                "sparse_graph.csr",
                i.saturating_mul(size_of::<u32>()),
                size_of::<u32>(),
                size_of_val(col_idx),
                format!("CSR col_idx[{i}]={col} is out of bounds for num_nodes={num_nodes}"),
            ));
        }
    }
    Ok(())
}

fn validate_graph_features(
    num_nodes: u32,
    edge_count: u32,
    node_features: &[f32],
    node_feature_dim: u32,
    edge_features: Option<&[f32]>,
    edge_feature_dim: u32,
) -> Result<(), K3Error> {
    let expected_nodes =
        checked_product_u32("sparse_graph.node_features", &[num_nodes, node_feature_dim])?;
    if node_features.len() != expected_nodes {
        return Err(bounds_err(
            "sparse_graph.node_features",
            0,
            expected_nodes.saturating_mul(size_of::<f32>()),
            size_of_val(node_features),
            format!(
                "node_features length {} does not match {num_nodes}x{node_feature_dim} ({expected_nodes})",
                node_features.len()
            ),
        ));
    }
    validate_finite_f32_slice("sparse_graph.node_features", node_features)?;

    if let Some(ef) = edge_features {
        if edge_feature_dim == 0 {
            return Err(bounds_err(
                "sparse_graph.edge_features",
                0,
                0,
                size_of_val(ef),
                "edge_feature_dim must be non-zero when edge_features is provided",
            ));
        }
        let expected_edges = if edge_count == 0 {
            0
        } else {
            checked_product_u32(
                "sparse_graph.edge_features",
                &[edge_count, edge_feature_dim],
            )?
        };
        if ef.len() != expected_edges {
            return Err(bounds_err(
                "sparse_graph.edge_features",
                0,
                expected_edges.saturating_mul(size_of::<f32>()),
                size_of_val(ef),
                format!(
                    "edge_features length {} does not match {edge_count}x{edge_feature_dim} ({expected_edges})",
                    ef.len()
                ),
            ));
        }
        validate_finite_f32_slice("sparse_graph.edge_features", ef)?;
    }
    Ok(())
}

/// Bounded gridded PDE neural operator tensor (`[channels, nx, ny, nz]`, set `nz = 1` for 2D).
#[derive(Debug)]
pub struct PdeGridTensor<'a> {
    axis_dims: [u32; 3],
    channels: u32,
    dx: [f32; 3],
    dt: f32,
    values: &'a [f32],
}

impl<'a> PdeGridTensor<'a> {
    /// Constructs and validates a [`PdeGridTensor`].
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if any axis or channel count is zero, the product
    /// overflows or exceeds [`MAX_PDE_GRID_ELEMENTS`], `values.len()` mismatches, spacing `dx` is
    /// non-positive/non-finite, `dt` is negative/non-finite, or any field value is non-finite.
    pub fn new(
        axis_dims: [u32; 3],
        channels: u32,
        dx: [f32; 3],
        dt: f32,
        values: &'a [f32],
    ) -> Result<Self, K3Error> {
        let expected = checked_product_u32(
            "pde_grid",
            &[channels, axis_dims[0], axis_dims[1], axis_dims[2]],
        )?;
        if expected > MAX_PDE_GRID_ELEMENTS {
            return Err(bounds_err(
                "pde_grid",
                0,
                expected.saturating_mul(size_of::<f32>()),
                MAX_PDE_GRID_ELEMENTS.saturating_mul(size_of::<f32>()),
                format!("pde_grid element count {expected} exceeds {MAX_PDE_GRID_ELEMENTS}"),
            ));
        }
        if values.len() != expected {
            return Err(bounds_err(
                "pde_grid",
                0,
                expected.saturating_mul(size_of::<f32>()),
                size_of_val(values),
                format!(
                    "pde_grid length {} does not match {channels}x{axis_dims:?} ({expected})",
                    values.len()
                ),
            ));
        }
        for (axis, &spacing) in dx.iter().enumerate() {
            if !(spacing.is_finite() && spacing > 0.0) {
                return Err(bounds_err(
                    "pde_grid",
                    axis.saturating_mul(size_of::<f32>()),
                    size_of::<f32>(),
                    size_of_val(values),
                    format!("pde_grid spacing dx[{axis}] ({spacing}) must be finite and > 0.0"),
                ));
            }
        }
        if !(dt.is_finite() && dt >= 0.0) {
            return Err(bounds_err(
                "pde_grid",
                0,
                size_of::<f32>(),
                size_of_val(values),
                format!("pde_grid dt ({dt}) must be finite and >= 0.0"),
            ));
        }
        validate_finite_f32_slice("pde_grid", values)?;
        Ok(Self {
            axis_dims,
            channels,
            dx,
            dt,
            values,
        })
    }

    /// Returns `[nx, ny, nz]`.
    #[must_use]
    pub const fn axis_dims(&self) -> [u32; 3] {
        self.axis_dims
    }

    /// Returns channel count.
    #[must_use]
    pub const fn channels(&self) -> u32 {
        self.channels
    }

    /// Returns spatial step sizes `[dx, dy, dz]`.
    #[must_use]
    pub const fn dx(&self) -> [f32; 3] {
        self.dx
    }

    /// Returns time step size `dt`.
    #[must_use]
    pub const fn dt(&self) -> f32 {
        self.dt
    }

    /// Returns the validated field tensor slice.
    #[must_use]
    pub const fn values(&self) -> &'a [f32] {
        self.values
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vision_ocr_and_token_class_validation() {
        let b = DetectionBox {
            class_id: 3,
            score: 0.92,
            x1: 10,
            y1: 20,
            x2: 100,
            y2: 200,
            image_width: 640,
            image_height: 480,
        };
        b.validate().expect("valid box");
        let inverted = DetectionBox { x1: 200, ..b };
        assert!(inverted.validate().is_err());
        let bad_score = DetectionBox { score: 1.5, ..b };
        assert!(bad_score.validate().is_err());
        let nan_score = DetectionBox {
            score: f32::NAN,
            ..b
        };
        assert!(nan_score.validate().is_err());

        let mask = [0.5_f32; 16];
        let pts = [(1_u32, 2, 1), (3, 3, 0)];
        let seg = SegmentationMaskPrompt::new(4, 4, &pts, None, &mask).expect("valid mask");
        assert_eq!(seg.dims(), (4, 4));
        assert!(SegmentationMaskPrompt::new(4, 4, &[(4, 0, 1)], None, &mask).is_err());
        assert!(SegmentationMaskPrompt::new(4, 4, &[(0, 0, 2)], None, &mask).is_err());

        let depth = DepthMapBuffer::new(2, 2, 0.0, 10.0, &[1.0, 2.0, 3.0, 4.0]).expect("depth");
        assert_eq!(depth.dims(), (2, 2));
        assert!(DepthMapBuffer::new(2, 2, 0.0, 10.0, &[1.0, f32::NAN, 3.0, 4.0]).is_err());
        assert!(DepthMapBuffer::new(2, 2, 5.0, 2.0, &[2.0, 3.0, 4.0, 5.0]).is_err());

        let span = OcrSpan {
            text: "ok".to_owned(),
            confidence: 0.99,
            char_start: 0,
            char_end: 2,
            x1: 0,
            y1: 0,
            x2: 10,
            y2: 10,
            image_width: 32,
            image_height: 32,
            page_index: 0,
        };
        span.validate().expect("valid ocr");
        assert!(
            OcrSpan {
                char_start: 5,
                char_end: 2,
                ..span
            }
            .validate()
            .is_err()
        );

        let logits = [0.1_f32, 0.9, 0.2, 0.8, 0.3, 0.1];
        let tc = TokenClassLogits::new(2, 3, &logits).expect("valid logits");
        assert_eq!(tc.argmax_label(0).expect("tok 0").0, 1);
        assert_eq!(tc.argmax_label(1).expect("tok 1").0, 0);
        assert!(tc.validate_label_id(3).is_err());
        assert!(tc.token_logits(2).is_err());
    }

    #[test]
    fn sparse_graph_csr_coo_and_pde_grid_validation() {
        let row_ptr = [0_u32, 2, 3, 3];
        let col_idx = [1_u32, 2, 0];
        let node_feats = [1.0_f32; 6];
        let edge_feats = [0.5_f32; 3];
        let csr =
            SparseGraphView::from_csr(3, &row_ptr, &col_idx, &node_feats, 2, Some(&edge_feats), 1)
                .expect("valid csr");
        assert_eq!(csr.neighbors_csr(0).expect("node 0"), &[1, 2]);
        assert_eq!(csr.neighbors_csr(2).expect("node 2"), [0_u32; 0]);
        assert!(csr.neighbors_csr(3).is_err());

        // Non-monotonic row_ptr
        assert!(
            SparseGraphView::from_csr(3, &[0, 2, 1, 3], &col_idx, &node_feats, 2, None, 0).is_err()
        );
        // Non-zero start
        assert!(
            SparseGraphView::from_csr(3, &[1, 2, 3, 3], &col_idx, &node_feats, 2, None, 0).is_err()
        );
        // Dangling col_idx
        assert!(
            SparseGraphView::from_csr(3, &row_ptr, &[1, 3, 0], &node_feats, 2, None, 0).is_err()
        );
        // COO length mismatch
        assert!(SparseGraphView::from_coo(3, &[0, 1], &[2], &node_feats, 2, None, 0).is_err());
        // Valid COO
        let coo = SparseGraphView::from_coo(3, &[0, 1], &[1, 2], &node_feats, 2, None, 0)
            .expect("valid coo");
        assert_eq!(coo.edge_count(), 2);
        assert!(coo.neighbors_csr(0).is_err());

        let grid_vals = [0.0_f32; 2 * 2 * 2];
        let pde =
            PdeGridTensor::new([2, 2, 1], 2, [0.1, 0.1, 1.0], 0.01, &grid_vals).expect("valid pde");
        assert_eq!(pde.axis_dims(), [2, 2, 1]);
        assert!(PdeGridTensor::new([u32::MAX, 2, 2], 2, [0.1, 0.1, 0.1], 0.01, &[]).is_err());
        assert!(PdeGridTensor::new([2, 2, 1], 2, [0.0, 0.1, 1.0], 0.01, &grid_vals).is_err());
    }
}
