//! Integration tests covering M12 sharded `SafeTensors`, `PipelineManifest`, `ExecutionContext`
//! attachments, IPC framing headers, `QoE`, CAD/DFM, and vertical contracts.

use jero_core::{
    AudioWaveformBuffer, DenoisingStepSchedule, DepthMapBuffer, ExecutionContext, FeatureDtype,
    LatentTensor2d, MemoryFootprintProfile, ModelWeights, PdeGridSlotHeader, PdeGridTensor,
    RvqCodebookSlot, ShardedSafeTensors, ShardedSafeTensorsIndex, SparseGraphSlotHeader,
    SparseGraphView, SvgGrammarConstraint, TokenClassLogits,
};

fn build_raw_safetensors(header_json: &str, payload: &[u8]) -> Vec<u8> {
    let header_bytes = header_json.as_bytes();
    let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(header_bytes);
    out.extend_from_slice(payload);
    out
}

#[test]
fn sharded_safetensors_index_lookup_and_security_rejections() {
    let shard1 = build_raw_safetensors(
        r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#,
        &[0_u8; 8],
    );
    let shard2 = build_raw_safetensors(
        r#"{"b":{"dtype":"F16","shape":[4],"data_offsets":[0,8]}}"#,
        &[0x3C_u8; 8],
    );
    let index_json = r#"{
        "metadata": {"total_size": 16},
        "weight_map": {
            "a": "model-00001-of-00002.safetensors",
            "b": "model-00002-of-00002.safetensors"
        }
    }"#;

    let sharded = ShardedSafeTensors::from_bytes_by_name(
        index_json.as_bytes(),
        &[
            ("model-00001-of-00002.safetensors", &shard1),
            ("model-00002-of-00002.safetensors", &shard2),
        ],
    )
    .expect("valid sharded safetensors");
    assert_eq!(sharded.tensor_count(), 2);
    assert_eq!(sharded.total_weight_bytes(), 16);
    assert_eq!(sharded.tensor("a").expect("tensor a").byte_len(), 8);
    assert_eq!(sharded.tensor("b").expect("tensor b").byte_len(), 8);
    assert!(sharded.contains_tensor("a"));
    assert!(!sharded.contains_tensor("missing"));

    // Reject traversal, absolute path, backslash, duplicate keys, missing shards, bad total_size
    for bad_path in [
        "../escape.safetensors",
        "/abs/model.safetensors",
        r"sub\model.safetensors",
        "sub/model.safetensors",
        ".",
        "..",
    ] {
        let bad_idx = format!(r#"{{"weight_map":{{"a":"{bad_path}"}}}}"#);
        assert!(
            ShardedSafeTensorsIndex::from_json_str(&bad_idx).is_err(),
            "must reject unsafe path {bad_path}"
        );
    }

    let dup_key = r#"{"weight_map":{"a":"s1.safetensors","a":"s2.safetensors"}}"#;
    assert!(ShardedSafeTensorsIndex::from_json_str(dup_key).is_err());

    assert!(
        ShardedSafeTensors::from_bytes_by_name(
            index_json.as_bytes(),
            &[("model-00001-of-00002.safetensors", &shard1)],
        )
        .is_err()
    );

    let bad_total = r#"{
        "metadata": {"total_size": 999},
        "weight_map": {"a": "s1.safetensors"}
    }"#;
    assert!(
        ShardedSafeTensors::from_bytes_by_name(
            bad_total.as_bytes(),
            &[("s1.safetensors", &shard1)]
        )
        .is_err()
    );

    // Reject duplicate shard buffers
    assert!(
        ShardedSafeTensors::from_bytes_by_name(
            r#"{"weight_map":{"a":"s1.safetensors"}}"#.as_bytes(),
            &[("s1.safetensors", &shard1), ("s1.safetensors", &shard1)],
        )
        .is_err()
    );
}

#[test]
fn execution_context_attachments_and_ipc_headers() {
    let prompt = [1_u32, 2];
    let mut logits = [0.0_f32; 4];
    let mut kv = [0.0_f32; 8];
    let pcm = [0.0_f32; 4];
    let codes = [0_u32, 1, 2, 3];
    let lat2 = [0.1_f32; 8];
    let depth = [1.0_f32; 4];
    let tc_logits = [0.2_f32; 6];
    let row_ptr = [0_u32, 1, 2];
    let col_idx = [1_u32, 0];
    let node_feats = [1.0_f32; 4];
    let pde_vals = [0.0_f32; 8];

    let ctx = ExecutionContext::new(&prompt, 8, &mut logits, &mut kv)
        .expect("ctx")
        .with_audio_waveform(AudioWaveformBuffer::from_slice(16_000, 2, &pcm).expect("wav"))
        .with_rvq_codebook(RvqCodebookSlot::from_slice(2, 8, 2, &codes).expect("rvq"))
        .with_denoising_schedule(DenoisingStepSchedule::new(0, 10, 500.0, 1.0, 5.0).expect("sched"))
        .expect("attach sched")
        .with_latent_2d(LatentTensor2d::from_slice(2, 2, 2, &lat2).expect("lat2"))
        .with_svg_grammar(SvgGrammarConstraint::default_sanitized())
        .expect("attach svg")
        .with_depth_map(DepthMapBuffer::new(2, 2, 0.0, 5.0, &depth).expect("depth"))
        .with_token_class_logits(TokenClassLogits::new(2, 3, &tc_logits).expect("tc"))
        .with_sparse_graph(
            SparseGraphView::from_csr(2, &row_ptr, &col_idx, &node_feats, 2, None, 0).expect("csr"),
        )
        .with_pde_grid(
            PdeGridTensor::new([2, 2, 1], 2, [0.5, 0.5, 1.0], 0.01, &pde_vals).expect("pde"),
        );

    assert!(ctx.audio_waveform().is_some());
    assert!(ctx.rvq_codebook().is_some());
    assert!(ctx.denoising_schedule().is_some());
    assert!(ctx.latent_2d().is_some());
    assert!(ctx.svg_grammar().is_some());
    assert!(ctx.depth_map().is_some());
    assert!(ctx.token_class_logits().is_some());
    assert!(ctx.sparse_graph().is_some());
    assert!(ctx.pde_grid().is_some());

    let graph_hdr =
        SparseGraphSlotHeader::new(0, FeatureDtype::F32, 2, 2, 2, 0).expect("graph hdr");
    graph_hdr.validate().expect("valid graph hdr");
    assert_eq!(graph_hdr.payload_bytes, ((3 + 2) * 4) + (2 * 2 * 4));

    let pde_hdr = PdeGridSlotHeader::new(FeatureDtype::F16, [4, 4, 1], 3, [0.1, 0.1, 1.0], 0.05)
        .expect("pde hdr");
    pde_hdr.validate().expect("valid pde hdr");
    assert_eq!(pde_hdr.payload_bytes, 4 * 4 * 3 * 2);

    let stage0 = [MemoryFootprintProfile {
        weight_bytes: 100,
        kv_bytes: 20,
        total_required_bytes: 120,
        peak_resident_bytes: 120,
    }];
    let stage1 = [MemoryFootprintProfile {
        weight_bytes: 300,
        kv_bytes: 0,
        total_required_bytes: 300,
        peak_resident_bytes: 300,
    }];
    let summary =
        MemoryFootprintProfile::aggregate_pipeline_stages(&[&stage0, &stage1]).expect("summary");
    assert_eq!(summary.co_resident_bytes, 420);
    assert_eq!(summary.peak_staged_bytes, 300);
}

#[cfg(unix)]
#[test]
fn sharded_index_rejects_symlinks_and_missing_files() {
    let dir = std::env::temp_dir().join(format!("jero-core-m12-symlink-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let target = dir.join("real.safetensors");
    std::fs::write(&target, b"stub").expect("write target");
    let link = dir.join("model-00001-of-00001.safetensors");
    std::os::unix::fs::symlink(&target, &link).expect("create symlink");

    let idx = ShardedSafeTensorsIndex::from_json_str(
        r#"{"weight_map":{"a":"model-00001-of-00001.safetensors"}}"#,
    )
    .expect("valid index");
    assert!(idx.validate_shard_dir(&dir).is_err());

    let missing_idx =
        ShardedSafeTensorsIndex::from_json_str(r#"{"weight_map":{"a":"missing.safetensors"}}"#)
            .expect("valid index");
    assert!(missing_idx.validate_shard_dir(&dir).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}
