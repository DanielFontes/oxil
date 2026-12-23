//! GPU-vs-FP32-CPU parity for the Mistral 5 MLX affine trunk and `switch_mlp` pipelines.

#[test]
fn mistral5_affine_all_widths_match_fp32_reference() {
    let worst = oxil_metal::mistral5::verify_affine();
    assert!(worst < 1e-3, "worst rel_l2 = {worst}");
}
