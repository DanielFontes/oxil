//! `cxx` FFI bridge for FITQ v1.0 / `oQh` v2 native Metal trellis kernels.

#[allow(unsafe_code, clippy::too_many_arguments, clippy::similar_names)]
#[cxx::bridge(namespace = "oxil::bridge")]
pub(crate) mod raw_fitq {
    unsafe extern "C++" {
        include!("bridge.hpp");
        include!("kernels_fitq.hpp");

        type MlxArray = crate::ffi::raw::MlxArray;
        type MlxArrayPair = crate::ffi::raw::MlxArrayPair;

        fn op_fitq_repack_tiles(
            canonical_words: &MlxArray,
            n_rows: i32,
            k_cols: i32,
            code_id: i32,
        ) -> Result<UniquePtr<MlxArray>>;

        fn op_fitq_rotate_in(
            x: &MlxArray,
            isign: &MlxArray,
            has_isign: bool,
            rot_in: i32,
        ) -> Result<UniquePtr<MlxArrayPair>>;

        fn op_fitq_decode_int8row(
            q: &MlxArray,
            rscale: &MlxArray,
            indices: &MlxArray,
        ) -> Result<UniquePtr<MlxArray>>;

        fn op_fitq_decode_packedrow(
            words: &MlxArray,
            rscale: &MlxArray,
            indices: &MlxArray,
            cols: i32,
            code_id: i32,
        ) -> Result<UniquePtr<MlxArray>>;

        fn op_trellis_qmv(
            x: &MlxArray,
            words: &MlxArray,
            rscale: &MlxArray,
            isign: &MlxArray,
            has_isign: bool,
            osign: &MlxArray,
            has_osign: bool,
            n_rows: i32,
            k_cols: i32,
            code_id: i32,
            rot_in: i32,
            rot_out: i32,
        ) -> Result<UniquePtr<MlxArray>>;

        fn op_trellis_gemm(
            x: &MlxArray,
            words: &MlxArray,
            rscale: &MlxArray,
            isign: &MlxArray,
            has_isign: bool,
            osign: &MlxArray,
            has_osign: bool,
            n_rows: i32,
            k_cols: i32,
            code_id: i32,
            rot_in: i32,
            rot_out: i32,
        ) -> Result<UniquePtr<MlxArray>>;

        fn op_fitq_plain8_qmv(
            x: &MlxArray,
            q: &MlxArray,
            rscale: &MlxArray,
            isign: &MlxArray,
            has_isign: bool,
            osign: &MlxArray,
            has_osign: bool,
            rot_in: i32,
            rot_out: i32,
        ) -> Result<UniquePtr<MlxArray>>;

        fn op_fitq_plain8_gemm(
            x: &MlxArray,
            q: &MlxArray,
            rscale: &MlxArray,
            isign: &MlxArray,
            has_isign: bool,
            osign: &MlxArray,
            has_osign: bool,
            rot_in: i32,
            rot_out: i32,
        ) -> Result<UniquePtr<MlxArray>>;

        fn op_trellis_moe_routed_decode(
            x: &MlxArray,
            router_logits: &MlxArray,
            shared_out: &MlxArray,
            shared_gate_logit: &MlxArray,
            gu_words: &MlxArray,
            gu_rscale: &MlxArray,
            gu_isign: &MlxArray,
            gu_osign: &MlxArray,
            gu_expert_codes: &MlxArray,
            gu_word_offsets: &MlxArray,
            dn_words: &MlxArray,
            dn_rscale: &MlxArray,
            dn_isign: &MlxArray,
            dn_osign: &MlxArray,
            dn_expert_codes: &MlxArray,
            dn_word_offsets: &MlxArray,
            spec: &[i32],
        ) -> Result<UniquePtr<MlxArray>>;

        fn op_trellis_moe_prefill(
            sorted_x: &MlxArray,
            sorted_idx: &MlxArray,
            words: &MlxArray,
            rscale: &MlxArray,
            isign: &MlxArray,
            osign: &MlxArray,
            expert_codes: &MlxArray,
            word_offsets: &MlxArray,
            spec: &[i32],
        ) -> Result<UniquePtr<MlxArray>>;
    }
}
