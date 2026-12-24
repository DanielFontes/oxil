//! `cxx` bridge for the direct packed-weight QGEMM route.

#[allow(unsafe_code, missing_docs)]
#[cxx::bridge(namespace = "oxil::metal")]
pub(crate) mod raw_qgemm {
    /// One parity or benchmark case.
    struct QgemmCase {
        m: u32,
        n: u32,
        k: u32,
        bits: u32,
        gs: u32,
        flags: u32,
        prefix_rows: u32,
        tail_start: u32,
        y_stride: u32,
        y_col_off: u32,
        x_off: u32,
        w_off: u32,
        route: u32,
        tn: u32,
        /// `0` = random logits, else output column `peak - 1` is forced to be the argmax.
        peak: u32,
    }

    unsafe extern "C++" {
        include!("oxil_qgemm.hpp");

        fn oxil_metal_qgemm_direct_supported() -> bool;
        fn oxil_metal_qgemm_case_parity(c: &QgemmCase) -> Result<f64>;
        fn oxil_metal_qgemm_case_argmax_ids(c: &QgemmCase) -> Result<Vec<u32>>;
        fn oxil_metal_qgemm_case_bench(c: &QgemmCase, concurrency: u32, iters: u32) -> Result<f64>;
    }
}
