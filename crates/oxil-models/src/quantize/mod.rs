//! Production Apple Silicon Metal 4 quantization pipelines shared by `oxil quantize` and `oxil-bench`.

mod cal;
mod fitq_driver;
mod m5_fitq;
mod m5_q3;
mod m5_ultra;
mod m5_ultra_ops;
mod qwen4_ultra;
mod qwen4_ultra_vq;
mod shard_io;

pub use cal::{
    M5CalBlock, M5CalDataset, M5FitqProfile, M5LayerFitqSpec, default_m5_48gb_profile,
    load_m5_cal_dataset,
};
pub use fitq_driver::{FitqQuantOpts, FitqQuantSummary, run_fitq_quant};
pub use m5_q3::run_mistral5_quant_q3;
pub use shard_io::decode_mxfp4_pair;
