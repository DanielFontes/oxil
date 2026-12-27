//! GGML tensor quantization type registry, block geometry, and byte-size helpers.

use crate::ModelError;

/// Standard GGML quantization/storage type IDs matching upstream `enum ggml_type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum GgmlType {
    /// 32-bit IEEE float.
    F32 = 0,
    /// 16-bit IEEE float.
    F16 = 1,
    /// Legacy 4-bit symmetric block (32 weights).
    Q4_0 = 2,
    /// Legacy 4-bit asymmetric block (32 weights).
    Q4_1 = 3,
    /// Legacy 5-bit symmetric block (32 weights).
    Q5_0 = 6,
    /// Legacy 5-bit asymmetric block (32 weights).
    Q5_1 = 7,
    /// 8-bit symmetric block (32 weights, 34 bytes).
    Q8_0 = 8,
    /// 8-bit block with sum (32 weights, 36 bytes).
    Q8_1 = 9,
    /// 2-bit k-quant super-block (256 weights, 84 bytes).
    Q2K = 10,
    /// 3-bit k-quant super-block (256 weights, 110 bytes).
    Q3K = 11,
    /// 4-bit k-quant super-block (256 weights, 144 bytes).
    Q4K = 12,
    /// 5-bit k-quant super-block (256 weights, 176 bytes).
    Q5K = 13,
    /// 6-bit k-quant super-block (256 weights, 210 bytes).
    Q6K = 14,
    /// 8-bit k-quant intermediate block (256 weights, 292 bytes).
    Q8K = 15,
    /// 2.0625 bpw grid i-quant (256 weights, 66 bytes).
    Iq2Xxs = 16,
    /// 2.3125 bpw grid i-quant (256 weights, 74 bytes).
    Iq2Xs = 17,
    /// 3.0625 bpw grid i-quant (256 weights, 98 bytes).
    Iq3Xxs = 18,
    /// 1.5625 bpw ternary grid i-quant (256 weights, 50 bytes).
    Iq1S = 19,
    /// 4.5 bpw non-linear 4-bit block (32 weights, 18 bytes).
    Iq4Nl = 20,
    /// 3.4375 bpw grid i-quant (256 weights, 110 bytes).
    Iq3S = 21,
    /// 2.5625 bpw grid i-quant (256 weights, 82 bytes).
    Iq2S = 22,
    /// 4.25 bpw non-linear 4-bit super-block (256 weights, 136 bytes).
    Iq4Xs = 23,
    /// Signed 8-bit integer.
    I8 = 24,
    /// Signed 16-bit integer.
    I16 = 25,
    /// Signed 32-bit integer.
    I32 = 26,
    /// Signed 64-bit integer.
    I64 = 27,
    /// 64-bit IEEE float.
    F64 = 28,
    /// 1.75 bpw ternary grid i-quant (256 weights, 56 bytes).
    Iq1M = 29,
    /// 16-bit brain float (`BF16`).
    Bf16 = 30,
    /// Ternary 1.69 bpw block (256 weights, 54 bytes).
    Tq1_0 = 34,
    /// Ternary 2.06 bpw block (256 weights, 66 bytes).
    Tq2_0 = 35,
    /// OCP MXFP4 (32 weights, 17 bytes: 1-byte E8M0 + 16-byte nibbles).
    Mxfp4 = 39,
    /// FP8 E4M3 (1 byte per weight).
    F8E4M3 = 43,
}

impl GgmlType {
    /// Parses a raw GGUF `u32` type ID.
    pub fn from_u32(raw: u32) -> Result<Self, ModelError> {
        match raw {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            3 => Ok(Self::Q4_1),
            6 => Ok(Self::Q5_0),
            7 => Ok(Self::Q5_1),
            8 => Ok(Self::Q8_0),
            9 => Ok(Self::Q8_1),
            10 => Ok(Self::Q2K),
            11 => Ok(Self::Q3K),
            12 => Ok(Self::Q4K),
            13 => Ok(Self::Q5K),
            14 => Ok(Self::Q6K),
            15 => Ok(Self::Q8K),
            16 => Ok(Self::Iq2Xxs),
            17 => Ok(Self::Iq2Xs),
            18 => Ok(Self::Iq3Xxs),
            19 => Ok(Self::Iq1S),
            20 => Ok(Self::Iq4Nl),
            21 => Ok(Self::Iq3S),
            22 => Ok(Self::Iq2S),
            23 => Ok(Self::Iq4Xs),
            24 => Ok(Self::I8),
            25 => Ok(Self::I16),
            26 => Ok(Self::I32),
            27 => Ok(Self::I64),
            28 => Ok(Self::F64),
            29 => Ok(Self::Iq1M),
            30 => Ok(Self::Bf16),
            34 => Ok(Self::Tq1_0),
            35 => Ok(Self::Tq2_0),
            39 => Ok(Self::Mxfp4),
            43 => Ok(Self::F8E4M3),
            other => Err(ModelError::UnsupportedFormat(format!(
                "unknown GGUF ggml_type id {other}"
            ))),
        }
    }

    /// Returns the raw upstream `ggml_type` numeric ID.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    /// Returns the canonical GGML display name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q8_1 => "Q8_1",
            Self::Q2K => "Q2_K",
            Self::Q3K => "Q3_K",
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
            Self::Q8K => "Q8_K",
            Self::Iq2Xxs => "IQ2_XXS",
            Self::Iq2Xs => "IQ2_XS",
            Self::Iq3Xxs => "IQ3_XXS",
            Self::Iq1S => "IQ1_S",
            Self::Iq4Nl => "IQ4_NL",
            Self::Iq3S => "IQ3_S",
            Self::Iq2S => "IQ2_S",
            Self::Iq4Xs => "IQ4_XS",
            Self::I8 => "I8",
            Self::I16 => "I16",
            Self::I32 => "I32",
            Self::I64 => "I64",
            Self::F64 => "F64",
            Self::Iq1M => "IQ1_M",
            Self::Bf16 => "BF16",
            Self::Tq1_0 => "TQ1_0",
            Self::Tq2_0 => "TQ2_0",
            Self::Mxfp4 => "MXFP4",
            Self::F8E4M3 => "F8_E4M3",
        }
    }

    /// Number of scalar weights packed in a single GGML block (`qk`).
    #[must_use]
    pub const fn block_elements(self) -> usize {
        match self {
            Self::F32
            | Self::F16
            | Self::Bf16
            | Self::I8
            | Self::I16
            | Self::I32
            | Self::I64
            | Self::F64
            | Self::F8E4M3 => 1,
            Self::Q4_0
            | Self::Q4_1
            | Self::Q5_0
            | Self::Q5_1
            | Self::Q8_0
            | Self::Q8_1
            | Self::Iq4Nl
            | Self::Mxfp4 => 32,
            Self::Q2K
            | Self::Q3K
            | Self::Q4K
            | Self::Q5K
            | Self::Q6K
            | Self::Q8K
            | Self::Iq2Xxs
            | Self::Iq2Xs
            | Self::Iq3Xxs
            | Self::Iq1S
            | Self::Iq3S
            | Self::Iq2S
            | Self::Iq4Xs
            | Self::Iq1M
            | Self::Tq1_0
            | Self::Tq2_0 => 256,
        }
    }

    /// Byte size of one GGML block (`type_size`).
    #[must_use]
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::I8 | Self::F8E4M3 => 1,
            Self::F16 | Self::Bf16 | Self::I16 => 2,
            Self::F32 | Self::I32 => 4,
            Self::I64 | Self::F64 => 8,
            Self::Mxfp4 => 17,
            Self::Q4_0 | Self::Iq4Nl => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q8_1 => 36,
            Self::Iq1S => 50,
            Self::Tq1_0 => 54,
            Self::Iq1M => 56,
            Self::Iq2Xxs | Self::Tq2_0 => 66,
            Self::Iq2Xs => 74,
            Self::Iq2S => 82,
            Self::Q2K => 84,
            Self::Iq3Xxs => 98,
            Self::Q3K | Self::Iq3S => 110,
            Self::Iq4Xs => 136,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Q8K => 292,
        }
    }

    /// Returns `true` when OXIL has native zero-copy CPU reference + Metal GPU support.
    #[must_use]
    pub const fn is_oxil_supported(self) -> bool {
        matches!(
            self,
            Self::F32
                | Self::F16
                | Self::Bf16
                | Self::Q8_0
                | Self::Q4K
                | Self::Q5K
                | Self::Q6K
                | Self::Iq4Nl
                | Self::Iq4Xs
                | Self::Iq3S
                | Self::Iq3Xxs
                | Self::Iq2S
                | Self::Iq2Xs
                | Self::Iq2Xxs
                | Self::Iq1S
                | Self::Iq1M
                | Self::Mxfp4
        )
    }

    /// Returns `true` when this type is a quantized block format (not scalar float/int).
    #[must_use]
    pub const fn is_quantized(self) -> bool {
        self.block_elements() > 1
    }

    /// Computes exact byte length of a single row of `k` elements along GGML inner dim `ne[0]`.
    pub fn row_bytes(self, k: usize) -> Result<usize, ModelError> {
        let qk = self.block_elements();
        if !k.is_multiple_of(qk) {
            return Err(ModelError::InvalidShape(format!(
                "GGML {} row width {k} is not a multiple of block size {qk}",
                self.name()
            )));
        }
        (k / qk).checked_mul(self.block_bytes()).ok_or_else(|| {
            ModelError::InvalidShape(format!("GGML {} row bytes overflow for k={k}", self.name()))
        })
    }

    /// Computes exact total payload bytes for a GGML tensor whose dimensions are in GGML order
    /// (`ne[0]` = innermost / contiguous `K`, `ne[1]` = rows `N`, `ne[2]` = experts/depth, ...).
    pub fn tensor_bytes(self, ggml_dims: &[u64]) -> Result<u64, ModelError> {
        let Some(&first) = ggml_dims.first() else {
            return Ok(0);
        };
        let k = usize::try_from(first).map_err(|_| {
            ModelError::InvalidShape(format!("GGML inner dim {first} overflows usize"))
        })?;
        let row_b = u64::try_from(self.row_bytes(k)?)
            .map_err(|_| ModelError::InvalidShape("GGML row_bytes overflows u64".into()))?;
        let mut total = row_b;
        for &d in &ggml_dims[1..] {
            total = total.checked_mul(d).ok_or_else(|| {
                ModelError::InvalidShape(format!(
                    "GGML {} tensor byte length overflow for dims {ggml_dims:?}",
                    self.name()
                ))
            })?;
        }
        Ok(total)
    }
}
