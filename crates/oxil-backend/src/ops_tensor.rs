//! Tensor construction, shape transforms, indexing, casting, and elementwise ops on [`MlxBackend`].

use crate::error::BackendError;
use crate::ffi::raw;
use crate::ffi_extra::raw_extra;
use crate::tensor::Tensor;
use crate::types::TensorShape;
use crate::{MlxBackend, shape_to_i32};

impl MlxBackend {
    /// Allocates an `i32` tensor on the device from host values and shape.
    pub fn tensor_from_i32(
        &self,
        data: &[i32],
        shape: &TensorShape,
    ) -> Result<Tensor, BackendError> {
        let dims = shape_to_i32(shape)?;
        Ok(Tensor::from_raw(raw::array_from_i32(data, &dims)?))
    }

    /// Allocates an `i64` tensor on the device from host values and shape.
    pub fn tensor_from_i64(
        &self,
        data: &[i64],
        shape: &TensorShape,
    ) -> Result<Tensor, BackendError> {
        let dims = shape_to_i32(shape)?;
        Ok(Tensor::from_raw(raw::array_from_i64(data, &dims)?))
    }

    /// Allocates a zero tensor matching `dtype_ref`'s dtype.
    pub fn zeros_like_dtype(
        &self,
        shape: &[i32],
        dtype_ref: &Tensor,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::array_zeros_like_dtype(
            shape,
            &dtype_ref.inner,
        )?))
    }

    /// Allocates a zero `f32` tensor.
    pub fn zeros_f32(&self, shape: &[i32]) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::array_zeros_f32(shape)?))
    }

    /// Allocates a zero `bfloat16` tensor.
    pub fn zeros_bf16(&self, shape: &[i32]) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::array_zeros_dtype(shape, 1)?))
    }

    /// Allocates a zero `float16` tensor.
    pub fn zeros_f16(&self, shape: &[i32]) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::array_zeros_dtype(shape, 2)?))
    }

    /// Allocates a zero `uint8` tensor.
    pub fn zeros_u8(&self, shape: &[i32]) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::array_zeros_dtype(shape, 3)?))
    }

    /// Reshapes a tensor (supports `-1` inferred dimension).
    pub fn reshape(&self, tensor: &Tensor, shape: &[i32]) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_reshape(&tensor.inner, shape)?))
    }

    /// Permutes tensor axes.
    pub fn transpose(&self, tensor: &Tensor, axes: &[i32]) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_transpose(&tensor.inner, axes)?))
    }

    /// Slices `[start..stop]` with stride 1 along every axis.
    pub fn slice(
        &self,
        tensor: &Tensor,
        start: &[i32],
        stop: &[i32],
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_slice(&tensor.inner, start, stop)?))
    }

    /// Concatenates two tensors along `axis`.
    pub fn concat2(&self, a: &Tensor, b: &Tensor, axis: i32) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_concat2(&a.inner, &b.inner, axis)?))
    }

    /// Concatenates one or more tensors along `axis` in a single MLX graph node.
    pub fn concat_many(&self, tensors: &[Tensor], axis: i32) -> Result<Tensor, BackendError> {
        match tensors {
            [] => Err(BackendError::InvalidShape(
                "concat_many requires at least one tensor".into(),
            )),
            [single] => Ok(single.clone()),
            [a, b] => self.concat2(a, b, axis),
            many => {
                let mut list = raw::eval_list_new();
                for tensor in many {
                    raw::eval_list_push(list.pin_mut(), &tensor.inner);
                }
                Ok(Tensor::from_raw(raw_extra::op_concat_list(&list, axis)?))
            }
        }
    }

    /// Tiles a tensor by `reps` along each dimension.
    pub fn tile(&self, tensor: &Tensor, reps: &[i32]) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_tile(&tensor.inner, reps)?))
    }

    /// Inserts a singleton dimension at `axis`.
    pub fn expand_dims(&self, tensor: &Tensor, axis: i32) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_expand_dims(&tensor.inner, axis)?))
    }

    /// Removes a singleton dimension at `axis`.
    pub fn squeeze(&self, tensor: &Tensor, axis: i32) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_squeeze(&tensor.inner, axis)?))
    }

    /// Gathers entries along `axis` at `indices`.
    pub fn take_axis(
        &self,
        tensor: &Tensor,
        indices: &Tensor,
        axis: i32,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_take_axis(
            &tensor.inner,
            &indices.inner,
            axis,
        )?))
    }

    /// Gathers entries along `axis` using aligned `indices`.
    pub fn take_along_axis(
        &self,
        tensor: &Tensor,
        indices: &Tensor,
        axis: i32,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_take_along_axis(
            &tensor.inner,
            &indices.inner,
            axis,
        )?))
    }

    /// Casts a tensor to `f32`.
    pub fn cast_f32(&self, tensor: &Tensor) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_cast_f32(&tensor.inner)?))
    }

    /// Casts `tensor` to match `target`'s dtype.
    pub fn cast_like(&self, tensor: &Tensor, target: &Tensor) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_cast_like(
            &tensor.inner,
            &target.inner,
        )?))
    }

    /// Scatters `values` into `base` rows specified by 1D `row_indices` (additive).
    pub fn scatter_add_rows(
        &self,
        base: &Tensor,
        row_indices: &Tensor,
        values: &Tensor,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_scatter_add_rows(
            &base.inner,
            &row_indices.inner,
            &values.inner,
        )?))
    }

    /// Element-wise subtraction (`lhs - rhs`).
    pub fn sub(&self, lhs: &Tensor, rhs: &Tensor) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_sub(&lhs.inner, &rhs.inner)?))
    }

    /// Element-wise multiplication (`lhs * rhs`).
    pub fn mul(&self, lhs: &Tensor, rhs: &Tensor) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_mul(&lhs.inner, &rhs.inner)?))
    }

    /// Element-wise division (`lhs / rhs`).
    pub fn div(&self, lhs: &Tensor, rhs: &Tensor) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_div(&lhs.inner, &rhs.inner)?))
    }

    /// Multiplies every element by a scalar factor.
    pub fn scale(&self, tensor: &Tensor, scalar: f32) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_scale(&tensor.inner, scalar)?))
    }

    /// Applies sigmoid activation.
    pub fn sigmoid(&self, tensor: &Tensor) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_sigmoid(&tensor.inner)?))
    }

    /// Applies `SiLU` (`x * sigmoid(x)`) activation.
    pub fn silu(&self, tensor: &Tensor) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_silu(&tensor.inner)?))
    }

    /// Applies `sign(x) * sqrt(max(|x|, eps))` (used by Qwen4 PLE gating).
    pub fn sign_sqrt_clamped(&self, tensor: &Tensor, eps: f32) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_sign_sqrt_clamped(
            &tensor.inner,
            eps,
        )?))
    }

    /// Sums along `axis`.
    pub fn sum_axis(
        &self,
        tensor: &Tensor,
        axis: i32,
        keepdims: bool,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_sum_axis(
            &tensor.inner,
            axis,
            keepdims,
        )?))
    }

    /// Computes mean along `axis`.
    pub fn mean_axis(
        &self,
        tensor: &Tensor,
        axis: i32,
        keepdims: bool,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_mean_axis(
            &tensor.inner,
            axis,
            keepdims,
        )?))
    }

    /// Applies softmax along `axis`.
    pub fn softmax(
        &self,
        tensor: &Tensor,
        axis: i32,
        precise: bool,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_softmax(
            &tensor.inner,
            axis,
            precise,
        )?))
    }

    /// Returns indices of the top `k` largest entries along the last axis.
    pub fn topk_indices(&self, tensor: &Tensor, k: i32) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_topk_indices(&tensor.inner, k)?))
    }

    /// Returns the greedy argmax token ID for the final sequence position of `logits`.
    pub fn argmax_last_token(&self, logits: &Tensor) -> Result<i32, BackendError> {
        Ok(raw::op_argmax_last_token(&logits.inner)?)
    }
}
