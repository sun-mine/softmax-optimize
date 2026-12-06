#include <torch/extension.h>

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#include <pybind11/pybind11.h>

#include <array>
#include <cstdint>

#include "launchers.h"

namespace py = pybind11;

namespace {

int scalar_type_code(at::ScalarType type) {
  switch (type) {
    case at::ScalarType::Float:
      return FASTSOFTMAX_FLOAT32;
    case at::ScalarType::Half:
      return FASTSOFTMAX_FLOAT16;
    case at::ScalarType::BFloat16:
      return FASTSOFTMAX_BFLOAT16;
    default:
      TORCH_CHECK(false, "fastsoftmax supports only float32, float16, and bfloat16");
  }
}

void check_block_size(int block_size) {
  TORCH_CHECK(
      block_size >= 32 && block_size <= 1024 &&
          (block_size & (block_size - 1)) == 0,
      "block_size must be a power of two in [32, 1024], got ",
      block_size);
}

void check_common(const torch::Tensor& input) {
  TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
  TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
  TORCH_CHECK(!input.requires_grad(), "CUDA kernels are inference-only; input must not require gradients");
  TORCH_CHECK(input.dim() >= 1, "input must have at least one dimension");
  TORCH_CHECK(
      input.scalar_type() == at::ScalarType::Float ||
          input.scalar_type() == at::ScalarType::Half ||
          input.scalar_type() == at::ScalarType::BFloat16,
      "input dtype must be float32, float16, or bfloat16");
  TORCH_CHECK(
      input.size(-1) <= 16384,
      "last dimension exceeds the CUDA kernel limit of 16384");
}

torch::Tensor softmax_cuda(
    const torch::Tensor& input,
    int64_t variant,
    int64_t block_size) {
  check_common(input);
  TORCH_CHECK(
      variant >= FASTSOFTMAX_NAIVE && variant <= FASTSOFTMAX_COMPATIBLE_SMEM_EXP,
      "invalid softmax variant id: ",
      variant);
  check_block_size(static_cast<int>(block_size));
  TORCH_CHECK(variant <= FASTSOFTMAX_COMPATIBLE || input.scalar_type() == at::ScalarType::BFloat16,
      "cached compatible variants require BF16 input");

  auto output = torch::empty_like(input);
  const int64_t cols64 = input.size(-1);
  if (input.numel() == 0 || cols64 == 0) {
    return output;
  }
  TORCH_CHECK(cols64 <= INT32_MAX, "last dimension is too large");
  const int64_t rows = input.numel() / cols64;

  c10::cuda::CUDAGuard device_guard(input.device());
  cudaStream_t stream =
      c10::cuda::getCurrentCUDAStream(input.get_device()).stream();
  // Input may be contiguous while starting at a non-zero storage offset.
  // Vector loads and stores share a prefix, so both base alignments must match.
  const uintptr_t alignment = input.scalar_type() == at::ScalarType::Float ? 16 : 4;
  if (variant == FASTSOFTMAX_VECTORIZED &&
      reinterpret_cast<uintptr_t>(input.const_data_ptr()) % alignment !=
          reinterpret_cast<uintptr_t>(output.const_data_ptr()) % alignment) {
    variant = FASTSOFTMAX_BLOCK;
  }
  cudaError_t error = launch_softmax_cuda(
      input.const_data_ptr(),
      output.mutable_data_ptr(),
      rows,
      static_cast<int>(cols64),
      scalar_type_code(input.scalar_type()),
      static_cast<int>(variant),
      static_cast<int>(block_size),
      stream);
  TORCH_CHECK(
      error == cudaSuccess,
      "fastsoftmax CUDA launch failed: ",
      cudaGetErrorString(error));
  return output;
}

torch::Tensor fused_softmax_cuda(
    const torch::Tensor& scores,
    const py::object& mask_object,
    double scale,
    int64_t block_size,
    int64_t cache_mode) {
  check_common(scores);
  TORCH_CHECK(cache_mode >= 0 && cache_mode <= 2, "invalid compatible cache mode");
  TORCH_CHECK(cache_mode == 0 || scores.scalar_type() == at::ScalarType::BFloat16,
      "cached compatible variants require BF16 scores");
  TORCH_CHECK(scores.dim() == 4, "scores must have shape [B, H, Q, K]");
  check_block_size(static_cast<int>(block_size));

  const bool has_mask = !mask_object.is_none();
  torch::Tensor mask;
  if (has_mask) {
    mask = mask_object.cast<torch::Tensor>();
    TORCH_CHECK(mask.is_cuda(), "mask must be a CUDA tensor");
    TORCH_CHECK(mask.device() == scores.device(), "mask and scores must be on the same device");
    TORCH_CHECK(mask.is_contiguous(), "mask must be contiguous");
    TORCH_CHECK(mask.scalar_type() == scores.scalar_type(), "fused CUDA mask dtype must match scores");
    TORCH_CHECK(!mask.requires_grad(), "CUDA kernels are inference-only; mask must not require gradients");
    TORCH_CHECK(mask.dim() <= 4, "mask must have at most four dimensions");
    TORCH_CHECK(
        mask.scalar_type() == at::ScalarType::Float ||
            mask.scalar_type() == at::ScalarType::Half ||
            mask.scalar_type() == at::ScalarType::BFloat16,
        "mask dtype must be float32, float16, or bfloat16");
  }

  std::array<int64_t, 4> mask_sizes{1, 1, 1, 1};
  std::array<int64_t, 4> mask_strides{0, 0, 0, 0};
  if (has_mask) {
    const int offset = 4 - mask.dim();
    for (int dim = 0; dim < mask.dim(); ++dim) {
      mask_sizes[offset + dim] = mask.size(dim);
      mask_strides[offset + dim] = mask.stride(dim);
    }
    for (int dim = 0; dim < 4; ++dim) {
      TORCH_CHECK(
          mask_sizes[dim] == 1 || mask_sizes[dim] == scores.size(dim),
          "mask shape is not broadcastable to scores at dimension ",
          dim,
          ": mask has ",
          mask_sizes[dim],
          ", scores has ",
          scores.size(dim));
      if (mask_sizes[dim] == 1) {
        mask_strides[dim] = 0;
      }
    }
  }

  auto output = torch::empty_like(scores);
  const int64_t cols64 = scores.size(3);
  if (scores.numel() == 0 || cols64 == 0) {
    return output;
  }
  const int64_t rows = scores.numel() / cols64;

  c10::cuda::CUDAGuard device_guard(scores.device());
  cudaStream_t stream =
      c10::cuda::getCurrentCUDAStream(scores.get_device()).stream();
  cudaError_t error = launch_fused_softmax_cuda(
      scores.const_data_ptr(),
      has_mask ? mask.const_data_ptr() : nullptr,
      output.mutable_data_ptr(),
      scalar_type_code(scores.scalar_type()),
      has_mask ? scalar_type_code(mask.scalar_type()) : scalar_type_code(scores.scalar_type()),
      rows,
      static_cast<int>(cols64),
      static_cast<int>(scores.size(0)),
      static_cast<int>(scores.size(1)),
      static_cast<int>(scores.size(2)),
      mask_strides[0],
      mask_strides[1],
      mask_strides[2],
      mask_strides[3],
      static_cast<float>(scale),
      static_cast<int>(block_size),
      static_cast<int>(cache_mode),
      stream);
  TORCH_CHECK(
      error == cudaSuccess,
      "fastsoftmax fused CUDA launch failed: ",
      cudaGetErrorString(error));
  return output;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("softmax", &softmax_cuda, "Row-wise CUDA softmax");
  module.def(
      "fused_softmax",
      &fused_softmax_cuda,
      "Fused scale + additive mask + CUDA softmax",
      py::arg("scores"), py::arg("mask"), py::arg("scale"),
      py::arg("block_size"), py::arg("cache_mode") = 0);
}
