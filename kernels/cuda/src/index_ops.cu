// Index ops (2026-10-28): gather, scatter (set), scatter_add and index_add
// for F32 / F64 / I32 / I64 / BF16 / F16, one thread per source element.
//
// Layout contract (shared with kernels/cpu/gather.go and the Go launchers):
// the indexed axis `dim` splits a contiguous tensor into (outer, axis,
// inner); element (o, j, i) lives at o·axis·inner + j·inner + i.
//
//   gather:      out[o, j, i]           = src[o, idx[o, j, i], i]
//   scatter:     out[o, idx[o, j, i], i] = src[o, j, i]        (last writer wins)
//   scatter_add: out[o, idx[o, j, i], i] += src[o, j, i]       (atomic)
//   index_add:   out[o, idx[j], i]      += src[o, j, i]        (atomic, idx is 1-D)
//
// Every index is checked against its axis first (index_check.cuh): out of
// [0, axis) a gather writes 0 and a scatter-style op skips the write, and
// the fault is recorded in the `err` record the host reads at its next sync
// (internal/cudart/indexerr.go).
//
// gather_f32 / scatter_add_f32 predate this file and live in elementwise.cu.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include "index_check.cuh"

#define GATHER(NAME, T)                                                                   \
  extern "C" __global__ void NAME(const T *src, const long long *indices, T *out,         \
                                  unsigned long outer, unsigned long outAxis,             \
                                  unsigned long srcAxis, unsigned long inner,             \
                                  long long *err) {                                       \
    unsigned long i = (unsigned long)blockIdx.x * blockDim.x + threadIdx.x;               \
    if (i >= outer * outAxis * inner) return;                                             \
    unsigned long innerIdx = i % inner;                                                   \
    unsigned long outerIdx = i / (outAxis * inner);                                       \
    long long j = indices[i];                                                             \
    if (!light_index_ok(j, srcAxis, err, LIGHT_IDX_GATHER)) {                             \
      out[i] = light_zero<T>();                                                           \
      return;                                                                             \
    }                                                                                     \
    out[i] = src[outerIdx * srcAxis * inner + (unsigned long)j * inner + innerIdx];       \
  }

#define SCATTER(NAME, T, STORE, OP)                                                       \
  extern "C" __global__ void NAME(const T *src, const long long *indices, T *out,         \
                                  unsigned long outer, unsigned long srcAxis,             \
                                  unsigned long outAxis, unsigned long inner,             \
                                  long long *err) {                                       \
    unsigned long i = (unsigned long)blockIdx.x * blockDim.x + threadIdx.x;               \
    if (i >= outer * srcAxis * inner) return;                                             \
    unsigned long innerIdx = i % inner;                                                   \
    unsigned long outerIdx = i / (srcAxis * inner);                                       \
    long long j = indices[i];                                                             \
    if (!light_index_ok(j, outAxis, err, OP)) return;                                     \
    unsigned long off = outerIdx * outAxis * inner + (unsigned long)j * inner + innerIdx; \
    STORE;                                                                                \
  }

#define INDEX_ADD(NAME, T, ADD)                                                           \
  extern "C" __global__ void NAME(const T *src, const long long *indices, T *out,         \
                                  unsigned long outer, unsigned long srcAxis,             \
                                  unsigned long outAxis, unsigned long inner,             \
                                  long long *err) {                                       \
    unsigned long i = (unsigned long)blockIdx.x * blockDim.x + threadIdx.x;               \
    if (i >= outer * srcAxis * inner) return;                                             \
    unsigned long innerIdx = i % inner;                                                   \
    unsigned long j = (i / inner) % srcAxis;                                              \
    unsigned long outerIdx = i / (srcAxis * inner);                                       \
    long long k = indices[j];                                                             \
    if (!light_index_ok(k, outAxis, err, LIGHT_IDX_INDEX_ADD)) return;                    \
    unsigned long off = outerIdx * outAxis * inner + (unsigned long)k * inner + innerIdx; \
    ADD;                                                                                  \
  }

#define SET out[off] = src[i]
#define ATOMIC atomicAdd(&out[off], src[i])
#define ATOMIC_I64 atomicAdd((unsigned long long *)&out[off], (unsigned long long)src[i])

GATHER(gather_f64, double)
GATHER(gather_i32, int)
GATHER(gather_i64, long long)
GATHER(gather_bf16, __nv_bfloat16)
GATHER(gather_f16, __half)

SCATTER(scatter_f32, float, SET, LIGHT_IDX_SCATTER)
SCATTER(scatter_f64, double, SET, LIGHT_IDX_SCATTER)
SCATTER(scatter_i32, int, SET, LIGHT_IDX_SCATTER)
SCATTER(scatter_i64, long long, SET, LIGHT_IDX_SCATTER)
SCATTER(scatter_bf16, __nv_bfloat16, SET, LIGHT_IDX_SCATTER)
SCATTER(scatter_f16, __half, SET, LIGHT_IDX_SCATTER)

SCATTER(scatter_add_f64, double, ATOMIC, LIGHT_IDX_SCATTER_ADD)
SCATTER(scatter_add_i32, int, ATOMIC, LIGHT_IDX_SCATTER_ADD)
SCATTER(scatter_add_i64, long long, ATOMIC_I64, LIGHT_IDX_SCATTER_ADD)
SCATTER(scatter_add_bf16, __nv_bfloat16, ATOMIC, LIGHT_IDX_SCATTER_ADD)
SCATTER(scatter_add_f16, __half, ATOMIC, LIGHT_IDX_SCATTER_ADD)

INDEX_ADD(index_add_f32, float, ATOMIC)
INDEX_ADD(index_add_f64, double, ATOMIC)
INDEX_ADD(index_add_i32, int, ATOMIC)
INDEX_ADD(index_add_i64, long long, ATOMIC_I64)
INDEX_ADD(index_add_bf16, __nv_bfloat16, ATOMIC)
INDEX_ADD(index_add_f16, __half, ATOMIC)

// Row gather on raw bytes (block-quantized embedding tables and dtypes
// without a typed kernel): out[i] = src[indices[i]], rows of row_bytes, for
// indices in [0, rows); a bad index's row is zeroed.
extern "C" __global__ void index_select_bytes(const unsigned char *src, const long long *indices,
                                              unsigned char *out, unsigned long row_bytes,
                                              unsigned long total, unsigned long rows,
                                              long long *err) {
  unsigned long i = (unsigned long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  unsigned long row = i / row_bytes, off = i - row * row_bytes;
  long long j = indices[row];
  if (!light_index_ok(j, rows, err, LIGHT_IDX_INDEX_SELECT)) {
    out[i] = 0;
    return;
  }
  out[i] = src[(unsigned long)j * row_bytes + off];
}
