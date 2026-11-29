// Bounds check shared by the index kernels (review R23); see
// internal/cudart/indexerr.go for the policy.
//
// `err` is the fault record in mapped pinned host memory:
// [0] set flag, [1] bad index, [2] axis size, [3] op code. It is written
// only when an index is outside [0, axis), so a valid launch costs one
// compare per element and no bus traffic. Plain volatile stores (no
// atomics: system-scope atomics on mapped memory are not portable); with
// several bad indices one of them is kept, which is all the report needs.
#pragma once

#define LIGHT_IDX_GATHER 1
#define LIGHT_IDX_SCATTER 2
#define LIGHT_IDX_SCATTER_ADD 3
#define LIGHT_IDX_INDEX_ADD 4
#define LIGHT_IDX_INDEX_SELECT 5

// light_index_ok returns whether 0 <= idx < axis, recording a fault if not.
__device__ __forceinline__ bool light_index_ok(long long idx, unsigned long axis, long long *err, int op) {
  if (idx >= 0 && (unsigned long long)idx < (unsigned long long)axis) return true;
  if (!err) return false;
  volatile long long *e = err;
  e[1] = idx;
  e[2] = (long long)axis;
  e[3] = op;
  e[0] = 1;
  return false;
}

// light_zero<T>() is T's all-zero bit pattern (0 for every index dtype,
// including __half / __nv_bfloat16, whose default constructors leave the
// value undefined).
template <typename T> __device__ __forceinline__ T light_zero() {
  T z;
  unsigned char *b = reinterpret_cast<unsigned char *>(&z);
#pragma unroll
  for (int k = 0; k < (int)sizeof(T); k++) b[k] = 0;
  return z;
}
