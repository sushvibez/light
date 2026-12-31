// Elementwise f32 kernels and the strided copies (ported from the WGSL set:
// binary.wgsl, binary_strided.wgsl, unary.wgsl, copy_strided.wgsl).
// One thread per output element, WG threads per threadgroup; buffers are
// bound at the tensor's byte offset, so index 0 is the first element.

struct EwParams {
    uint op;
    uint n;
    float p0;
    float p1;
};

// math.Pow semantics: x^0 = 1; a negative base with an integer exponent
// keeps its sign for odd exponents; otherwise NaN (metal::pow is defined
// for x >= 0 only).
inline float pow_like(float x, float p) {
    if (p == 0.0f) { return 1.0f; }
    if (x >= 0.0f) { return pow(x, p); }
    if (p != floor(p)) { return as_type<float>(0x7fc00000u); }
    float r = pow(-x, p);
    if (fabs(fmod(p, 2.0f)) == 1.0f) { return -r; }
    return r;
}

// op: 0 add 1 sub 2 mul 3 div 4 pow 5 maximum 6 minimum
inline float binop(uint op, float x, float y) {
    switch (op) {
        case 0: return x + y;
        case 1: return x - y;
        case 2: return x * y;
        case 3: return x / y;
        case 4: return pow_like(x, y);
        case 5: return max(x, y);
        case 6: return min(x, y);
        default: return 0.0f;
    }
}

kernel void binary(device const float* a [[buffer(0)]],
                   device const float* b [[buffer(1)]],
                   device float* out [[buffer(2)]],
                   constant EwParams& p [[buffer(3)]],
                   uint i [[thread_position_in_grid]]) {
    if (i >= p.n) { return; }
    out[i] = binop(p.op, a[i], b[i]);
}

// Broadcast / strided binary op. shp: dims[rank], aStrides[rank],
// bStrides[rank] (elements; broadcast axes carry stride 0).
struct StridedParams {
    uint op;
    uint n;
    uint rank;
    uint pad;
};

kernel void binary_strided(device const float* a [[buffer(0)]],
                           device const float* b [[buffer(1)]],
                           device float* out [[buffer(2)]],
                           constant int* shp [[buffer(3)]],
                           constant StridedParams& p [[buffer(4)]],
                           uint i [[thread_position_in_grid]]) {
    if (i >= p.n) { return; }
    uint rank = p.rank;
    uint rem = i;
    int ao = 0;
    int bo = 0;
    for (uint k = 0; k < rank; k++) {
        uint ax = rank - 1 - k;
        uint d = uint(shp[ax]);
        int c = int(rem % d);
        rem /= d;
        ao += c * shp[rank + ax];
        bo += c * shp[2 * rank + ax];
    }
    out[i] = binop(p.op, a[ao], b[bo]);
}

inline float erf_like(float x) {
    // Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7); MSL has no erf.
    float a = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-a * a);
    return x < 0.0f ? -y : y;
}

inline float softplus_like(float x) {
    if (x > 20.0f) { return x; }
    if (x < -15.0f) { return exp(x); }
    return log(1.0f + exp(x));
}

inline float tanh_safe(float x) { return tanh(clamp(x, -15.0f, 15.0f)); }

// op codes as kernels/webgpu (unaryOp and the parameterised ones):
// 0 relu 1 sigmoid 2 tanh 3 neg 4 exp 5 log 6 sqrt 7 gelu(tanh) 8 silu
// 9 abs 10 sin 11 cos 12 tan 13 floor 14 ceil 15 round(half away)
// 16 softplus 17 gelu_erf 18 clamp(p0,p1) 19 affine(p0,p1) 20 leaky(p0)
// 21 sqr 22 erf 23 recip 24 mish 25 hard_sigmoid 26 hard_swish 27 sign
// 28 elu(p0) 29 powf(p0)
inline float unop(uint op, float x, float p0, float p1) {
    switch (op) {
        case 0: return max(x, 0.0f);
        case 1: return 1.0f / (1.0f + exp(-x));
        case 2: return tanh_safe(x);
        case 3: return -x;
        case 4: return exp(x);
        case 5: return log(x);
        case 6: return sqrt(x);
        case 7: {
            float inner = 0.7978845608f * (x + 0.044715f * x * x * x);
            return 0.5f * x * (1.0f + tanh_safe(inner));
        }
        case 8: return x / (1.0f + exp(-x));
        case 9: return fabs(x);
        case 10: return sin(x);
        case 11: return cos(x);
        case 12: return tan(x);
        case 13: return floor(x);
        case 14: return ceil(x);
        case 15: return (x < 0.0f ? -1.0f : 1.0f) * floor(fabs(x) + 0.5f);
        case 16: return softplus_like(x);
        case 17: return 0.5f * x * (1.0f + erf_like(x * 0.70710678118654752f));
        case 18: return min(max(x, p0), p1);
        case 19: return x * p0 + p1;
        case 20: return x >= 0.0f ? x : x * p0;
        case 21: return x * x;
        case 22: return erf_like(x);
        case 23: return 1.0f / x;
        case 24: return x * tanh_safe(softplus_like(x));
        case 25: return clamp((x + 3.0f) / 6.0f, 0.0f, 1.0f);
        case 26: return x * clamp((x + 3.0f) / 6.0f, 0.0f, 1.0f);
        case 27: return x > 0.0f ? 1.0f : (x < 0.0f ? -1.0f : 0.0f);
        case 28: return x > 0.0f ? x : p0 * (exp(x) - 1.0f);
        case 29: return pow_like(x, p0);
        default: return 0.0f;
    }
}

kernel void unary(device const float* a [[buffer(0)]],
                  device float* out [[buffer(1)]],
                  constant EwParams& p [[buffer(2)]],
                  uint i [[thread_position_in_grid]]) {
    if (i >= p.n) { return; }
    out[i] = unop(p.op, a[i], p.p0, p.p1);
}

// Gather a strided view into a packed buffer. shp: dims[rank],
// strides[rank] in elements of T; the source is bound at the view's
// offset. 8-byte elements run as uint pairs (the launcher appends an axis
// of 2).
struct CopyParams {
    uint n;
    uint rank;
    uint pad0;
    uint pad1;
};

template <typename T>
inline void copy_strided_impl(device const T* src, device T* dst, constant int* shp, constant CopyParams& p, uint i) {
    if (i >= p.n) { return; }
    uint rank = p.rank;
    uint rem = i;
    int off = 0;
    for (uint k = 0; k < rank; k++) {
        uint ax = rank - 1 - k;
        uint d = uint(shp[ax]);
        off += int(rem % d) * shp[rank + ax];
        rem /= d;
    }
    dst[i] = src[off];
}

kernel void copy_strided_u32(device const uint* src [[buffer(0)]], device uint* dst [[buffer(1)]],
                             constant int* shp [[buffer(2)]], constant CopyParams& p [[buffer(3)]],
                             uint i [[thread_position_in_grid]]) {
    copy_strided_impl<uint>(src, dst, shp, p, i);
}

kernel void copy_strided_u16(device const ushort* src [[buffer(0)]], device ushort* dst [[buffer(1)]],
                             constant int* shp [[buffer(2)]], constant CopyParams& p [[buffer(3)]],
                             uint i [[thread_position_in_grid]]) {
    copy_strided_impl<ushort>(src, dst, shp, p, i);
}

kernel void copy_strided_u8(device const uchar* src [[buffer(0)]], device uchar* dst [[buffer(1)]],
                            constant int* shp [[buffer(2)]], constant CopyParams& p [[buffer(3)]],
                            uint i [[thread_position_in_grid]]) {
    copy_strided_impl<uchar>(src, dst, shp, p, i);
}

// Linear copies (device-to-device CopyFrom, same-dtype cast).
kernel void copy_u32(device const uint* src [[buffer(0)]], device uint* dst [[buffer(1)]],
                     constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) { dst[i] = src[i]; }
}

kernel void copy_u8(device const uchar* src [[buffer(0)]], device uchar* dst [[buffer(1)]],
                    constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) { dst[i] = src[i]; }
}
