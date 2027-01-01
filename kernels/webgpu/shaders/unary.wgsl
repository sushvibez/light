// Unary elementwise op on contiguous f32.
// params: [op, len, 0, 0]
// op: 0=relu 1=sigmoid 2=tanh 3=neg 4=exp 5=log 6=sqrt 7=gelu(tanh approx)
//     8=silu 9=abs 10=sin 11=cos 12=tan 13=floor 14=ceil 15=round(half away from zero)
//     16=softplus 17=gelu_erf 18=clamp 19=affine 20=leaky_relu 21=sqr 22=erf 23=recip
//     24=mish 25=hard_sigmoid 26=hard_swish 27=sign 28=elu(alpha) 29=powf(exponent)

@group(0) @binding(0) var<storage, read>       input: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform>             params: vec4<u32>;

const Y_STRIDE: u32 = 65535u * 256u;
const SQRT_2_OVER_PI: f32 = 0.7978845608;
const GELU_COEFF: f32 = 0.044715;

// tanh with the argument clamped to ±15, where tanh is ±1 to f32 precision.
// The builtin is not safe everywhere: on D3D12 (HLSL tanh) some drivers
// return NaN for large inputs (seen on Intel graphics: GPT-2's GELU).
// erf via Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7; WGSL has no erf).
fn erf_f32(x: f32) -> f32 {
    let a = abs(x);
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-a * a);
    return sign(x) * y;
}

// softplus with torch's threshold 20; exp(x) where log1p(e) ~ e.
fn softplus_f32(x: f32) -> f32 {
    if (x > 20.0) { return x; }
    if (x < -15.0) { return exp(x); }
    return log(1.0 + exp(x));
}

// math.Pow: x^0 = 1; a negative base with an integer exponent keeps its
// sign for odd exponents; otherwise NaN, as WGSL's pow is only defined for
// x >= 0.
fn powf_f32(x: f32, p: f32) -> f32 {
    if (p == 0.0) { return 1.0; }
    if (x >= 0.0) { return pow(x, p); }
    if (p != floor(p)) { return lightBits(0x7fc00000u); }
    let r = pow(-x, p);
    if (abs(p % 2.0) == 1.0) { return -r; }
    return r;
}

fn safe_tanh(x: f32) -> f32 {
    return tanh(clamp(x, -15.0, 15.0));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x + gid.y * Y_STRIDE;
    if (idx >= params.y) { return; }
    let x = input[idx];
    switch params.x {
        case 0u:  { out[idx] = max(x, 0.0); }
        case 1u:  { out[idx] = 1.0 / (1.0 + exp(-x)); }
        case 2u:  { out[idx] = safe_tanh(x); }
        case 3u:  { out[idx] = -x; }
        case 4u:  { out[idx] = exp(x); }
        case 5u:  { out[idx] = log(x); }
        case 6u:  { out[idx] = sqrt(x); }
        case 7u:  {
            let inner = SQRT_2_OVER_PI * (x + GELU_COEFF * x * x * x);
            out[idx] = 0.5 * x * (1.0 + safe_tanh(inner));
        }
        case 8u:  { out[idx] = x / (1.0 + exp(-x)); }
        case 9u:  { out[idx] = abs(x); }
        case 10u: { out[idx] = light_sincos(x).x; } // sincos.wgsl: the builtins drift at large |x|
        case 11u: { out[idx] = light_sincos(x).y; }
        case 12u: { let sc = light_sincos(x); out[idx] = sc.x / sc.y; }
        case 13u: { out[idx] = floor(x); }
        case 14u: { out[idx] = ceil(x); }
        case 15u: { out[idx] = sign(x) * floor(abs(x) + 0.5); }
        case 16u: { // softplus with torch's threshold 20; exp(x) where log1p(e) ~ e
            if (x > 20.0) {
                out[idx] = x;
            } else if (x < -15.0) {
                out[idx] = exp(x);
            } else {
                out[idx] = log(1.0 + exp(x));
            }
        }
        case 18u: { out[idx] = min(max(x, bitcast<f32>(params.z)), bitcast<f32>(params.w)); } // clamp(lo, hi)
        case 19u: { out[idx] = x * bitcast<f32>(params.z) + bitcast<f32>(params.w); } // affine(mul, add)
        case 17u: { out[idx] = 0.5 * x * (1.0 + erf_f32(x * 0.70710678118654752)); } // exact GELU
        case 20u: { out[idx] = select(x * bitcast<f32>(params.z), x, x >= 0.0); } // leaky_relu(slope)
        case 21u: { out[idx] = x * x; } // sqr
        case 22u: { out[idx] = erf_f32(x); }
        case 23u: { out[idx] = 1.0 / x; }
        case 24u: { out[idx] = x * safe_tanh(softplus_f32(x)); } // mish
        case 25u: { out[idx] = clamp((x + 3.0) / 6.0, 0.0, 1.0); }
        case 26u: { out[idx] = x * clamp((x + 3.0) / 6.0, 0.0, 1.0); }
        case 27u: { out[idx] = select(select(0.0, -1.0, x < 0.0), 1.0, x > 0.0); } // sign (the builtin returned integer bits on D3D12)
        case 28u: { out[idx] = select(bitcast<f32>(params.z) * (exp(x) - 1.0), x, x > 0.0); } // elu(alpha)
        case 29u: { out[idx] = powf_f32(x, bitcast<f32>(params.z)); }
        default: {}
    }
}

fn lightBits(u: u32) -> f32 { return bitcast<f32>(u); }
