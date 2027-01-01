// light_sincos(x) = (sin x, cos x) to about 1 ulp of the f32 argument,
// appended by shader() to any shader that calls it. The builtins are only
// accurate near zero: WGSL/Vulkan promise 2^-11 absolute error on [-pi, pi]
// and nothing outside, and NVIDIA's Vulkan driver loses about 1e-4 at
// |x| ~ 3000 (Idol's point embedding, RoPE at long positions). Cody-Waite
// reduction by pi/2 with a three-part constant (cephes sinf's split,
// doubled), then cephes' minimax polynomials on
// [-pi/4, pi/4]. NaN, Inf and |x| > 65536 fall back to the builtins.
fn light_sincos(x: f32) -> vec2<f32> {
    if (!(abs(x) <= 65536.0)) { return vec2<f32>(sin(x), cos(x)); }
    let k = round(x * 0.636619772367581343);
    // fma keeps the three steps apart: written as x - k*C1 - k*C2 - k*C3
    // a driver may fold them into x - k*(pi/2), which loses ~k*4e-8.
    let r = fma(-k, 7.54978995489188216e-8, fma(-k, 4.837512969970703125e-4, fma(-k, 1.5703125, x)));
    let z = r * r;
    let s = ((-1.9515295891e-4 * z + 8.3321608736e-3) * z - 1.6666654611e-1) * z * r + r;
    let c = ((2.443315711809948e-5 * z - 1.388731625493765e-3) * z + 4.166664568298827e-2) * z * z - 0.5 * z + 1.0;
    let q = i32(k) & 3;
    var sc = vec2<f32>(s, c);
    if ((q & 1) == 1) { sc = vec2<f32>(c, -s); }
    if ((q & 2) == 2) { sc = -sc; }
    return sc;
}
