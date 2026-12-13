//! The floating-point functions of the reference kernels, reproduced bit for bit.
//!
//! TFLite calls the C library: `std::exp`, `std::tanh`, `std::sin` and `std::cos` on `float`. The
//! reference outputs are produced on Linux, so these are ports of the GNU C Library 2.41
//! implementations, which in turn come from Arm's optimized-routines (`expf`, `sinf` and `cosf`,
//! MIT) and from the CORE-MATH project (`tanhf`, correctly rounded, MIT). All were checked
//! against glibc on every one of the 2^32 inputs. They compute in `f64`, so they cost more than
//! `libm`'s `f32` versions on single-precision FPUs; the int8 kernels only call `expf` and `tanhf`
//! while preparing their lookup tables, but the `SIN` and `COS` operators call `sinf` and `cosf`
//! for every element.
//!
//! `sinf` and `cosf` reproduce the fused multiply-adds that GCC generates for glibc 2.41 on
//! AArch64, where they were checked on every input. A port without them differs from that glibc
//! for 34 of the 2^33 results, all for arguments between 17 and 120 near a multiple of pi / 2.
//! [`libm::fma`] rounds once on every target. On AArch64 hosts it is the hardware instruction; on
//! Cortex-M, RISC-V and wasm it is a software version, which only the golden cases check.
//!
//! The dot products of the reference convolutions (`total += input * filter`) are compiled into
//! fused multiply-adds by Clang on AArch64 (the LiteRT wheels) and by GCC on Arm (TFLite Micro),
//! so [`mul_add`] rounds once too. Where Clang vectorizes such a loop instead, [`dot_by_eight`]
//! reproduces the order in which the vectorized code rounds.

/// `2^(i/32)` as `f64` bits, minus `i << 47` (`__exp2f_data.tab`).
const EXP2_TABLE: [u64; 32] = [
    0x3ff0_0000_0000_0000,
    0x3fef_d9b0_d315_8574,
    0x3fef_b558_6cf9_890f,
    0x3fef_9301_d012_5b51,
    0x3fef_72b8_3c7d_517b,
    0x3fef_5487_3168_b9aa,
    0x3fef_387a_6e75_6238,
    0x3fef_1e9d_f51f_dee1,
    0x3fef_06fe_0a31_b715,
    0x3fee_f1a7_373a_a9cb,
    0x3fee_dea6_4c12_3422,
    0x3fee_ce08_6061_892d,
    0x3fee_bfda_d536_2a27,
    0x3fee_b42b_569d_4f82,
    0x3fee_ab07_dd48_5429,
    0x3fee_a47e_b03a_5585,
    0x3fee_a09e_667f_3bcd,
    0x3fee_9f75_e8ec_5f74,
    0x3fee_a114_73eb_0187,
    0x3fee_a589_994c_ce13,
    0x3fee_ace5_422a_a0db,
    0x3fee_b737_b0cd_c5e5,
    0x3fee_c491_82a3_f090,
    0x3fee_d503_b23e_255d,
    0x3fee_e89f_995a_d3ad,
    0x3fee_ff76_f2fb_5e47,
    0x3fef_199b_dd85_529c,
    0x3fef_3720_dcef_9069,
    0x3fef_5818_dcfb_a487,
    0x3fef_7c97_337b_9b5f,
    0x3fef_a4af_a2a4_90da,
    0x3fef_d076_5b6e_4540,
];

/// `e^x` on `f32`, bit-exact with glibc's `expf`.
pub(crate) fn expf(x: f32) -> f32 {
    // 32 / ln(2), and the polynomial approximating 2^(r/32) - 1, scaled by powers of 1/32.
    let inv_ln2_n = f64::from_bits(0x3ff7_1547_652b_82fe) * 32.0;
    let c0 = f64::from_bits(0x3fac_6af8_4b91_2394) / 32.0 / 32.0 / 32.0;
    let c1 = f64::from_bits(0x3fce_bfce_50fa_c4f3) / 32.0 / 32.0;
    let c2 = f64::from_bits(0x3fe6_2e42_ff0c_52d6) / 32.0;
    // 1.5 * 2^52: adding it rounds to an integer (ties to even).
    let shift = f64::from_bits(0x4338_0000_0000_0000);

    let abstop = (x.to_bits() >> 20) & 0x7ff;
    if abstop >= (88.0f32.to_bits() >> 20) {
        // |x| >= 88 or NaN.
        if x == f32::NEG_INFINITY {
            return 0.0;
        }
        if abstop >= (f32::INFINITY.to_bits() >> 20) {
            return x + x;
        }
        if x > f32::from_bits(0x42b1_7217) {
            return f32::INFINITY; // x > ln(2^128)
        }
        if x < f32::from_bits(0xc2cf_f1b4) {
            return 0.0; // x < ln(2^-150)
        }
    }
    // x * 32 / ln(2) = k + r, with r in [-1/2, 1/2] and integer k.
    let z = inv_ln2_n * f64::from(x);
    let kd = z + shift;
    let ki = kd.to_bits();
    let kd = kd - shift;
    let r = z - kd;
    // e^x = 2^(k/32) * 2^(r/32) ~= s * (c0 r^3 + c1 r^2 + c2 r + 1).
    let t = EXP2_TABLE[(ki % 32) as usize].wrapping_add(ki << 47);
    let s = f64::from_bits(t);
    let p = c0 * r + c1;
    let r2 = r * r;
    let y = c2 * r + 1.0;
    let y = p * r2 + y;
    (y * s) as f32
}

/// `tanh(x)` on `f32`, correctly rounded (bit-exact with glibc's `tanhf`).
pub(crate) fn tanhf(x: f32) -> f32 {
    const CN: [u64; 8] = [
        0x3ff0_0000_0000_0000,
        0x3fc3_0877_b8b7_2d33,
        0x3f76_94aa_09ae_9e5e,
        0x3f14_1013_77ab_b729,
        0x3e9e_0392_b1db_0018,
        0x3e12_5337_56e5_46f7,
        0x3d6d_62e5_abe6_ae8a,
        0x3c9b_06be_5341_82de,
    ];
    const CD: [u64; 8] = [
        0x3ff0_0000_0000_0000,
        0x3fde_d991_31b0_ebea,
        0x3fa0_d27e_d6c9_5a69,
        0x3f47_cbda_ca0e_9fcc,
        0x3edb_4e60_b892_578e,
        0x3e5a_6f70_7c5c_71ab,
        0x3dc3_5a8b_6e2c_d94c,
        0x3d0c_a823_0677_aa01,
    ];
    let ux = x.to_bits();
    let e = (ux >> 23) & 0xff;
    if e == 0xff {
        if ux << 9 != 0 {
            return x + x; // NaN
        }
        return if ux >> 31 != 0 { -1.0 } else { 1.0 };
    }
    if e < 115 {
        // |x| < 2^-12: tanh(x) ~= x - x^3 / 3.
        if e < 102 {
            if ux << 1 == 0 {
                return x;
            }
            return libm::fmaf(-x, x.abs(), x);
        }
        let x2 = x * x;
        return libm::fmaf(x, f32::from_bits(0xbeaa_aaab) * x2, x);
    }
    if (ux << 1) > (0x4110_2cb3u32 << 1) {
        // |x| > ~9.01: tanh(x) rounds to +-(1 - 2^-25).
        return 1.0f32.copysign(x) - f32::from_bits(0x3300_0000).copysign(x);
    }
    let z = f64::from(x);
    let (z2, cn, cd) = (z * z, CN.map(f64::from_bits), CD.map(f64::from_bits));
    let z4 = z2 * z2;
    let z8 = z4 * z4;
    let mut n0 = cn[0] + z2 * cn[1];
    let n2 = cn[2] + z2 * cn[3];
    let mut n4 = cn[4] + z2 * cn[5];
    let n6 = cn[6] + z2 * cn[7];
    n0 += z4 * n2;
    n4 += z4 * n6;
    n0 += z8 * n4;
    let mut d0 = cd[0] + z2 * cd[1];
    let d2 = cd[2] + z2 * cd[3];
    let mut d4 = cd[4] + z2 * cd[5];
    let d6 = cd[6] + z2 * cd[7];
    d0 += z4 * d2;
    d4 += z4 * d6;
    d0 += z8 * d4;
    (z * n0 / d0) as f32
}

/// `2 / pi * 2^24`, `pi / 2` and `2 * pi * 2^-64` (`__sincosf_table`, `pi63`). The quadrant of
/// [`reduce_fast`] ends up in bits 24 to 31 of the scaled product.
const HALF_PI_INVERSE: f64 = f64::from_bits(0x4164_5f30_6dc9_c883);
const HALF_PI: f64 = f64::from_bits(0x3ff9_21fb_5444_2d18);
const PI_63: f64 = f64::from_bits(0x3c19_21fb_5444_2d18);

/// The cosine polynomial `c0 + c1 x^2 + ... + c4 x^8` and the sine polynomial
/// `x + s1 x^3 + s2 x^5 + s3 x^7` (`__sincosf_table[0]`).
struct SinCosPolynomial {
    cosine: [f64; 5],
    sine: [f64; 3],
}

const SINE_POLYNOMIAL: [f64; 3] = [
    f64::from_bits(0xbfc5_5554_5995_a603),
    f64::from_bits(0x3f81_1076_0523_0bc4),
    f64::from_bits(0xbf29_94eb_3774_cf24),
];

/// Second table entry of glibc: the cosine polynomial is negated, which turns `cos` into `-cos`
/// for the quadrants where the result is negative.
const SIN_COS_POLYNOMIALS: [SinCosPolynomial; 2] = [
    SinCosPolynomial {
        cosine: [
            f64::from_bits(0x3ff0_0000_0000_0000),
            f64::from_bits(0xbfdf_ffff_fd0c_621c),
            f64::from_bits(0x3fa5_5553_e106_8f19),
            f64::from_bits(0xbf56_c087_e89a_359d),
            f64::from_bits(0x3ef9_9343_027b_f8c3),
        ],
        sine: SINE_POLYNOMIAL,
    },
    SinCosPolynomial {
        cosine: [
            f64::from_bits(0xbff0_0000_0000_0000),
            f64::from_bits(0x3fdf_ffff_fd0c_621c),
            f64::from_bits(0xbfa5_5553_e106_8f19),
            f64::from_bits(0x3f56_c087_e89a_359d),
            f64::from_bits(0xbef9_9343_027b_f8c3),
        ],
        sine: SINE_POLYNOMIAL,
    },
];

/// Sign of the sine in the quadrants 0 to 3 (`sign` of `__sincosf_table`).
const QUADRANT_SIGN: [f64; 4] = [1.0, -1.0, -1.0, 1.0];

/// 4 / pi to 192 bits, 8 new bits per entry (`__inv_pio4`).
const INVERSE_QUARTER_PI: [u32; 24] = [
    0xa2,
    0xa2f9,
    0xa2f983,
    0xa2f9_836e,
    0xf983_6e4e,
    0x836e_4e44,
    0x6e4e_4415,
    0x4e44_1529,
    0x4415_29fc,
    0x1529_fc27,
    0x29fc_2757,
    0xfc27_57d1,
    0x2757_d1f5,
    0x57d1_f534,
    0xd1f5_34dd,
    0xf534_ddc0,
    0x34dd_c0db,
    0xddc0_db62,
    0xc0db_6295,
    0xdb62_9599,
    0x6295_993c,
    0x9599_3c43,
    0x993c_4390,
    0x3c43_9041,
];

/// Bits 20 to 30 of the representation of `x`: the exponent and the 3 top bits of the
/// mantissa, without the sign bit. The thresholds of `sinf` and `cosf` compare these bits.
fn abstop12(x: f32) -> u32 {
    (x.to_bits() >> 20) & 0x7ff
}

/// `sinf` and `cosf` for 0.75 <= |x| < 120: reduces `x` to [-pi/4, pi/4] with one
/// multiply-subtract. `pi / 2` as an `f64` has 55 accurate bits and the worst cancellation is at
/// 6 * pi / 4, so the result is accurate for |x| <= 120. Returns the reduced value and the
/// quadrant.
fn reduce_fast(x: f64) -> (f64, i32) {
    // This is the generic version of glibc. Its AArch64 build uses a second version
    // (`TOINT_INTRINSICS`), which rounds half away from zero instead of truncating. For five
    // negative `f32` just past an odd multiple of pi / 4 (`-pi / 4` is one), the two versions
    // pick adjacent quadrants, but the final `sinf` and `cosf` are equal: the exhaustive test
    // compares every input with the AArch64 build. The multiply-subtract is fused, which
    // matters near the multiples of pi / 2.
    let r = x * HALF_PI_INVERSE;
    let n = ((r as i32) + 0x80_0000) >> 24;
    (fma(-f64::from(n), HALF_PI, x), n)
}

/// `sinf` and `cosf` for |x| >= 120: reduces `x` to a multiple of pi/2 with integer arithmetic,
/// from the 192 bits of 4 / pi. `bits` is the representation of `x` and the sign bit is ignored.
/// The 32 x 96 to 128 bit product is exact, so the result has 33 accurate bits. Returns the
/// reduced value and the quadrant.
fn reduce_large(bits: u32) -> (f64, i32) {
    let arr = &INVERSE_QUARTER_PI[((bits >> 26) & 15) as usize..];
    let shift = (bits >> 23) & 7;
    let mantissa = ((bits & 0xff_ffff) | 0x80_0000) << shift;
    // glibc multiplies two `uint32_t` for the first word: the product wraps around in 32 bits.
    let res0 = u64::from(mantissa.wrapping_mul(arr[0]));
    let res1 = u64::from(mantissa) * u64::from(arr[4]);
    let res2 = u64::from(mantissa) * u64::from(arr[8]);
    let mut res0 = (res2 >> 32) | (res0 << 32);
    res0 = res0.wrapping_add(res1);
    let n = res0.wrapping_add(1 << 61) >> 62;
    res0 = res0.wrapping_sub(n << 62);
    ((res0 as i64) as f64 * PI_63, n as i32)
}

/// `a * b + c` on `f64`, rounded once.
fn fma(a: f64, b: f64, c: f64) -> f64 {
    libm::fma(a, b, c)
}

/// The polynomial of `sinf` and `cosf` (`sinf_poly`): the sine of `x` when the quadrant `n` is
/// even, the cosine when it is odd. `x2` is `x * x`. Every `a + b * c` is a fused multiply-add
/// and the products shared by two terms are rounded, as in the code GCC generates for glibc.
fn sin_cos_polynomial(x: f64, x2: f64, p: &SinCosPolynomial, n: i32) -> f32 {
    if n & 1 == 0 {
        let x3 = x * x2;
        let s1 = fma(x2, p.sine[2], p.sine[1]);
        let x7 = x3 * x2;
        let s = fma(x3, p.sine[0], x);
        fma(x7, s1, s) as f32
    } else {
        let x4 = x2 * x2;
        let c2 = fma(x2, p.cosine[4], p.cosine[3]);
        let c1 = fma(x2, p.cosine[1], p.cosine[0]);
        let x6 = x4 * x2;
        let c = fma(x4, p.cosine[2], c1);
        fma(x6, c2, c) as f32
    }
}

/// Reduces `y`, finite with |y| >= 0.75, and returns the arguments of [`sin_cos_polynomial`]:
/// the reduced value with the sign of the quadrant (and of `y`) applied, its square, the
/// polynomial and the quadrant of the sine.
fn reduce(y: f32) -> (f64, f64, &'static SinCosPolynomial, i32) {
    let (x, n, sign) = if abstop12(y) < abstop12(120.0) {
        let (x, n) = reduce_fast(f64::from(y));
        (x, n, 0)
    } else {
        let bits = y.to_bits();
        let (x, n) = reduce_large(bits);
        (x, n, (bits >> 31) as i32)
    };
    // The sign of the sine in the quadrant, and for the large arguments the sign of `y`.
    let quadrant = n.wrapping_add(sign);
    let polynomial = &SIN_COS_POLYNOMIALS[((quadrant & 2) >> 1) as usize];
    (
        x * QUADRANT_SIGN[(quadrant & 3) as usize],
        x * x,
        polynomial,
        n,
    )
}

/// `sin(x)` on `f32`, bit-exact with glibc's `sinf`. The worst error is 0.5607 ulp.
pub(crate) fn sinf(y: f32) -> f32 {
    let top = abstop12(y);
    if top < abstop12(f32::from_bits(0x3f49_0fdb)) {
        // glibc compares the exponent and the 3 top bits of the mantissa of pi/4: |y| < 0.75.
        if top < abstop12(f32::from_bits(0x3980_0000)) {
            return y; // |y| < 2^-12: sin(y) ~= y.
        }
        let x = f64::from(y);
        return sin_cos_polynomial(x, x * x, &SIN_COS_POLYNOMIALS[0], 0);
    }
    if top >= abstop12(f32::INFINITY) {
        // Infinity: NaN. NaN: the same NaN, quiet.
        return if y.is_nan() { y + y } else { f32::NAN };
    }
    let (x, x2, polynomial, n) = reduce(y);
    sin_cos_polynomial(x, x2, polynomial, n)
}

/// `cos(x)` on `f32`, bit-exact with glibc's `cosf`. The worst error is 0.5607 ulp.
pub(crate) fn cosf(y: f32) -> f32 {
    let top = abstop12(y);
    if top < abstop12(f32::from_bits(0x3f49_0fdb)) {
        // glibc compares the exponent and the 3 top bits of the mantissa of pi/4: |y| < 0.75.
        if top < abstop12(f32::from_bits(0x3980_0000)) {
            return 1.0; // |y| < 2^-12: cos(y) ~= 1.
        }
        let x = f64::from(y);
        return sin_cos_polynomial(x, x * x, &SIN_COS_POLYNOMIALS[0], 1);
    }
    if top >= abstop12(f32::INFINITY) {
        // Infinity: NaN. NaN: the same NaN, quiet.
        return if y.is_nan() { y + y } else { f32::NAN };
    }
    let (x, x2, polynomial, n) = reduce(y);
    sin_cos_polynomial(x, x2, polynomial, n ^ 1)
}

/// `a * b + c` rounded once.
#[inline(always)]
pub(crate) fn mul_add(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(nanoglia_arm_vfma)]
    {
        let mut acc = c.to_bits();
        // SAFETY: the instructions only use the three general registers given and `s0`-`s2`,
        // declared as clobbered; every Arm M-profile hard-float target (VFPv4 and later) has
        // `vfma.f32` (see `build.rs`).
        unsafe {
            core::arch::asm!(
                "vmov s0, {a}",
                "vmov s1, {b}",
                "vmov s2, {acc}",
                "vfma.f32 s2, s0, s1",
                "vmov {acc}, s2",
                acc = inout(reg) acc,
                a = in(reg) a.to_bits(),
                b = in(reg) b.to_bits(),
                out("s0") _,
                out("s1") _,
                out("s2") _,
                options(pure, nomem, nostack, preserves_flags),
            );
        }
        f32::from_bits(acc)
    }
    #[cfg(not(nanoglia_arm_vfma))]
    {
        libm::fmaf(a, b, c)
    }
}

/// The sum of `term(k).0 * term(k).1` for `k` in `0..len`, as LiteRT's AArch64 build computes the
/// reduction loops of its reference `BATCH_MATMUL` and `L2_NORMALIZATION` (`total += a * b`, both
/// operands contiguous): Clang vectorizes them eight terms at a time, rounding each product and
/// adding them in order (a strict, in-order reduction), and fuses the multiply-add of the
/// `len % 8` terms left, which its scalar loop runs. Measured against LiteRT 2.3.0 for every
/// length from 1 to 40.
#[inline(always)]
pub(crate) fn dot_by_eight(len: usize, term: impl Fn(usize) -> (f32, f32)) -> f32 {
    let vectorized = len - len % 8;
    let mut total = 0.0f32;
    for k in 0..vectorized {
        let (a, b) = term(k);
        total += a * b;
    }
    for k in vectorized..len {
        let (a, b) = term(k);
        total = mul_add(a, b, total);
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe extern "C" {
        #[link_name = "expf"]
        fn c_expf(x: f32) -> f32;
        #[link_name = "tanhf"]
        fn c_tanhf(x: f32) -> f32;
        #[link_name = "sinf"]
        fn c_sinf(x: f32) -> f32;
        #[link_name = "cosf"]
        fn c_cosf(x: f32) -> f32;
    }

    /// Whether `a` and `b` are the same `f32`, or both NaN.
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    fn same(a: f32, b: f32) -> bool {
        a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
    }

    /// Spot-checks against the host C library (the full check covers all 2^32 inputs).
    #[test]
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    fn matches_glibc() {
        let mut bits = 0u32;
        for _ in 0..2_000_000 {
            bits = bits.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
            let x = f32::from_bits(bits);
            // SAFETY: plain C math functions.
            let (e, t, s, c) = unsafe { (c_expf(x), c_tanhf(x), c_sinf(x), c_cosf(x)) };
            assert!(
                expf(x).to_bits() == e.to_bits() || e.is_nan(),
                "expf({x:e})"
            );
            assert!(
                tanhf(x).to_bits() == t.to_bits() || t.is_nan(),
                "tanhf({x:e})"
            );
            assert!(same(sinf(x), s), "sinf({x:e})");
            assert!(same(cosf(x), c), "cosf({x:e})");
        }
    }

    /// Compares `sinf` and `cosf` with the host C library on every `f32` bit pattern, 2^32 of
    /// them, on all the cores. About 10 seconds in release mode, far too long in debug mode:
    /// `cargo test -p nanoglia-kernels --release --lib -- --ignored sin_cos_match_glibc`
    #[test]
    #[ignore = "checks all 2^32 inputs: run in release mode"]
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    fn sin_cos_match_glibc_everywhere() {
        assert_eq!(sin_cos_glibc_mismatches(1), (1 << 32, 0));
    }

    /// The same comparison on one bit pattern in 65,521 (a prime, so that every exponent and
    /// many mantissas are visited), fast enough for the normal test suite.
    #[test]
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    fn sin_cos_match_glibc_sampled() {
        let step = 65_521;
        assert_eq!(sin_cos_glibc_mismatches(step), ((1 << 32) / step + 1, 0));
    }

    /// Compares `sinf` and `cosf` with the host C library on the bit patterns `0, step, 2 * step,
    /// ...` below 2^32, on up to 8 threads. Returns the number of patterns visited and the number
    /// of mismatches, and prints each mismatch.
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    fn sin_cos_glibc_mismatches(step: u64) -> (u64, u64) {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(8)) as u64;
        let chunk = (1u64 << 32) / threads;
        std::thread::scope(|scope| {
            let workers: std::vec::Vec<_> = (0..threads)
                .map(|t| {
                    scope.spawn(move || {
                        let end = if t + 1 == threads {
                            1 << 32
                        } else {
                            (t + 1) * chunk
                        };
                        let mut mismatches = 0u64;
                        let mut visited = 0u64;
                        let first = (t * chunk).div_ceil(step) * step;
                        for bits in (first..end).step_by(step as usize) {
                            visited += 1;
                            let x = f32::from_bits(bits as u32);
                            // SAFETY: plain C math functions.
                            let (s, c) = unsafe { (c_sinf(x), c_cosf(x)) };
                            if !same(sinf(x), s) {
                                mismatches += 1;
                                std::eprintln!("sinf({x:e}) bits {bits:#010x}");
                            }
                            if !same(cosf(x), c) {
                                mismatches += 1;
                                std::eprintln!("cosf({x:e}) bits {bits:#010x}");
                            }
                        }
                        (visited, mismatches)
                    })
                })
                .collect();
            workers
                .into_iter()
                .map(|w| w.join().unwrap())
                .fold((0, 0), |(a, b), (c, d)| (a + c, b + d))
        })
    }

    #[test]
    fn special_values() {
        assert_eq!(expf(0.0), 1.0);
        assert_eq!(expf(f32::NEG_INFINITY), 0.0);
        assert_eq!(expf(100.0), f32::INFINITY);
        assert_eq!(expf(-120.0), 0.0);
        assert!(expf(f32::NAN).is_nan());
        assert_eq!(tanhf(0.0).to_bits(), 0.0f32.to_bits());
        assert_eq!(tanhf(-0.0).to_bits(), (-0.0f32).to_bits());
        assert_eq!(tanhf(f32::INFINITY), 1.0);
        assert_eq!(tanhf(-20.0), -1.0 + f32::from_bits(0x3300_0000));
        assert!(tanhf(f32::NAN).is_nan());
        assert_eq!(sinf(0.0).to_bits(), 0.0f32.to_bits());
        assert_eq!(sinf(-0.0).to_bits(), (-0.0f32).to_bits());
        assert_eq!(cosf(0.0), 1.0);
        assert_eq!(cosf(-0.0), 1.0);
        for x in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            assert!(sinf(x).is_nan() && cosf(x).is_nan());
        }
        assert_eq!(mul_add(2.0, 3.0, 1.0), 7.0);
        // 1 + 2^-23 squared needs the fused rounding to keep the 2^-46 term.
        let a = 1.0 + f32::EPSILON;
        assert_eq!(
            mul_add(a, a, -1.0),
            2.0 * f32::EPSILON + f32::EPSILON * f32::EPSILON
        );
    }

    /// Values that cross the three reductions of `sinf` and `cosf` (none, one multiply-subtract
    /// and the 192-bit table), with the results of glibc 2.41.
    #[test]
    fn sin_cos_special_values() {
        // Subnormal and tiny arguments: sin(x) = x and cos(x) = 1.
        for x in [f32::from_bits(1), f32::MIN_POSITIVE, 1e-4, -1e-4] {
            assert_eq!(sinf(x), x);
            assert_eq!(cosf(x), 1.0);
        }
        assert_eq!(sinf(1.0), f32::from_bits(0x3f57_6aa4));
        assert_eq!(cosf(1.0), f32::from_bits(0x3f0a_5140));
        assert_eq!(sinf(-1.0), -sinf(1.0));
        assert_eq!(cosf(-1.0), cosf(1.0));
        // Multiples of pi / 2 as `f32`: the sine or the cosine is the rounding error of pi.
        let half_pi = core::f32::consts::FRAC_PI_2;
        assert_eq!(sinf(half_pi), 1.0);
        assert_eq!(cosf(half_pi), f32::from_bits(0xb33b_bd2e));
        assert_eq!(sinf(core::f32::consts::PI), f32::from_bits(0xb3bb_bd2e));
        assert_eq!(cosf(core::f32::consts::PI), -1.0);
        assert_eq!(
            sinf(2.0 * core::f32::consts::PI),
            f32::from_bits(0x343b_bd2e)
        );
        // Large arguments, from 120 up to the largest `f32`.
        assert_eq!(sinf(120.0), f32::from_bits(0x3f14_a2ef));
        assert_eq!(cosf(120.0), f32::from_bits(0x3f50_6e2a));
        assert_eq!(sinf(1e30), f32::from_bits(0xbf4a_89b0));
        assert_eq!(cosf(1e30), f32::from_bits(0xbf1c_9222));
        assert_eq!(sinf(f32::MAX), f32::from_bits(0xbf05_99b3));
        assert_eq!(cosf(f32::MAX), f32::from_bits(0x3f5a_5f96));
        assert_eq!(sinf(-f32::MAX), -sinf(f32::MAX));
        assert_eq!(cosf(-f32::MAX), cosf(f32::MAX));
    }

    #[test]
    fn dot_by_eight_fuses_the_remainder_only() {
        // (1 + 2^-12)^2 - 1: the fused multiply-add keeps the 2^-24 term, the rounded product
        // loses it.
        let a = 1.0 + 1.0 / 4096.0;
        let fused = 1.0 / 2048.0 + 1.0 / 16_777_216.0;
        let rounded = 1.0 / 2048.0;
        // -1, zeros, then a * a: the last term decides.
        let dot = |n: usize| {
            dot_by_eight(n, |k| match k {
                0 => (-1.0, 1.0),
                k if k + 1 == n => (a, a),
                _ => (0.0, 0.0),
            })
        };
        assert_eq!(dot(4), fused);
        assert_eq!(dot(8), rounded);
        assert_eq!(dot(9), fused);
        assert_eq!(dot(16), rounded);
        assert_eq!(dot(17), fused);
    }
}
