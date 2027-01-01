use std::array::from_fn;
use std::sync::Arc;

use memmap2::Mmap;

enum Storage {
    Mapped { file: Arc<Mmap>, offset: usize },
    Owned(Vec<i8>),
}

/// Column-major int8 matrix: each of the `cols` columns is `width` contiguous
/// bytes.
pub struct Weights {
    storage: Storage,
    width: usize,
    cols: usize,
}

impl Weights {
    pub fn mapped(file: Arc<Mmap>, offset: usize, width: usize, cols: usize) -> Self {
        assert!(offset + width * cols <= file.len());
        Self {
            storage: Storage::Mapped { file, offset },
            width,
            cols,
        }
    }

    pub fn owned(columns: Vec<i8>, width: usize) -> Self {
        assert_eq!(columns.len() % width, 0);
        Self {
            cols: columns.len() / width,
            storage: Storage::Owned(columns),
            width,
        }
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn as_slice(&self) -> &[i8] {
        match &self.storage {
            Storage::Owned(columns) => columns,
            Storage::Mapped { file, offset } => {
                let bytes = &file[*offset..offset + self.width * self.cols];
                unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<i8>(), bytes.len()) }
            }
        }
    }

    pub fn column(&self, index: usize) -> &[i8] {
        &self.as_slice()[index * self.width..(index + 1) * self.width]
    }

    pub fn select_columns(&self, indices: impl ExactSizeIterator<Item = usize>) -> Self {
        let mut columns = Vec::with_capacity(indices.len() * self.width);
        for index in indices {
            columns.extend_from_slice(self.column(index));
        }
        Self::owned(columns, self.width)
    }
}

/// Input bytes to work through before moving on to the next columns, so that
/// they stay in the L1 cache along with a tile of weights.
const INPUT_BLOCK: usize = 16 * 1024;
const TILE_COLS: usize = 4;

/// Computes the dot products of a tile: some rows of the input with some
/// columns of the weights.
trait Kernel {
    /// How many rows to take at once, at most 4.
    const TILE_ROWS: usize;

    /// Writes `R` rows of `C` sums, `stride` apart.
    ///
    /// # Safety
    /// `rows` must point to `R * width` readable bytes, none of them -128,
    /// `cols` to `C * width`, and `out` to `R` writable rows. The CPU must
    /// support the kernel.
    unsafe fn tile<const R: usize, const C: usize>(
        rows: *const i8,
        cols: *const i8,
        width: usize,
        out: *mut i32,
        stride: usize,
    );
}

/// # Safety
/// The CPU must support the kernel.
#[inline(always)]
unsafe fn multiply<K: Kernel>(input: &[i8], columns: &[i8], width: usize, out: &mut [i32]) {
    #[inline(always)]
    unsafe fn tile_row<K: Kernel, const C: usize>(
        input: &[i8],
        columns: *const i8,
        width: usize,
        out: *mut i32,
        stride: usize,
    ) {
        let rows = input.len() / width;
        let mut row = 0;
        while row < rows {
            let taken = (rows - row).min(K::TILE_ROWS);
            unsafe {
                let input = input.as_ptr().add(row * width);
                let out = out.add(row * stride);
                match taken {
                    1 => K::tile::<1, C>(input, columns, width, out, stride),
                    2 => K::tile::<2, C>(input, columns, width, out, stride),
                    3 => K::tile::<3, C>(input, columns, width, out, stride),
                    _ => K::tile::<4, C>(input, columns, width, out, stride),
                }
            }
            row += taken;
        }
    }

    let cols = columns.len() / width;
    assert_eq!(columns.len(), cols * width);
    assert_eq!(out.len() * width, input.len() * cols);
    let block_rows = (INPUT_BLOCK / width).next_multiple_of(4).max(4);
    let blocks = input.chunks(block_rows * width);
    for (input, out) in blocks.zip(out.chunks_mut(block_rows * cols)) {
        let mut col = 0;
        while col < cols {
            unsafe {
                let columns = columns.as_ptr().add(col * width);
                let out = out.as_mut_ptr().add(col);
                if cols - col >= TILE_COLS {
                    tile_row::<K, TILE_COLS>(input, columns, width, out, cols);
                    col += TILE_COLS;
                } else {
                    tile_row::<K, 1>(input, columns, width, out, cols);
                    col += 1;
                }
            }
        }
    }
}

/// # Safety
/// `a` and `b` must point to `to` readable bytes.
#[inline(always)]
unsafe fn dot_from(a: *const i8, b: *const i8, from: usize, to: usize) -> i32 {
    (from..to)
        .map(|k| unsafe { i32::from(*a.add(k)) * i32::from(*b.add(k)) })
        .sum()
}

/// A kernel made of independent accumulator registers, one per row and column.
trait Accumulate {
    const TILE_ROWS: usize;
    const BYTES: usize;
    type Bytes: Copy;
    type Sums: Copy;

    unsafe fn zero() -> Self::Sums;
    unsafe fn load(from: *const i8) -> Self::Bytes;
    unsafe fn dot(sums: Self::Sums, input: Self::Bytes, weights: Self::Bytes) -> Self::Sums;
    unsafe fn store_sum(sums: Self::Sums, out: *mut i32);
    unsafe fn store_four_sums(sums: [Self::Sums; 4], out: *mut i32);
}

impl<A: Accumulate> Kernel for A {
    const TILE_ROWS: usize = <A as Accumulate>::TILE_ROWS;

    #[inline(always)]
    unsafe fn tile<const R: usize, const C: usize>(
        rows: *const i8,
        cols: *const i8,
        width: usize,
        out: *mut i32,
        stride: usize,
    ) {
        unsafe {
            let mut sums = [[A::zero(); C]; R];
            let whole = width / A::BYTES * A::BYTES;
            let mut k = 0;
            while k < whole {
                let input: [A::Bytes; R] = from_fn(|r| A::load(rows.add(r * width + k)));
                for c in 0..C {
                    let weights = A::load(cols.add(c * width + k));
                    for r in 0..R {
                        sums[r][c] = A::dot(sums[r][c], input[r], weights);
                    }
                }
                k += A::BYTES;
            }
            for (r, sums) in sums.iter().enumerate() {
                let out = out.add(r * stride);
                if C == 4 {
                    A::store_four_sums(from_fn(|c| sums[c]), out);
                } else {
                    for (c, &sums) in sums.iter().enumerate() {
                        A::store_sum(sums, out.add(c));
                    }
                }
                if whole < width {
                    for c in 0..C {
                        *out.add(c) +=
                            dot_from(rows.add(r * width), cols.add(c * width), whole, width);
                    }
                }
            }
        }
    }
}

struct Portable;

impl Kernel for Portable {
    const TILE_ROWS: usize = 1;

    #[inline(always)]
    unsafe fn tile<const R: usize, const C: usize>(
        rows: *const i8,
        cols: *const i8,
        width: usize,
        out: *mut i32,
        stride: usize,
    ) {
        for (r, c) in (0..R).flat_map(|r| (0..C).map(move |c| (r, c))) {
            unsafe {
                *out.add(r * stride + c) =
                    dot_from(rows.add(r * width), cols.add(c * width), 0, width);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod aarch64 {
    use std::arch::aarch64::*;
    use std::arch::asm;

    use super::Accumulate;

    pub struct Neon;

    impl Accumulate for Neon {
        const TILE_ROWS: usize = 4;
        const BYTES: usize = 16;
        type Bytes = int8x16_t;
        type Sums = int32x4_t;

        #[inline(always)]
        unsafe fn zero() -> int32x4_t {
            unsafe { vdupq_n_s32(0) }
        }

        #[inline(always)]
        unsafe fn load(from: *const i8) -> int8x16_t {
            unsafe { vld1q_s8(from) }
        }

        #[inline(always)]
        unsafe fn dot(sums: int32x4_t, input: int8x16_t, weights: int8x16_t) -> int32x4_t {
            unsafe {
                let low = vmull_s8(vget_low_s8(input), vget_low_s8(weights));
                vpadalq_s16(sums, vmlal_high_s8(low, input, weights))
            }
        }

        #[inline(always)]
        unsafe fn store_sum(sums: int32x4_t, out: *mut i32) {
            unsafe { *out = vaddvq_s32(sums) }
        }

        #[inline(always)]
        unsafe fn store_four_sums([a, b, c, d]: [int32x4_t; 4], out: *mut i32) {
            unsafe { vst1q_s32(out, vpaddq_s32(vpaddq_s32(a, b), vpaddq_s32(c, d))) }
        }
    }

    pub struct Dotprod;

    impl Accumulate for Dotprod {
        const TILE_ROWS: usize = 4;
        const BYTES: usize = 16;
        type Bytes = int8x16_t;
        type Sums = int32x4_t;

        #[inline(always)]
        unsafe fn zero() -> int32x4_t {
            unsafe { Neon::zero() }
        }

        #[inline(always)]
        unsafe fn load(from: *const i8) -> int8x16_t {
            unsafe { Neon::load(from) }
        }

        #[inline(always)]
        unsafe fn dot(mut sums: int32x4_t, input: int8x16_t, weights: int8x16_t) -> int32x4_t {
            // The intrinsic for this instruction is not stable.
            unsafe {
                asm!(
                    "sdot {sums:v}.4s, {input:v}.16b, {weights:v}.16b",
                    sums = inout(vreg) sums,
                    input = in(vreg) input,
                    weights = in(vreg) weights,
                    options(pure, nomem, nostack, preserves_flags),
                );
            }
            sums
        }

        #[inline(always)]
        unsafe fn store_sum(sums: int32x4_t, out: *mut i32) {
            unsafe { Neon::store_sum(sums, out) }
        }

        #[inline(always)]
        unsafe fn store_four_sums(sums: [int32x4_t; 4], out: *mut i32) {
            unsafe { Neon::store_four_sums(sums, out) }
        }
    }

    #[target_feature(enable = "neon,dotprod")]
    pub fn multiply_dotprod(input: &[i8], columns: &[i8], width: usize, out: &mut [i32]) {
        unsafe { super::multiply::<Dotprod>(input, columns, width, out) }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86_64 {
    use std::arch::x86_64::*;

    use super::Accumulate;

    pub struct Avx2;

    impl Accumulate for Avx2 {
        const TILE_ROWS: usize = 2;
        const BYTES: usize = 32;
        type Bytes = __m256i;
        type Sums = __m256i;

        #[inline(always)]
        unsafe fn zero() -> __m256i {
            unsafe { _mm256_setzero_si256() }
        }

        #[inline(always)]
        unsafe fn load(from: *const i8) -> __m256i {
            unsafe { _mm256_loadu_si256(from.cast()) }
        }

        #[inline(always)]
        unsafe fn dot(sums: __m256i, input: __m256i, weights: __m256i) -> __m256i {
            unsafe {
                // The weights' sign moves to the input, which has no -128 whose
                // negation would overflow.
                let magnitude = _mm256_abs_epi8(weights);
                let pairs = _mm256_maddubs_epi16(magnitude, _mm256_sign_epi8(input, weights));
                _mm256_add_epi32(sums, _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)))
            }
        }

        #[inline(always)]
        unsafe fn store_sum(sums: __m256i, out: *mut i32) {
            let mut lanes = [0; 8];
            unsafe {
                _mm256_storeu_si256(lanes.as_mut_ptr().cast(), sums);
                *out = lanes.iter().sum();
            }
        }

        #[inline(always)]
        unsafe fn store_four_sums([a, b, c, d]: [__m256i; 4], out: *mut i32) {
            unsafe {
                let sums = _mm256_hadd_epi32(_mm256_hadd_epi32(a, b), _mm256_hadd_epi32(c, d));
                let sums = _mm_add_epi32(
                    _mm256_castsi256_si128(sums),
                    _mm256_extracti128_si256::<1>(sums),
                );
                _mm_storeu_si128(out.cast(), sums);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub fn multiply_avx2(input: &[i8], columns: &[i8], width: usize, out: &mut [i32]) {
        unsafe { super::multiply::<Avx2>(input, columns, width, out) }
    }
}

// Written as a whole function because Rust has no stable NEON for 32-bit ARM:
// neither the intrinsics nor the register class for inline assembly.
#[cfg(all(target_arch = "arm", any(target_os = "android", target_os = "linux")))]
mod arm {
    use std::arch::global_asm;
    use std::ffi::c_ulong;

    use super::{Kernel, Portable};

    const BYTES: usize = 16;

    global_asm!(
        ".pushsection .text.slimt_neon_tile,\"ax\",%progbits",
        ".syntax unified",
        ".fpu neon",
        ".macro slimt_neon_dot sums, input_low, input_high",
        "vmull.s8 q3, \\input_low, d4",
        "vmlal.s8 q3, \\input_high, d5",
        "vpadal.s16 \\sums, q3",
        ".endm",
        ".macro slimt_neon_column pointer, first, second, rows",
        "vld1.8 {{d4, d5}}, [\\pointer]!",
        "slimt_neon_dot \\first, d0, d1",
        ".if \\rows == 2",
        "slimt_neon_dot \\second, d2, d3",
        ".endif",
        ".endm",
        ".macro slimt_neon_tile name, rows",
        ".hidden \\name",
        ".globl \\name",
        ".type \\name, %function",
        ".p2align 4",
        ".arm",
        "\\name:",
        "push {{r4, r5, r6, r7, r8, lr}}",
        "ldr r12, [sp, #24]",
        "add r4, r0, r2",
        "add r5, r1, r2",
        "add r6, r5, r2",
        "add r7, r6, r2",
        "lsr r8, r2, #4",
        "vmov.i32 q8, #0",
        "vmov.i32 q9, #0",
        "vmov.i32 q10, #0",
        "vmov.i32 q11, #0",
        "vmov.i32 q12, #0",
        "vmov.i32 q13, #0",
        "vmov.i32 q14, #0",
        "vmov.i32 q15, #0",
        "1:",
        "vld1.8 {{d0, d1}}, [r0]!",
        ".if \\rows == 2",
        "vld1.8 {{d2, d3}}, [r4]!",
        ".endif",
        "slimt_neon_column r1, q8, q12, \\rows",
        "slimt_neon_column r5, q9, q13, \\rows",
        "slimt_neon_column r6, q10, q14, \\rows",
        "slimt_neon_column r7, q11, q15, \\rows",
        "subs r8, r8, #1",
        "bne 1b",
        "vpadd.i32 d0, d16, d17",
        "vpadd.i32 d1, d18, d19",
        "vpadd.i32 d2, d20, d21",
        "vpadd.i32 d3, d22, d23",
        "vpadd.i32 d0, d0, d1",
        "vpadd.i32 d1, d2, d3",
        "vst1.32 {{d0, d1}}, [r3]",
        ".if \\rows == 2",
        "add r3, r3, r12, lsl #2",
        "vpadd.i32 d0, d24, d25",
        "vpadd.i32 d1, d26, d27",
        "vpadd.i32 d2, d28, d29",
        "vpadd.i32 d3, d30, d31",
        "vpadd.i32 d0, d0, d1",
        "vpadd.i32 d1, d2, d3",
        "vst1.32 {{d0, d1}}, [r3]",
        ".endif",
        "pop {{r4, r5, r6, r7, r8, pc}}",
        ".size \\name, . - \\name",
        ".endm",
        "slimt_neon_tile slimt_neon_tile_1x4, 1",
        "slimt_neon_tile slimt_neon_tile_2x4, 2",
        ".popsection",
    );

    unsafe extern "C" {
        fn slimt_neon_tile_1x4(
            rows: *const i8,
            cols: *const i8,
            width: usize,
            out: *mut i32,
            stride: usize,
        );
        fn slimt_neon_tile_2x4(
            rows: *const i8,
            cols: *const i8,
            width: usize,
            out: *mut i32,
            stride: usize,
        );
        fn getauxval(kind: c_ulong) -> c_ulong;
    }

    pub fn has_neon() -> bool {
        const AT_HWCAP: c_ulong = 16;
        const HWCAP_NEON: c_ulong = 1 << 12;
        unsafe { getauxval(AT_HWCAP) & HWCAP_NEON != 0 }
    }

    pub struct Neon;

    impl Kernel for Neon {
        const TILE_ROWS: usize = 2;

        #[inline(always)]
        unsafe fn tile<const R: usize, const C: usize>(
            rows: *const i8,
            cols: *const i8,
            width: usize,
            out: *mut i32,
            stride: usize,
        ) {
            unsafe {
                match (R, C, width % BYTES) {
                    (1, 4, 0) => slimt_neon_tile_1x4(rows, cols, width, out, stride),
                    (2, 4, 0) => slimt_neon_tile_2x4(rows, cols, width, out, stride),
                    _ => Portable::tile::<R, C>(rows, cols, width, out, stride),
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InstructionSet {
    #[cfg(target_arch = "aarch64")]
    Dotprod,
    #[cfg(target_arch = "aarch64")]
    Neon,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(all(target_arch = "arm", any(target_os = "android", target_os = "linux")))]
    Neon,
    Portable,
}

/// The int8 matrix multiplication for the instruction set of this machine.
#[derive(Clone, Copy)]
pub struct Gemm(InstructionSet);

impl Gemm {
    /// Fastest first.
    fn supported() -> Vec<Self> {
        let mut supported = Vec::new();
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                supported.push(Self(InstructionSet::Dotprod));
            }
            supported.push(Self(InstructionSet::Neon));
        }
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            supported.push(Self(InstructionSet::Avx2));
        }
        #[cfg(all(target_arch = "arm", any(target_os = "android", target_os = "linux")))]
        if arm::has_neon() {
            supported.push(Self(InstructionSet::Neon));
        }
        supported.push(Self(InstructionSet::Portable));
        supported
    }

    pub fn detect() -> Self {
        Self::supported()[0]
    }

    /// `input` holds rows of `weights.width()` values in `-127..=127`. Writes
    /// one row of `weights.cols()` sums for each.
    pub fn multiply(self, input: &[i8], weights: &Weights, out: &mut [i32]) {
        let (width, cols) = (weights.width, weights.cols);
        assert_eq!(input.len() % width, 0);
        assert_eq!(out.len(), input.len() / width * cols);
        debug_assert!(!input.contains(&i8::MIN));
        if out.is_empty() {
            return;
        }
        let columns = weights.as_slice();
        // SAFETY: `supported` only offers what the CPU has.
        unsafe {
            match self.0 {
                #[cfg(target_arch = "aarch64")]
                InstructionSet::Dotprod => aarch64::multiply_dotprod(input, columns, width, out),
                #[cfg(target_arch = "aarch64")]
                InstructionSet::Neon => multiply::<aarch64::Neon>(input, columns, width, out),
                #[cfg(target_arch = "x86_64")]
                InstructionSet::Avx2 => x86_64::multiply_avx2(input, columns, width, out),
                #[cfg(all(target_arch = "arm", any(target_os = "android", target_os = "linux")))]
                InstructionSet::Neon => multiply::<arm::Neon>(input, columns, width, out),
                InstructionSet::Portable => multiply::<Portable>(input, columns, width, out),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exact(input: &[i8], weights: &Weights) -> Vec<i32> {
        input
            .chunks_exact(weights.width)
            .flat_map(|row| {
                (0..weights.cols).map(|c| {
                    row.iter()
                        .zip(weights.column(c))
                        .map(|(&a, &b)| i32::from(a) * i32::from(b))
                        .sum()
                })
            })
            .collect()
    }

    #[test]
    fn multiply_matches_exact_sums() {
        let mut state = 1u32;
        let mut random = |n: usize, lowest: i32| -> Vec<i8> {
            (0..n)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (((state >> 16) as i32) % (128 - lowest) + lowest) as i8
                })
                .collect()
        };
        for gemm in Gemm::supported() {
            for width in [1, 24, 32, 256, 1536] {
                for (rows, cols) in [(1, 8), (2, 5), (3, 7), (4, 4), (5, 1), (6, 8), (67, 6)] {
                    let input = random(rows * width, -127);
                    let weights = Weights::owned(random(width * cols, -128), width);
                    let mut out = vec![-1; rows * cols];
                    gemm.multiply(&input, &weights, &mut out);
                    let expected = exact(&input, &weights);
                    assert_eq!(out, expected, "{:?} {rows}x{width}x{cols}", gemm.0);
                }
            }
        }
    }

    #[test]
    fn extreme_values_do_not_overflow() {
        let width = 1536;
        for gemm in Gemm::supported() {
            for (a, b) in [
                (127, 127),
                (-127, 127),
                (-127, -127),
                (127, -128),
                (-127, -128),
            ] {
                let weights = Weights::owned(vec![b; width * 8], width);
                let input = vec![a; width * 6];
                let mut out = vec![0; 6 * 8];
                gemm.multiply(&input, &weights, &mut out);
                assert_eq!(out, exact(&input, &weights), "{:?} {a}*{b}", gemm.0);
            }
        }
    }
}
