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
const CACHE_LINE: usize = 64;

/// How far ahead to fetch weights. Decoding goes through more of them than fit
/// in the cache at every step, and the jumps from column to column keep the
/// hardware from noticing the pattern.
const PREFETCH: usize = 2048;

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

/// Multiplies all rows of `input` with one tile of columns.
///
/// # Safety
/// As for `Kernel::tile`.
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

/// # Safety
/// The CPU must support the kernel.
#[inline(always)]
unsafe fn multiply<K: Kernel>(input: &[i8], columns: &[i8], width: usize, out: &mut [i32]) {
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
    fn prefetch(address: *const i8);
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
                if k.is_multiple_of(CACHE_LINE) {
                    for c in 0..C {
                        A::prefetch(cols.wrapping_add(c * width + k + PREFETCH));
                    }
                }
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
    use std::array::from_fn;

    use super::{Accumulate, INPUT_BLOCK, PREFETCH, multiply, tile_row};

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
        fn prefetch(address: *const i8) {
            unsafe {
                asm!(
                    "prfm pldl1keep, [{}]",
                    in(reg) address,
                    options(readonly, nostack, preserves_flags),
                );
            }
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
        fn prefetch(address: *const i8) {
            Neon::prefetch(address);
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

    /// # Safety
    /// The CPU must support dotprod.
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn multiply_out_of_order(
        input: &[i8],
        columns: &[i8],
        width: usize,
        out: &mut [i32],
    ) {
        unsafe { multiply::<Dotprod>(input, columns, width, out) }
    }

    /// # Safety
    /// The CPU must support dotprod.
    pub unsafe fn multiply_dotprod(input: &[i8], columns: &[i8], width: usize, out: &mut [i32]) {
        // Asked every time, as the scheduler moves threads between big and
        // little cores. Asking costs a trap into the kernel, which only pays
        // off when there are enough rows for the answer to matter.
        let rows = input.len() / width;
        unsafe {
            if rows >= MIN_GROUP && runs_in_order() {
                multiply_in_order(input, columns, width, out);
            } else {
                multiply_out_of_order(input, columns, width, out);
            }
        }
    }

    #[cfg(any(target_os = "android", target_os = "linux"))]
    fn runs_in_order() -> bool {
        const HWCAP_CPUID: std::ffi::c_ulong = 1 << 11;
        const ARM: u64 = 0x41;
        const CORTEX_A55: u64 = 0xD05;
        const CORTEX_A510: u64 = 0xD46;
        const CORTEX_A520: u64 = 0xD80;
        if super::hardware_capabilities() & HWCAP_CPUID == 0 {
            return false;
        }
        let id: u64;
        unsafe { asm!("mrs {}, midr_el1", out(reg) id, options(nomem, nostack, preserves_flags)) };
        let (implementer, part) = (id >> 24 & 0xFF, id >> 4 & 0xFFF);
        implementer == ARM && matches!(part, CORTEX_A55 | CORTEX_A510 | CORTEX_A520)
    }

    #[cfg(not(any(target_os = "android", target_os = "linux")))]
    fn runs_in_order() -> bool {
        false
    }

    const GROUP: usize = 8;
    /// Fewer rows than this are faster without padding them to a whole group.
    const MIN_GROUP: usize = 5;
    const DEPTH: usize = 16;

    /// In-order cores stall on 16-byte loads but can issue 8-byte ones along
    /// with arithmetic. Interleaving the input rows also halves the loads, and
    /// avoids summing across registers in the end.
    ///
    /// # Safety
    /// The CPU must support dotprod.
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn multiply_in_order(input: &[i8], columns: &[i8], width: usize, out: &mut [i32]) {
        let cols = columns.len() / width;
        let rows = input.len() / width;
        assert_eq!(columns.len(), cols * width);
        assert_eq!(input.len(), rows * width);
        assert_eq!(out.len(), rows * cols);
        let grouped_rows = match rows % GROUP {
            MIN_GROUP.. => rows,
            _ => rows / GROUP * GROUP,
        };
        if !width.is_multiple_of(DEPTH) || grouped_rows == 0 {
            return unsafe { multiply_out_of_order(input, columns, width, out) };
        }
        let (input, rest) = input.split_at(grouped_rows * width);
        let (out, rest_out) = out.split_at_mut(grouped_rows * cols);
        unsafe { multiply_out_of_order(rest, columns, width, rest_out) };

        let padding = vec![0; width];
        let block_rows = (INPUT_BLOCK / width / GROUP).max(1) * GROUP;
        let mut packed = vec![0; block_rows * width];
        let blocks = input.chunks(block_rows * width);
        for (input, out) in blocks.zip(out.chunks_mut(block_rows * cols)) {
            let groups = input.chunks(GROUP * width);
            for (group, packed) in groups.zip(packed.chunks_exact_mut(GROUP * width)) {
                let mut rows = group.chunks_exact(width);
                interleave(from_fn(|_| rows.next().unwrap_or(&padding)), packed);
            }
            let tiles = columns.chunks_exact(GROUP * width);
            let rest = tiles.remainder().chunks_exact(width);
            let first_rest = cols / GROUP * GROUP;
            for (i, tile) in tiles.enumerate() {
                let groups = packed.chunks_exact(GROUP * width);
                for (packed, out) in groups.zip(out.chunks_mut(GROUP * cols)) {
                    let sums = group_dots(packed, tile, width);
                    for (sums, row) in sums.iter().zip(out.chunks_exact_mut(cols)) {
                        row[i * GROUP..][..GROUP].copy_from_slice(sums);
                    }
                }
            }
            for (i, column) in rest.enumerate() {
                unsafe {
                    let out = out.as_mut_ptr().add(first_rest + i);
                    tile_row::<Dotprod, 1>(input, column.as_ptr(), width, out, cols);
                }
            }
        }
    }

    /// Stores 4 bytes of each row in turn, and then the next 4.
    #[target_feature(enable = "neon")]
    fn interleave(rows: [&[i8]; GROUP], packed: &mut [i8]) {
        for (half, rows) in rows.as_chunks::<4>().0.iter().enumerate() {
            let chunks = rows.map(|row| row.as_chunks::<DEPTH>().0);
            for (k, packed) in packed
                .as_chunks_mut::<{ GROUP * DEPTH }>()
                .0
                .iter_mut()
                .enumerate()
            {
                let [a, b, c, d] =
                    chunks.map(|row| vreinterpretq_s32_s8(unsafe { vld1q_s8(row[k].as_ptr()) }));
                for (i, lanes) in transpose([a, b, c, d]).into_iter().enumerate() {
                    let out = &mut packed[i * 2 * DEPTH + half * DEPTH..][..DEPTH];
                    unsafe { vst1q_s8(out.as_mut_ptr(), vreinterpretq_s8_s32(lanes)) };
                }
            }
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn transpose([a, b, c, d]: [int32x4_t; 4]) -> [int32x4_t; 4] {
        let ab_even = vreinterpretq_s64_s32(vtrn1q_s32(a, b));
        let ab_odd = vreinterpretq_s64_s32(vtrn2q_s32(a, b));
        let cd_even = vreinterpretq_s64_s32(vtrn1q_s32(c, d));
        let cd_odd = vreinterpretq_s64_s32(vtrn2q_s32(c, d));
        [
            vreinterpretq_s32_s64(vtrn1q_s64(ab_even, cd_even)),
            vreinterpretq_s32_s64(vtrn1q_s64(ab_odd, cd_odd)),
            vreinterpretq_s32_s64(vtrn2q_s64(ab_even, cd_even)),
            vreinterpretq_s32_s64(vtrn2q_s64(ab_odd, cd_odd)),
        ]
    }

    /// One 4-byte lane of each of the 8 weight columns (v0-v7) times the 8
    /// interleaved rows in two input registers. Each of the 16 products can be
    /// followed by an instruction to issue along with it.
    macro_rules! dots {
        ($lane:literal, $rows:literal, $more_rows:literal) => {
            dots!(
                $lane, $rows, $more_rows, "", "", "", "", "", "", "", "", "", "", "", "", "", "",
                "", ""
            )
        };
        (
            $lane:literal, $rows:literal, $more_rows:literal,
            $a:literal, $b:literal, $c:literal, $d:literal,
            $e:literal, $f:literal, $g:literal, $h:literal,
            $i:literal, $j:literal, $k:literal, $l:literal,
            $m:literal, $n:literal, $o:literal, $p:literal
        ) => {
            concat!(
                "sdot v16.4s, ",
                $rows,
                ".16b, v0.4b[",
                $lane,
                "]\n",
                $a,
                "\n",
                "sdot v17.4s, ",
                $more_rows,
                ".16b, v0.4b[",
                $lane,
                "]\n",
                $b,
                "\n",
                "sdot v18.4s, ",
                $rows,
                ".16b, v1.4b[",
                $lane,
                "]\n",
                $c,
                "\n",
                "sdot v19.4s, ",
                $more_rows,
                ".16b, v1.4b[",
                $lane,
                "]\n",
                $d,
                "\n",
                "sdot v20.4s, ",
                $rows,
                ".16b, v2.4b[",
                $lane,
                "]\n",
                $e,
                "\n",
                "sdot v21.4s, ",
                $more_rows,
                ".16b, v2.4b[",
                $lane,
                "]\n",
                $f,
                "\n",
                "sdot v22.4s, ",
                $rows,
                ".16b, v3.4b[",
                $lane,
                "]\n",
                $g,
                "\n",
                "sdot v23.4s, ",
                $more_rows,
                ".16b, v3.4b[",
                $lane,
                "]\n",
                $h,
                "\n",
                "sdot v24.4s, ",
                $rows,
                ".16b, v4.4b[",
                $lane,
                "]\n",
                $i,
                "\n",
                "sdot v25.4s, ",
                $more_rows,
                ".16b, v4.4b[",
                $lane,
                "]\n",
                $j,
                "\n",
                "sdot v26.4s, ",
                $rows,
                ".16b, v5.4b[",
                $lane,
                "]\n",
                $k,
                "\n",
                "sdot v27.4s, ",
                $more_rows,
                ".16b, v5.4b[",
                $lane,
                "]\n",
                $l,
                "\n",
                "sdot v28.4s, ",
                $rows,
                ".16b, v6.4b[",
                $lane,
                "]\n",
                $m,
                "\n",
                "sdot v29.4s, ",
                $more_rows,
                ".16b, v6.4b[",
                $lane,
                "]\n",
                $n,
                "\n",
                "sdot v30.4s, ",
                $rows,
                ".16b, v7.4b[",
                $lane,
                "]\n",
                $o,
                "\n",
                "sdot v31.4s, ",
                $more_rows,
                ".16b, v7.4b[",
                $lane,
                "]\n",
                $p,
                "\n",
            )
        };
    }

    /// The first lane of every step finishes loading what that step needs, so
    /// the last step can share it without reading beyond the operands.
    macro_rules! first_dots {
        () => {
            dots!(
                "0",
                "v8",
                "v9",
                "ins v6.d[1], {t6}",
                "ins v7.d[1], {t7}",
                "ldr d14, [{input}, #96]",
                "ldr {s}, [{input}, #104]",
                "ldr d15, [{input}, #112]",
                "ldr {t}, [{input}, #120]",
                "ins v14.d[1], {s}",
                "ins v15.d[1], {t}",
                "add {input}, {input}, #128",
                "prfm pldl1keep, [{w0}, {ahead}]",
                "prfm pldl1keep, [{w1}, {ahead}]",
                "prfm pldl1keep, [{w2}, {ahead}]",
                "prfm pldl1keep, [{w3}, {ahead}]",
                "prfm pldl1keep, [{w4}, {ahead}]",
                "prfm pldl1keep, [{w5}, {ahead}]",
                "prfm pldl1keep, [{w6}, {ahead}]"
            )
        };
    }

    /// Sums by row and column. `packed` holds 8 interleaved rows and `columns`
    /// 8 consecutive columns.
    #[target_feature(enable = "neon,dotprod")]
    fn group_dots(packed: &[i8], columns: &[i8], width: usize) -> [[i32; GROUP]; GROUP] {
        assert!(width >= DEPTH && width.is_multiple_of(DEPTH));
        assert!(packed.len() == GROUP * width && columns.len() == GROUP * width);
        let column = |c: usize| columns[c * width..].as_ptr();
        let mut sums = [vdupq_n_s32(0); 2 * GROUP];
        let [
            s0,
            s1,
            s2,
            s3,
            s4,
            s5,
            s6,
            s7,
            s8,
            s9,
            s10,
            s11,
            s12,
            s13,
            s14,
            s15,
        ] = &mut sums;
        unsafe {
            asm!(
                "ldr q0, [{w0}], #16",
                "ldr q1, [{w1}], #16",
                "ldr q2, [{w2}], #16",
                "ldr q3, [{w3}], #16",
                "ldr q4, [{w4}], #16",
                "ldr q5, [{w5}], #16",
                "ldr q6, [{w6}], #16",
                "ldr q7, [{w7}], #16",
                "ldp q8, q9, [{input}]",
                "ldp q10, q11, [{input}, #32]",
                "ldp q12, q13, [{input}, #64]",
                "mov {t6}, v6.d[1]",
                "mov {t7}, v7.d[1]",
                "cbz {steps}, 3f",
                ".p2align 4",
                "2:",
                first_dots!(),
                dots!(
                    "1", "v10", "v11",
                    "",
                    "ldr d8, [{input}]", "ldr {s}, [{input}, #8]",
                    "ldr d9, [{input}, #16]", "ldr {t}, [{input}, #24]",
                    "ins v8.d[1], {s}", "ins v9.d[1], {t}",
                    "ldr {t0}, [{w0}, #8]", "ldr {t1}, [{w1}, #8]",
                    "ldr {t2}, [{w2}, #8]", "ldr {t3}, [{w3}, #8]",
                    "prfm pldl1keep, [{w7}, {ahead}]", "", "", "", ""
                ),
                dots!(
                    "2", "v12", "v13",
                    "",
                    "ldr d10, [{input}, #32]", "ldr {s}, [{input}, #40]",
                    "ldr d11, [{input}, #48]", "ldr {t}, [{input}, #56]",
                    "ins v10.d[1], {s}", "ins v11.d[1], {t}",
                    "ldr {t4}, [{w4}, #8]", "ldr {t5}, [{w5}, #8]",
                    "ldr {t6}, [{w6}, #8]", "ldr {t7}, [{w7}, #8]",
                    "", "", "", "", ""
                ),
                dots!(
                    "3", "v14", "v15",
                    "", "ldr d0, [{w0}], #16",
                    "", "ldr d1, [{w1}], #16",
                    "ins v0.d[1], {t0}", "ldr d2, [{w2}], #16",
                    "ins v1.d[1], {t1}", "ldr d3, [{w3}], #16",
                    "ins v2.d[1], {t2}", "ldr d4, [{w4}], #16",
                    "ins v3.d[1], {t3}", "ldr d5, [{w5}], #16",
                    "ins v4.d[1], {t4}", "ldr d6, [{w6}], #16",
                    "ins v5.d[1], {t5}", "ldr d7, [{w7}], #16"
                ),
                "ldr d12, [{input}, #64]",
                "ldr {s}, [{input}, #72]",
                "ldr d13, [{input}, #80]",
                "ldr {t}, [{input}, #88]",
                "ins v12.d[1], {s}",
                "ins v13.d[1], {t}",
                "subs {steps}, {steps}, #1",
                "b.ne 2b",
                "3:",
                first_dots!(),
                dots!("1", "v10", "v11"),
                dots!("2", "v12", "v13"),
                dots!("3", "v14", "v15"),
                input = inout(reg) packed.as_ptr() => _,
                steps = inout(reg) width / DEPTH - 1 => _,
                w0 = inout(reg) column(0) => _,
                w1 = inout(reg) column(1) => _,
                w2 = inout(reg) column(2) => _,
                w3 = inout(reg) column(3) => _,
                w4 = inout(reg) column(4) => _,
                w5 = inout(reg) column(5) => _,
                w6 = inout(reg) column(6) => _,
                w7 = inout(reg) column(7) => _,
                ahead = in(reg) PREFETCH,
                s = out(reg) _,
                t = out(reg) _,
                t0 = out(reg) _,
                t1 = out(reg) _,
                t2 = out(reg) _,
                t3 = out(reg) _,
                t4 = out(reg) _,
                t5 = out(reg) _,
                t6 = out(reg) _,
                t7 = out(reg) _,
                out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                out("v8") _, out("v9") _, out("v10") _, out("v11") _,
                out("v12") _, out("v13") _, out("v14") _, out("v15") _,
                inout("v16") *s0, inout("v17") *s1, inout("v18") *s2, inout("v19") *s3,
                inout("v20") *s4, inout("v21") *s5, inout("v22") *s6, inout("v23") *s7,
                inout("v24") *s8, inout("v25") *s9, inout("v26") *s10, inout("v27") *s11,
                inout("v28") *s12, inout("v29") *s13, inout("v30") *s14, inout("v31") *s15,
                options(readonly, nostack),
            );
        }
        // Each register holds one column's sums for 4 rows.
        let mut out = [[0; GROUP]; GROUP];
        for (half, first_col) in [(0, 0), (0, 4), (1, 0), (1, 4)] {
            let rows = transpose(from_fn(|c| sums[(first_col + c) * 2 + half]));
            for (r, row) in rows.into_iter().enumerate() {
                let out = &mut out[half * 4 + r][first_col..][..4];
                unsafe { vst1q_s32(out.as_mut_ptr(), row) };
            }
        }
        out
    }

    /// # Safety
    /// None: every 64-bit ARM CPU has NEON.
    pub unsafe fn multiply_neon(input: &[i8], columns: &[i8], width: usize, out: &mut [i32]) {
        unsafe { multiply::<Neon>(input, columns, width, out) }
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
        fn prefetch(address: *const i8) {
            unsafe { _mm_prefetch::<_MM_HINT_T0>(address) }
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

    /// # Safety
    /// The CPU must support AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn multiply_avx2(input: &[i8], columns: &[i8], width: usize, out: &mut [i32]) {
        unsafe { super::multiply::<Avx2>(input, columns, width, out) }
    }
}

#[cfg(all(
    any(target_arch = "arm", target_arch = "aarch64"),
    any(target_os = "android", target_os = "linux")
))]
fn hardware_capabilities() -> std::ffi::c_ulong {
    use std::ffi::c_ulong;
    const AT_HWCAP: c_ulong = 16;
    unsafe extern "C" {
        safe fn getauxval(kind: c_ulong) -> c_ulong;
    }
    getauxval(AT_HWCAP)
}

// Written as a whole function because Rust has no stable NEON for 32-bit ARM:
// neither the intrinsics nor the register class for inline assembly.
#[cfg(all(target_arch = "arm", any(target_os = "android", target_os = "linux")))]
mod arm {
    use std::arch::global_asm;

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
    }

    pub fn has_neon() -> bool {
        const HWCAP_NEON: std::ffi::c_ulong = 1 << 12;
        super::hardware_capabilities() & HWCAP_NEON != 0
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

/// Takes rows of the input, columns of the weights, and the length of both.
/// Unsafe to call unless the CPU supports the kernel it is made of.
type Multiply = unsafe fn(&[i8], &[i8], usize, &mut [i32]);

/// The int8 matrix multiplication for the instruction set of this machine.
#[derive(Clone, Copy)]
pub struct Gemm {
    multiply: Multiply,
}

/// All that this CPU supports, best first.
fn supported() -> Vec<Multiply> {
    let mut supported: Vec<Multiply> = Vec::new();
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            supported.push(aarch64::multiply_dotprod);
            supported.push(aarch64::multiply_out_of_order);
            supported.push(aarch64::multiply_in_order);
        }
        supported.push(aarch64::multiply_neon);
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        supported.push(x86_64::multiply_avx2);
    }
    #[cfg(all(target_arch = "arm", any(target_os = "android", target_os = "linux")))]
    if arm::has_neon() {
        supported.push(multiply::<arm::Neon>);
    }
    supported.push(multiply::<Portable>);
    supported
}

impl Gemm {
    pub fn detect() -> Self {
        Self {
            multiply: supported()[0],
        }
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
        // SAFETY: `supported` only offers what the CPU has.
        unsafe { (self.multiply)(input, weights.as_slice(), width, out) }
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
        for (n, multiply) in supported().into_iter().enumerate() {
            let gemm = Gemm { multiply };
            for width in [1, 16, 24, 32, 256, 1536] {
                for (rows, cols) in [
                    (1, 8),
                    (2, 5),
                    (3, 7),
                    (4, 4),
                    (5, 1),
                    (6, 8),
                    (16, 19),
                    (67, 24),
                ] {
                    let input = random(rows * width, -127);
                    let weights = Weights::owned(random(width * cols, -128), width);
                    let mut out = vec![-1; rows * cols];
                    gemm.multiply(&input, &weights, &mut out);
                    let expected = exact(&input, &weights);
                    assert_eq!(out, expected, "{n}: {rows}x{width}x{cols}");
                }
            }
        }
    }

    #[test]
    fn extreme_values_do_not_overflow() {
        let width = 1536;
        for (n, multiply) in supported().into_iter().enumerate() {
            let gemm = Gemm { multiply };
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
                assert_eq!(out, exact(&input, &weights), "{n}: {a}*{b}");
            }
        }
    }
}
