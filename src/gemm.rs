use std::ffi::{c_int, c_void};
use std::ptr::NonNull;
use std::sync::{Arc, OnceLock};

use memmap2::Mmap;

unsafe extern "C" {
    fn slimt_ruy_context_new() -> *mut c_void;
    fn slimt_ruy_context_delete(context: *mut c_void);
    fn slimt_ruy_pack_i8(
        context: *mut c_void,
        weights: *const i8,
        width: c_int,
        cols: c_int,
    ) -> *mut c_void;
    fn slimt_ruy_packed_delete(packed: *mut c_void);
    fn slimt_ruy_mul_i8(
        context: *mut c_void,
        input: *const i8,
        weights: *const i8,
        packed: *const c_void,
        rows: c_int,
        width: c_int,
        cols: c_int,
        out: *mut i32,
    );
    fn slimt_ruy_gemv_i8(
        context: *mut c_void,
        input: *const i8,
        weights: *const i8,
        rows: c_int,
        width: c_int,
        cols: c_int,
        out: *mut i32,
    ) -> bool;
    fn slimt_ruy_mul_f32(
        context: *mut c_void,
        lhs: *const f32,
        rhs: *const f32,
        rhs_col_major: bool,
        rows: c_int,
        depth: c_int,
        cols: c_int,
        out: *mut f32,
    );
}

fn dim(value: usize) -> c_int {
    c_int::try_from(value).expect("matrix dimension exceeds i32")
}

pub struct Gemm(NonNull<c_void>);

unsafe impl Send for Gemm {}

impl Drop for Gemm {
    fn drop(&mut self) {
        unsafe { slimt_ruy_context_delete(self.0.as_ptr()) }
    }
}

struct Packed(NonNull<c_void>);

// A pack is written once, before it is published through the OnceLock, and
// only read by the kernels afterwards.
unsafe impl Send for Packed {}
unsafe impl Sync for Packed {}

impl Drop for Packed {
    fn drop(&mut self) {
        unsafe { slimt_ruy_packed_delete(self.0.as_ptr()) }
    }
}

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
    packed: OnceLock<Packed>,
}

impl Weights {
    pub fn mapped(file: Arc<Mmap>, offset: usize, width: usize, cols: usize) -> Self {
        assert!(offset + width * cols <= file.len());
        Self {
            storage: Storage::Mapped { file, offset },
            width,
            cols,
            packed: OnceLock::new(),
        }
    }

    pub fn owned(columns: Vec<i8>, width: usize) -> Self {
        assert_eq!(columns.len() % width, 0);
        Self {
            cols: columns.len() / width,
            storage: Storage::Owned(columns),
            width,
            packed: OnceLock::new(),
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

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Order {
    RowMajor,
    ColMajor,
}

impl Gemm {
    pub fn new() -> Self {
        Self(NonNull::new(unsafe { slimt_ruy_context_new() }).expect("ruy context allocation"))
    }

    pub fn multiply_i8(&mut self, input: &[i8], weights: &Weights, out: &mut [i32]) {
        let (width, cols) = (weights.width, weights.cols);
        let rows = input.len() / width;
        assert_eq!(input.len(), rows * width);
        assert_eq!(out.len(), rows * cols);
        if out.is_empty() {
            return;
        }
        let columns = weights.as_slice();
        let done = unsafe {
            slimt_ruy_gemv_i8(
                self.0.as_ptr(),
                input.as_ptr(),
                columns.as_ptr(),
                dim(rows),
                dim(width),
                dim(cols),
                out.as_mut_ptr(),
            )
        };
        if done {
            return;
        }
        let packed = weights.packed.get_or_init(|| {
            let raw = unsafe {
                slimt_ruy_pack_i8(self.0.as_ptr(), columns.as_ptr(), dim(width), dim(cols))
            };
            Packed(NonNull::new(raw).expect("ruy pack allocation"))
        });
        unsafe {
            slimt_ruy_mul_i8(
                self.0.as_ptr(),
                input.as_ptr(),
                columns.as_ptr(),
                packed.0.as_ptr(),
                dim(rows),
                dim(width),
                dim(cols),
                out.as_mut_ptr(),
            );
        }
    }

    pub fn multiply_f32(
        &mut self,
        lhs: &[f32],
        rhs: &[f32],
        rhs_order: Order,
        depth: usize,
        out: &mut [f32],
    ) {
        let (rows, cols) = (lhs.len() / depth, rhs.len() / depth);
        assert_eq!(lhs.len(), rows * depth);
        assert_eq!(rhs.len(), cols * depth);
        assert_eq!(out.len(), rows * cols);
        if out.is_empty() {
            return;
        }
        unsafe {
            slimt_ruy_mul_f32(
                self.0.as_ptr(),
                lhs.as_ptr(),
                rhs.as_ptr(),
                rhs_order == Order::ColMajor,
                dim(rows),
                dim(depth),
                dim(cols),
                out.as_mut_ptr(),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multiply_i8_matches_exact_sums() {
        let mut state = 1u32;
        let mut random = |n: usize| -> Vec<i8> {
            (0..n)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    ((state >> 16) % 255) as i32 - 127
                })
                .map(|v| v as i8)
                .collect()
        };
        let mut gemm = Gemm::new();
        for (rows, width, cols) in [(1, 256, 1000), (3, 24, 7), (9, 256, 65), (17, 384, 40)] {
            let input = random(rows * width);
            let weights = Weights::owned(random(width * cols), width);
            let expected: Vec<i32> = input
                .chunks_exact(width)
                .flat_map(|row| {
                    (0..cols).map(|c| {
                        row.iter()
                            .zip(weights.column(c))
                            .map(|(&a, &b)| i32::from(a) * i32::from(b))
                            .sum()
                    })
                })
                .collect();
            for _ in 0..2 {
                let mut out = vec![-1; rows * cols];
                gemm.multiply_i8(&input, &weights, &mut out);
                assert_eq!(out, expected, "{rows}x{width}x{cols}");
            }
        }
    }

    #[test]
    fn saturated_inputs_do_not_overflow() {
        let width = 1536;
        let mut gemm = Gemm::new();
        for (a, b) in [(127i8, 127i8), (-127, 127), (-127, -127)] {
            let weights = Weights::owned(vec![b; width * 8], width);
            let mut out = vec![0; 16 * 8];
            gemm.multiply_i8(&vec![a; width * 16], &weights, &mut out);
            assert!(
                out.iter()
                    .all(|&v| v == i32::from(a) * i32::from(b) * width as i32)
            );
        }
    }
}
