//! Element-wise kernels, written as plain loops that the compiler vectorizes
//! once per instruction set.
//!
//! Every instruction set must produce the same bits, or a model translates
//! differently from one device to the next. Hence reductions always use
//! `LANES` accumulators whatever the register width, nothing is fused into a
//! multiply-add, and the exponential does not come from libm.

use fearless_simd::{Level, dispatch};

const LANES: usize = 8;
const INT8_MAX: f32 = 127.0;
const LAYER_NORM_EPSILON: f32 = 1e-6;
// Adding this to a small float leaves its nearest integer, ties to even, in
// the low mantissa bits.
const ROUNDING: f32 = 12_582_912.0;
const ROUNDING_BITS: i32 = ROUNDING.to_bits().cast_signed();

#[inline(always)]
fn at_most(x: f32, limit: f32) -> f32 {
    if x < limit { x } else { limit }
}

#[inline(always)]
fn at_least(x: f32, limit: f32) -> f32 {
    if x > limit { x } else { limit }
}

#[inline(always)]
fn exp(x: f32) -> f32 {
    const LIMIT: f32 = 88.376_26;
    const LN_2_HIGH: f32 = 0.693_359_4;
    const LN_2_LOW: f32 = -2.121_944_4e-4;
    let x = at_least(at_most(x, LIMIT), -LIMIT);
    let rounded = x * std::f32::consts::LOG2_E + ROUNDING;
    let n = rounded - ROUNDING;
    let r = x - n * LN_2_HIGH - n * LN_2_LOW;
    let p = 1.987_569_1e-4;
    let p = p * r + 1.398_199_9e-3;
    let p = p * r + 8.333_452e-3;
    let p = p * r + 4.166_579_6e-2;
    let p = p * r + 1.666_666_5e-1;
    let p = p * r + 0.5;
    let fraction = p * (r * r) + r + 1.0;
    let power = f32::from_bits(rounded.to_bits().wrapping_add(127) << 23);
    fraction * power
}

#[inline(always)]
fn sum_of(x: &[f32], f: impl Fn(f32) -> f32) -> f32 {
    let (chunks, tail) = x.as_chunks::<LANES>();
    let mut lanes = [0.0; LANES];
    for chunk in chunks {
        for (lane, &x) in lanes.iter_mut().zip(chunk) {
            *lane += f(x);
        }
    }
    for (lane, &x) in lanes.iter_mut().zip(tail) {
        *lane += f(x);
    }
    lanes.iter().sum()
}

#[inline(always)]
fn max_of(x: &[f32]) -> f32 {
    let (chunks, tail) = x.as_chunks::<LANES>();
    let mut lanes = [f32::MIN; LANES];
    for chunk in chunks {
        for (lane, &x) in lanes.iter_mut().zip(chunk) {
            *lane = at_least(x, *lane);
        }
    }
    lanes
        .iter()
        .chain(tail)
        .fold(f32::MIN, |max, &x| at_least(x, max))
}

#[inline(always)]
fn quantize(x: &[f32], scale: f32, out: &mut [i8]) {
    for (out, &x) in out.iter_mut().zip(x) {
        let value = at_least(at_most(scale * x, INT8_MAX), -INT8_MAX);
        let bits = (value + ROUNDING).to_bits().cast_signed();
        *out = bits.wrapping_sub(ROUNDING_BITS) as i8;
    }
}

#[inline(always)]
fn dequantize(sums: &[i32], multiplier: f32, bias: &[f32], out: &mut [f32]) {
    for ((out, &sum), &bias) in out.iter_mut().zip(sums).zip(bias) {
        *out = sum as f32 * multiplier + bias;
    }
}

#[inline(always)]
fn requantize_relu(sums: &[i32], multiplier: f32, bias: &[f32], scale: f32, out: &mut [i8]) {
    // Largest value that, added to a float, never rounds it up to a tie.
    const HALF: f32 = 0.5f32.next_down();
    for ((out, &sum), &bias) in out.iter_mut().zip(sums).zip(bias) {
        let value = at_least(sum as f32 * multiplier + bias, 0.0);
        let value = at_most(value * scale, INT8_MAX) + HALF;
        // SAFETY: clamped to [0, 128) above, NaN included.
        let value: i32 = unsafe { value.to_int_unchecked() };
        *out = value as i8;
    }
}

#[inline(always)]
fn scale(x: &mut [f32], factor: f32) {
    for x in x {
        *x *= factor;
    }
}

#[inline(always)]
fn embed(token: &[i8], step: f32, factor: f32, position: &[f32], out: &mut [f32]) {
    for ((out, &q), &position) in out.iter_mut().zip(token).zip(position) {
        *out = f32::from(q) * step * factor + position;
    }
}

#[inline(always)]
fn softmax(x: &mut [f32]) {
    let max = max_of(x);
    for x in x.iter_mut() {
        *x = exp(*x - max);
    }
    let sum = sum_of(x, |x| x);
    for x in x {
        *x /= sum;
    }
}

#[inline(always)]
fn layer_norm_sum(a: &[f32], b: &[f32], scale: &[f32], bias: &[f32], out: &mut [f32]) {
    let n = out.len() as f32;
    for ((out, &a), &b) in out.iter_mut().zip(a).zip(b) {
        *out = a + b;
    }
    let mean = sum_of(out, |x| x) / n;
    let squares = sum_of(out, |x| (x - mean) * (x - mean));
    let sigma = (squares / n + LAYER_NORM_EPSILON).sqrt();
    for ((x, &scale), &bias) in out.iter_mut().zip(scale).zip(bias) {
        *x = scale * ((*x - mean) / sigma) + bias;
    }
}

#[inline(always)]
fn highway(state: &mut [f32], input: &[f32], gate: &[f32]) {
    for ((state, &input), &gate) in state.iter_mut().zip(input).zip(gate) {
        let gate = 1.0 / (1.0 + exp(-gate));
        *state = gate * *state + (1.0 - gate) * input;
    }
}

#[inline(always)]
fn relu(x: &[f32], out: &mut [f32]) {
    for (out, &x) in out.iter_mut().zip(x) {
        *out = at_least(x, 0.0);
    }
}

#[inline(always)]
fn argmax(x: &[f32]) -> usize {
    let max = max_of(x);
    x.iter()
        .position(|&x| x == max)
        .expect("logits are finite and not empty")
}

#[inline(always)]
fn exp_sum(x: &[f32], max: f32) -> f32 {
    sum_of(x, |x| exp(x - max))
}

#[inline(always)]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let (a_chunks, a_tail) = a.as_chunks::<LANES>();
    let (b_chunks, b_tail) = b.as_chunks::<LANES>();
    let mut lanes = [0.0; LANES];
    for (a, b) in a_chunks.iter().zip(b_chunks) {
        for ((lane, &a), &b) in lanes.iter_mut().zip(a).zip(b) {
            *lane += a * b;
        }
    }
    for ((lane, &a), &b) in lanes.iter_mut().zip(a_tail).zip(b_tail) {
        *lane += a * b;
    }
    lanes.iter().sum()
}

#[inline(always)]
fn dot_rows(x: &[f32], rows: &[f32], out: &mut [f32]) {
    for (out, row) in out.iter_mut().zip(rows.chunks_exact(x.len())) {
        *out = dot(x, row);
    }
}

#[inline(always)]
fn weighted_sum(weights: &[f32], rows: &[f32], out: &mut [f32]) {
    out.fill(0.0);
    for (&weight, row) in weights.iter().zip(rows.chunks_exact(out.len())) {
        for (out, &x) in out.iter_mut().zip(row) {
            *out += weight * x;
        }
    }
}

/// The kernels compiled for the instruction set of this machine.
#[derive(Clone, Copy)]
pub struct Ops {
    level: Level,
}

impl Ops {
    pub fn detect() -> Self {
        Self {
            level: Level::new(),
        }
    }

    pub fn quantize(self, x: &[f32], scale: f32, out: &mut [i8]) {
        dispatch!(self.level, _simd => quantize(x, scale, out));
    }

    pub fn dequantize(self, sums: &[i32], multiplier: f32, bias: &[f32], out: &mut [f32]) {
        dispatch!(self.level, _simd => dequantize(sums, multiplier, bias, out));
    }

    /// Dequantize, apply the bias and a relu, and quantize with `scale`.
    pub fn requantize_relu(
        self,
        sums: &[i32],
        multiplier: f32,
        bias: &[f32],
        scale: f32,
        out: &mut [i8],
    ) {
        dispatch!(self.level, _simd => requantize_relu(sums, multiplier, bias, scale, out));
    }

    pub fn scale(self, x: &mut [f32], factor: f32) {
        dispatch!(self.level, _simd => scale(x, factor));
    }

    pub fn embed(self, token: &[i8], step: f32, factor: f32, position: &[f32], out: &mut [f32]) {
        dispatch!(self.level, _simd => embed(token, step, factor, position, out));
    }

    pub fn softmax(self, x: &mut [f32]) {
        dispatch!(self.level, _simd => softmax(x));
    }

    /// `scale * normalize(a + b) + bias`
    pub fn layer_norm_sum(
        self,
        a: &[f32],
        b: &[f32],
        scale: &[f32],
        bias: &[f32],
        out: &mut [f32],
    ) {
        dispatch!(self.level, _simd => layer_norm_sum(a, b, scale, bias, out));
    }

    /// `state = sigmoid(gate) * state + (1 - sigmoid(gate)) * input`
    pub fn highway(self, state: &mut [f32], input: &[f32], gate: &[f32]) {
        dispatch!(self.level, _simd => highway(state, input, gate));
    }

    pub fn relu(self, x: &[f32], out: &mut [f32]) {
        dispatch!(self.level, _simd => relu(x, out));
    }

    /// The dot product of `x` with each row of `rows`.
    pub fn dot_rows(self, x: &[f32], rows: &[f32], out: &mut [f32]) {
        dispatch!(self.level, _simd => dot_rows(x, rows, out));
    }

    /// The sum of the rows of `rows`, each scaled by its weight.
    pub fn weighted_sum(self, weights: &[f32], rows: &[f32], out: &mut [f32]) {
        dispatch!(self.level, _simd => weighted_sum(weights, rows, out));
    }

    /// The first index holding the largest value.
    pub fn argmax(self, x: &[f32]) -> usize {
        dispatch!(self.level, _simd => argmax(x))
    }

    /// `sum(exp(x - max))`
    pub fn exp_sum(self, x: &[f32], max: f32) -> f32 {
        dispatch!(self.level, _simd => exp_sum(x, max))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn samples(n: usize, range: f32) -> Vec<f32> {
        let mut state = 7u32;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((state >> 8) as f32 / (1 << 23) as f32 - 1.0) * range
            })
            .collect()
    }

    fn bits(x: &[f32]) -> Vec<u32> {
        x.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn exp_is_within_a_few_ulps() {
        for x in samples(100_000, 87.0) {
            let (got, want) = (exp(x), f64::from(x).exp() as f32);
            assert!(
                (got - want).abs() <= want * 3e-7,
                "exp({x}) = {got}, not {want}"
            );
        }
        assert_eq!(exp(0.0), 1.0);
    }

    #[test]
    fn quantize_rounds_ties_to_even_and_clamps() {
        let x = [
            0.5, 1.5, 2.5, -0.5, -1.5, 126.5, 127.5, 1e9, -1e9, 0.49, -2.51,
        ];
        let mut out = [0; 11];
        Ops::detect().quantize(&x, 1.0, &mut out);
        assert_eq!(out, [0, 2, 2, 0, -2, 126, 127, 127, -127, 0, -3]);
    }

    #[test]
    fn requantize_rounds_ties_up_and_clamps() {
        let sums = [-5, 0, 1, 2, 3, 5, 253, 254, 1_000_000];
        let mut out = [0; 9];
        Ops::detect().requantize_relu(&sums, 0.5, &[0.0; 9], 1.0, &mut out);
        assert_eq!(out, [0, 0, 1, 1, 2, 3, 127, 127, 127]);
    }

    #[test]
    fn argmax_returns_the_first_of_equals() {
        let mut x = vec![0.0; 21];
        x[13] = 2.0;
        x[17] = 2.0;
        assert_eq!(Ops::detect().argmax(&x), 13);
        x[20] = 3.0;
        assert_eq!(Ops::detect().argmax(&x), 20);
    }

    #[test]
    fn vectorized_kernels_match_the_scalar_bits() {
        let ops = Ops::detect();
        for n in [1, 7, 8, 9, 31, 48, 384, 1001] {
            let (a, b) = (samples(n, 9.0), samples(2 * n, 5.0).split_off(n));
            let (c, d) = (
                samples(3 * n, 2.0).split_off(2 * n),
                samples(4 * n, 1.0).split_off(3 * n),
            );

            let (mut want, mut got) = (a.clone(), a.clone());
            softmax(&mut want);
            ops.softmax(&mut got);
            assert_eq!(bits(&want), bits(&got), "softmax {n}");

            let (mut want, mut got) = (vec![0.0; n], vec![0.0; n]);
            layer_norm_sum(&a, &b, &c, &d, &mut want);
            ops.layer_norm_sum(&a, &b, &c, &d, &mut got);
            assert_eq!(bits(&want), bits(&got), "layer norm {n}");

            let (mut want, mut got) = (a.clone(), a.clone());
            highway(&mut want, &b, &c);
            ops.highway(&mut got, &b, &c);
            assert_eq!(bits(&want), bits(&got), "highway {n}");

            let (mut want, mut got) = (vec![0; n], vec![0; n]);
            quantize(&a, 20.0, &mut want);
            ops.quantize(&a, 20.0, &mut got);
            assert_eq!(want, got, "quantize {n}");

            let rows = samples(5 * n, 3.0);
            let (mut want, mut got) = ([0.0; 5], [0.0; 5]);
            dot_rows(&a, &rows, &mut want);
            ops.dot_rows(&a, &rows, &mut got);
            assert_eq!(bits(&want), bits(&got), "dot rows {n}");

            let (mut want, mut got) = (vec![0.0; n], vec![0.0; n]);
            weighted_sum(&a[..n.min(5)], &rows, &mut want);
            ops.weighted_sum(&a[..n.min(5)], &rows, &mut got);
            assert_eq!(bits(&want), bits(&got), "weighted sum {n}");

            assert_eq!(
                exp_sum(&a, 9.0).to_bits(),
                ops.exp_sum(&a, 9.0).to_bits(),
                "exp sum {n}"
            );
        }
    }
}
