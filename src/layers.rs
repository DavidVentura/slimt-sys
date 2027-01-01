use crate::gemm::{Gemm, Order, Weights};
use crate::model_file::{ModelError, ModelFile};
use crate::ops::Ops;
use crate::spm::TokenId;

/// Buffers a worker reuses across calls. Every user overwrites what it reads,
/// so their previous contents never matter.
pub struct Scratch {
    pub ops: Ops,
    gemm: Gemm,
    input: Vec<i8>,
    sums: Vec<i32>,
    queries: Vec<f32>,
    keys: Vec<f32>,
    values: Vec<f32>,
    scores: Vec<f32>,
    heads: Vec<f32>,
    attended: Vec<f32>,
    projected: Vec<f32>,
    inner: Vec<f32>,
}

impl Scratch {
    pub fn new() -> Self {
        Self {
            ops: Ops::detect(),
            gemm: Gemm::new(),
            input: Vec::new(),
            sums: Vec::new(),
            queries: Vec::new(),
            keys: Vec::new(),
            values: Vec::new(),
            scores: Vec::new(),
            heads: Vec::new(),
            attended: Vec::new(),
            projected: Vec::new(),
            inner: Vec::new(),
        }
    }
}

pub fn sized<T: Copy + Default>(buffer: &mut Vec<T>, len: usize) -> &mut [T] {
    buffer.resize(len, T::default());
    buffer
}

struct Segment {
    cols: usize,
    weight_scale: f32,
}

/// One or more int8 affine maps over the same input, stored side by side so
/// that a single multiply serves all of them.
pub struct Projection {
    weights: Weights,
    bias: Vec<f32>,
    input_scale: f32,
    segments: Vec<Segment>,
}

enum Bias {
    Named(String),
    Zero,
}

impl Projection {
    fn load(
        file: &ModelFile,
        weights: &str,
        bias: Bias,
        width: usize,
        cols: usize,
    ) -> Result<Self, ModelError> {
        let matrix = file.projection(weights, width)?;
        if matrix.weights.cols() != cols {
            return Err(ModelError::WrongShape(weights.to_string()));
        }
        Ok(Self {
            bias: match bias {
                Bias::Named(name) => file.floats(&name, cols)?,
                Bias::Zero => vec![0.0; cols],
            },
            weights: matrix.weights,
            input_scale: file.multiplier(&format!("{weights}_QuantMultA"))?,
            segments: vec![Segment {
                cols,
                weight_scale: matrix.scale,
            }],
        })
    }

    /// Merge neighbours that quantize their shared input identically.
    fn fuse(projections: Vec<Self>) -> Vec<Self> {
        let mut fused: Vec<Self> = Vec::new();
        for next in projections {
            match fused.pop() {
                Some(last) if last.input_scale == next.input_scale => fused.push(Self {
                    weights: Weights::owned(
                        [last.weights.as_slice(), next.weights.as_slice()].concat(),
                        last.weights.width(),
                    ),
                    bias: [last.bias, next.bias].concat(),
                    input_scale: last.input_scale,
                    segments: last.segments.into_iter().chain(next.segments).collect(),
                }),
                last => fused.extend(last.into_iter().chain([next])),
            }
        }
        fused
    }

    pub fn output_layer(
        file: &ModelFile,
        embedding: &str,
        input_scale: f32,
    ) -> Result<Self, ModelError> {
        let matrix = file.embedding(embedding)?;
        let cols = matrix.weights.cols();
        Ok(Self {
            bias: file.floats("decoder_ff_logit_out_b", cols)?,
            weights: matrix.weights,
            input_scale,
            segments: vec![Segment {
                cols,
                weight_scale: matrix.scale,
            }],
        })
    }

    pub fn cols(&self) -> usize {
        self.weights.cols()
    }

    /// The single-segment projection restricted to the given output columns.
    pub fn select(&self, columns: &[TokenId]) -> Self {
        let [segment] = &self.segments[..] else {
            panic!("only a single projection can be restricted");
        };
        Self {
            weights: self
                .weights
                .select_columns(columns.iter().map(|c| c.index())),
            bias: columns.iter().map(|c| self.bias[c.index()]).collect(),
            input_scale: self.input_scale,
            segments: vec![Segment {
                cols: columns.len(),
                weight_scale: segment.weight_scale,
            }],
        }
    }

    fn multiplier(&self, segment: &Segment) -> f32 {
        1.0 / (self.input_scale * segment.weight_scale)
    }

    pub fn forward(&self, x: &[f32], scratch: &mut Scratch, out: &mut Vec<f32>) {
        let rows = x.len() / self.weights.width();
        project(
            std::slice::from_ref(self),
            x,
            Layout {
                lengths: std::iter::once(rows),
                heads: 1,
            },
            scratch.ops,
            &mut scratch.gemm,
            &mut scratch.input,
            &mut scratch.sums,
            [out],
        );
    }
}

/// How projected rows are arranged: consecutive runs of `lengths` rows, each
/// run stored as `heads` contiguous `[length, cols / heads]` matrices.
struct Layout<L> {
    lengths: L,
    heads: usize,
}

#[allow(clippy::too_many_arguments)]
fn project<const N: usize, L: Iterator<Item = usize> + Clone>(
    projections: &[Projection],
    x: &[f32],
    layout: Layout<L>,
    ops: Ops,
    gemm: &mut Gemm,
    input: &mut Vec<i8>,
    sums: &mut Vec<i32>,
    outputs: [&mut Vec<f32>; N],
) {
    let heads = layout.heads;
    let mut outputs = outputs.into_iter();
    for projection in projections {
        let rows = x.len() / projection.weights.width();
        let total_cols = projection.cols();
        ops.quantize(x, projection.input_scale, sized(input, x.len()));
        let sums = sized(sums, rows * total_cols);
        gemm.multiply_i8(input, &projection.weights, sums);

        let mut offset = 0;
        for segment in &projection.segments {
            let out = outputs.next().expect("one output per segment");
            let out = sized(out, rows * segment.cols);
            let multiplier = projection.multiplier(segment);
            let head_cols = segment.cols / heads;
            let bias = &projection.bias[offset..offset + segment.cols];
            let mut first_row = 0;
            for length in layout.lengths.clone() {
                let run = &mut out[first_row * segment.cols..][..length * segment.cols];
                for t in 0..length {
                    let row = &sums[(first_row + t) * total_cols + offset..][..segment.cols];
                    for head in 0..heads {
                        let cols = head * head_cols..(head + 1) * head_cols;
                        ops.dequantize(
                            &row[cols.clone()],
                            multiplier,
                            &bias[cols],
                            &mut run[(head * length + t) * head_cols..][..head_cols],
                        );
                    }
                }
                first_row += length;
            }
            offset += segment.cols;
        }
    }
    assert!(outputs.next().is_none(), "one segment per output");
}

struct LayerNorm {
    scale: Vec<f32>,
    bias: Vec<f32>,
}

impl LayerNorm {
    fn load(file: &ModelFile, prefix: &str, dim: usize) -> Result<Self, ModelError> {
        Ok(Self {
            scale: file.floats(&format!("{prefix}_ln_scale"), dim)?,
            bias: file.floats(&format!("{prefix}_ln_bias"), dim)?,
        })
    }

    fn forward_sum(&self, a: &[f32], b: &[f32], ops: Ops, out: &mut Vec<f32>) {
        let dim = self.scale.len();
        let rows = a.chunks_exact(dim).zip(b.chunks_exact(dim));
        for ((a, b), out) in rows.zip(sized(out, a.len()).chunks_exact_mut(dim)) {
            ops.layer_norm_sum(a, b, &self.scale, &self.bias, out);
        }
    }
}

struct FeedForward {
    expand: Projection,
    contract: Projection,
    norm: LayerNorm,
}

impl FeedForward {
    fn load(file: &ModelFile, prefix: &str, dim: usize) -> Result<Self, ModelError> {
        let expand = format!("{prefix}_ffn_W1");
        let inner = file.projection(&expand, dim)?.weights.cols();
        let bias = |n: usize| Bias::Named(format!("{prefix}_ffn_b{n}"));
        Ok(Self {
            expand: Projection::load(file, &expand, bias(1), dim, inner)?,
            contract: Projection::load(file, &format!("{prefix}_ffn_W2"), bias(2), inner, dim)?,
            norm: LayerNorm::load(file, &format!("{prefix}_ffn_ffn"), dim)?,
        })
    }

    fn forward(&self, x: &[f32], scratch: &mut Scratch, out: &mut Vec<f32>) {
        let Scratch {
            ops,
            gemm,
            input,
            sums,
            projected,
            ..
        } = scratch;
        let rows = x.len() / self.expand.weights.width();
        let (inner, dim) = (self.expand.cols(), self.contract.cols());
        ops.quantize(x, self.expand.input_scale, sized(input, x.len()));
        gemm.multiply_i8(input, &self.expand.weights, sized(sums, rows * inner));
        let hidden = sized(input, rows * inner);
        for (sums, hidden) in sums.chunks_exact(inner).zip(hidden.chunks_exact_mut(inner)) {
            ops.requantize_relu(
                sums,
                self.expand.multiplier(&self.expand.segments[0]),
                &self.expand.bias,
                self.contract.input_scale,
                hidden,
            );
        }
        gemm.multiply_i8(input, &self.contract.weights, sized(sums, rows * dim));
        let rows = sized(projected, rows * dim).chunks_exact_mut(dim);
        for (sums, out) in sums.chunks_exact(dim).zip(rows) {
            ops.dequantize(
                sums,
                self.contract.multiplier(&self.contract.segments[0]),
                &self.contract.bias,
                out,
            );
        }
        self.norm.forward_sum(projected, x, *ops, out);
    }
}

struct AttentionOutput {
    heads: usize,
    projection: Projection,
    norm: LayerNorm,
}

/// One sentence's share of an attention call, already split into heads.
struct HeadInputs<'a> {
    queries: &'a [f32],
    keys: &'a [f32],
    values: &'a [f32],
}

impl AttentionOutput {
    fn load(file: &ModelFile, prefix: &str, dim: usize, heads: usize) -> Result<Self, ModelError> {
        Ok(Self {
            heads,
            projection: Projection::load(
                file,
                &format!("{prefix}_Wo"),
                Bias::Named(format!("{prefix}_bo")),
                dim,
                dim,
            )?,
            norm: LayerNorm::load(file, &format!("{prefix}_Wo"), dim)?,
        })
    }

    /// Writes the attended rows to `out` and leaves the attention weights,
    /// `[heads, queries, keys]`, in `scores`.
    fn attend(
        &self,
        sentence: &HeadInputs<'_>,
        ops: Ops,
        gemm: &mut Gemm,
        scores: &mut Vec<f32>,
        head_out: &mut Vec<f32>,
        out: &mut [f32],
    ) {
        let dim = self.projection.cols();
        let head_dim = dim / self.heads;
        let query_len = sentence.queries.len() / dim;
        let key_len = sentence.keys.len() / dim;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let scores = sized(scores, self.heads * query_len * key_len);
        let head_out = sized(head_out, query_len * head_dim);
        for head in 0..self.heads {
            let of_head = |x: &'_ [f32], len: usize| -> std::ops::Range<usize> {
                debug_assert_eq!(x.len(), len * dim);
                head * len * head_dim..(head + 1) * len * head_dim
            };
            let queries = &sentence.queries[of_head(sentence.queries, query_len)];
            let keys = &sentence.keys[of_head(sentence.keys, key_len)];
            let values = &sentence.values[of_head(sentence.values, key_len)];
            let scores = &mut scores[head * query_len * key_len..][..query_len * key_len];
            // A matrix multiply would spend more on packing its operands than
            // on the single row that decoding asks for.
            if query_len == 1 {
                ops.dot_rows(queries, keys, scores);
            } else {
                gemm.multiply_f32(queries, keys, Order::ColMajor, head_dim, scores);
            }
            ops.scale(scores, scale);
            for row in scores.chunks_exact_mut(key_len) {
                ops.softmax(row);
            }
            if query_len == 1 {
                ops.weighted_sum(scores, values, head_out);
            } else {
                gemm.multiply_f32(scores, values, Order::RowMajor, key_len, head_out);
            }
            for (t, row) in head_out.chunks_exact(head_dim).enumerate() {
                out[t * dim + head * head_dim..][..head_dim].copy_from_slice(row);
            }
        }
    }

    fn finish(
        &self,
        residual: &[f32],
        attended: &[f32],
        scratch: &mut Scratch,
        out: &mut Vec<f32>,
    ) {
        let mut projected = std::mem::take(&mut scratch.projected);
        self.projection.forward(attended, scratch, &mut projected);
        self.norm
            .forward_sum(residual, &projected, scratch.ops, out);
        scratch.projected = projected;
    }
}

fn load_attention_inputs(
    file: &ModelFile,
    prefix: &str,
    dim: usize,
    names: &[char],
) -> Result<Vec<Projection>, ModelError> {
    names
        .iter()
        .map(|name| {
            Projection::load(
                file,
                &format!("{prefix}_W{name}"),
                Bias::Named(format!("{prefix}_b{name}")),
                dim,
                dim,
            )
        })
        .collect::<Result<Vec<_>, _>>()
        .map(Projection::fuse)
}

pub struct EncoderLayer {
    inputs: Vec<Projection>,
    attention: AttentionOutput,
    feed_forward: FeedForward,
}

impl EncoderLayer {
    pub fn load(
        file: &ModelFile,
        index: usize,
        dim: usize,
        heads: usize,
    ) -> Result<Self, ModelError> {
        let layer = format!("encoder_l{index}");
        let attention = format!("{layer}_self");
        Ok(Self {
            inputs: load_attention_inputs(file, &attention, dim, &['q', 'k', 'v'])?,
            attention: AttentionOutput::load(file, &attention, dim, heads)?,
            feed_forward: FeedForward::load(file, &layer, dim)?,
        })
    }

    /// `x` holds the sentences' token rows back to back, `lengths` rows each.
    pub fn forward(&self, x: &mut Vec<f32>, lengths: &[usize], scratch: &mut Scratch) {
        let dim = self.attention.projection.cols();
        project(
            &self.inputs,
            x,
            Layout {
                lengths: lengths.iter().copied(),
                heads: self.attention.heads,
            },
            scratch.ops,
            &mut scratch.gemm,
            &mut scratch.input,
            &mut scratch.sums,
            [&mut scratch.queries, &mut scratch.keys, &mut scratch.values],
        );
        let mut attended = std::mem::take(&mut scratch.attended);
        let mut first = 0;
        for &length in lengths {
            let rows = first * dim..(first + length) * dim;
            self.attention.attend(
                &HeadInputs {
                    queries: &scratch.queries[rows.clone()],
                    keys: &scratch.keys[rows.clone()],
                    values: &scratch.values[rows.clone()],
                },
                scratch.ops,
                &mut scratch.gemm,
                &mut scratch.scores,
                &mut scratch.heads,
                &mut sized(&mut attended, x.len())[rows],
            );
            first += length;
        }
        let mut inner = std::mem::take(&mut scratch.inner);
        self.attention.finish(x, &attended, scratch, &mut inner);
        self.feed_forward.forward(&inner, scratch, x);
        scratch.attended = attended;
        scratch.inner = inner;
    }
}

/// The encoded source sentence as one decoder layer sees it.
pub struct Memory {
    keys: Vec<f32>,
    values: Vec<f32>,
}

pub struct DecoderLayer {
    gate_and_input: Vec<Projection>,
    cell_norm: LayerNorm,
    query: Projection,
    memory: Vec<Projection>,
    attention: AttentionOutput,
    feed_forward: FeedForward,
}

impl DecoderLayer {
    pub fn load(
        file: &ModelFile,
        index: usize,
        dim: usize,
        heads: usize,
    ) -> Result<Self, ModelError> {
        let layer = format!("decoder_l{index}");
        let attention = format!("{layer}_context");
        let gate = Projection::load(
            file,
            &format!("{layer}_rnn_Wf"),
            Bias::Named(format!("{layer}_rnn_bf")),
            dim,
            dim,
        )?;
        let input = Projection::load(file, &format!("{layer}_rnn_W"), Bias::Zero, dim, dim)?;
        Ok(Self {
            gate_and_input: Projection::fuse(vec![gate, input]),
            cell_norm: LayerNorm::load(file, &format!("{layer}_rnn_ffn"), dim)?,
            query: Projection::load(
                file,
                &format!("{attention}_Wq"),
                Bias::Named(format!("{attention}_bq")),
                dim,
                dim,
            )?,
            memory: load_attention_inputs(file, &attention, dim, &['k', 'v'])?,
            attention: AttentionOutput::load(file, &attention, dim, heads)?,
            feed_forward: FeedForward::load(file, &layer, dim)?,
        })
    }

    pub fn memories(
        &self,
        encoded: &[f32],
        lengths: &[usize],
        scratch: &mut Scratch,
    ) -> Vec<Memory> {
        let dim = self.attention.projection.cols();
        project(
            &self.memory,
            encoded,
            Layout {
                lengths: lengths.iter().copied(),
                heads: self.attention.heads,
            },
            scratch.ops,
            &mut scratch.gemm,
            &mut scratch.input,
            &mut scratch.sums,
            [&mut scratch.keys, &mut scratch.values],
        );
        lengths
            .iter()
            .scan(0, |first, &length| {
                let rows = *first * dim..(*first + length) * dim;
                *first += length;
                Some(Memory {
                    keys: scratch.keys[rows.clone()].to_vec(),
                    values: scratch.values[rows].to_vec(),
                })
            })
            .collect()
    }

    /// Advances one target position per row of `x`, in place. Returns each
    /// row's attention over its source tokens, as seen by the first head.
    pub fn forward<'m>(
        &self,
        x: &mut Vec<f32>,
        cells: &mut [f32],
        memories: impl Iterator<Item = &'m Memory>,
        scratch: &mut Scratch,
    ) -> Vec<Vec<f32>> {
        let dim = self.attention.projection.cols();
        let rows = x.len() / dim;
        let ops = scratch.ops;
        project(
            &self.gate_and_input,
            x,
            Layout {
                lengths: std::iter::once(rows),
                heads: 1,
            },
            ops,
            &mut scratch.gemm,
            &mut scratch.input,
            &mut scratch.sums,
            [&mut scratch.keys, &mut scratch.values],
        );
        ops.highway(cells, &scratch.values, &scratch.keys);
        ops.relu(cells, sized(&mut scratch.projected, x.len()));
        let mut inner = std::mem::take(&mut scratch.inner);
        self.cell_norm
            .forward_sum(x, &scratch.projected, ops, &mut inner);

        // With a single query per sentence, splitting into heads leaves the
        // row as it is.
        let mut queries = std::mem::take(&mut scratch.queries);
        self.query.forward(&inner, scratch, &mut queries);
        let mut attended = std::mem::take(&mut scratch.attended);
        let alignments = memories
            .zip(queries.chunks_exact(dim))
            .zip(sized(&mut attended, x.len()).chunks_exact_mut(dim))
            .map(|((memory, queries), out)| {
                self.attention.attend(
                    &HeadInputs {
                        queries,
                        keys: &memory.keys,
                        values: &memory.values,
                    },
                    ops,
                    &mut scratch.gemm,
                    &mut scratch.scores,
                    &mut scratch.heads,
                    out,
                );
                scratch.scores[..memory.keys.len() / dim].to_vec()
            })
            .collect();
        let mut normed = std::mem::take(&mut scratch.values);
        self.attention
            .finish(&inner, &attended, scratch, &mut normed);
        self.feed_forward.forward(&normed, scratch, x);
        scratch.values = normed;
        scratch.queries = queries;
        scratch.attended = attended;
        scratch.inner = inner;
        alignments
    }
}
