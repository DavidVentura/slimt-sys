use std::borrow::Cow;
use std::sync::Arc;

use crate::ModelArch;
use crate::gemm::Weights;
use crate::layers::{DecoderLayer, EncoderLayer, Memory, Projection, Scratch, sized};
use crate::model_file::{ModelError, ModelFile, QuantizedMatrix};
use crate::spm::TokenId;

const DEFAULT_HEADS: usize = 8;
const FEED_FORWARD_DEPTH: usize = 2;
const TABULATED_POSITIONS: usize = 1024;

/// Sinusoidal position signal: sines in the first half, cosines in the second.
struct Positions {
    frequencies: Vec<f32>,
    table: Vec<f32>,
}

impl Positions {
    fn new(dim: usize) -> Self {
        let timescales = dim as f32 / 2.0;
        let increment = 10000f32.ln() / (timescales - 1.0);
        let frequencies: Vec<f32> = (0..dim / 2)
            .map(|i| (i as f32 * -increment).exp())
            .collect();
        let table = (0..TABULATED_POSITIONS)
            .flat_map(|position| Self::compute(&frequencies, position))
            .collect();
        Self { frequencies, table }
    }

    fn compute(frequencies: &[f32], position: usize) -> Vec<f32> {
        let angles = frequencies.iter().map(|f| position as f32 * f);
        angles
            .clone()
            .map(f32::sin)
            .chain(angles.map(f32::cos))
            .collect()
    }

    fn get(&self, position: usize) -> Cow<'_, [f32]> {
        let dim = self.frequencies.len() * 2;
        match self.table.get(position * dim..(position + 1) * dim) {
            Some(row) => Cow::Borrowed(row),
            None => Cow::Owned(Self::compute(&self.frequencies, position)),
        }
    }
}

struct Embedding {
    weights: Weights,
    step: f32,
    factor: f32,
}

impl Embedding {
    fn new(QuantizedMatrix { weights, scale }: QuantizedMatrix) -> Self {
        Self {
            step: 1.0 / scale,
            factor: (weights.width() as f32).sqrt(),
            weights,
        }
    }
}

pub struct Transformer {
    dim: usize,
    positions: Positions,
    source_embedding: Embedding,
    target_embedding: Embedding,
    encoder: Vec<EncoderLayer>,
    decoder: Vec<DecoderLayer>,
    output: Arc<Projection>,
}

/// Encoder output for a batch: the sentences' rows back to back.
pub struct Encoded {
    pub rows: Vec<f32>,
    pub lengths: Vec<usize>,
}

/// Everything the decoder carries between target positions, one row per
/// hypothesis being extended.
pub struct DecoderState {
    dim: usize,
    cells: Vec<Vec<f32>>,
    memories: Vec<Arc<Vec<Memory>>>,
}

impl DecoderState {
    pub fn rows(&self) -> usize {
        self.memories.len()
    }

    pub fn select(&self, rows: &[usize]) -> Self {
        Self {
            dim: self.dim,
            cells: self
                .cells
                .iter()
                .map(|cells| {
                    rows.iter()
                        .flat_map(|&row| &cells[row * self.dim..(row + 1) * self.dim])
                        .copied()
                        .collect()
                })
                .collect(),
            memories: rows.iter().map(|&row| self.memories[row].clone()).collect(),
        }
    }
}

#[derive(Clone, Copy)]
pub enum Previous<'a> {
    SentenceStart,
    Tokens(&'a [TokenId]),
}

impl Transformer {
    pub fn load(file: &ModelFile, arch: ModelArch) -> Result<Self, ModelError> {
        let layers = |requested: usize, prefix: &str| {
            let count = if requested > 0 {
                requested
            } else {
                file.highest_layer(prefix)
            };
            if count == 0 {
                return Err(ModelError::Missing(format!("{prefix}1")));
            }
            Ok(1..=count)
        };
        if ![0, FEED_FORWARD_DEPTH].contains(&arch.feed_forward_depth) {
            return Err(ModelError::Architecture("feed-forward depth other than 2"));
        }
        let heads = if arch.num_heads > 0 {
            arch.num_heads
        } else {
            DEFAULT_HEADS
        };
        let (source, target, output_multiplier) = if file.contains("Wemb") {
            ("Wemb", "Wemb", "none_QuantMultA")
        } else {
            ("encoder_Wemb", "decoder_Wemb", "decoder_Wemb_QuantMultA")
        };
        let source_embedding = Embedding::new(file.embedding(source)?);
        let target_embedding = Embedding::new(file.embedding(target)?);
        let dim = source_embedding.weights.width();
        if target_embedding.weights.width() != dim {
            return Err(ModelError::WrongShape(target.to_string()));
        }
        if dim % heads != 0 || dim % 2 != 0 {
            return Err(ModelError::Architecture(
                "model dimension is not a multiple of the head count",
            ));
        }
        Ok(Self {
            dim,
            positions: Positions::new(dim),
            encoder: layers(arch.encoder_layers, "encoder_l")?
                .map(|i| EncoderLayer::load(file, i, dim, heads))
                .collect::<Result<_, _>>()?,
            decoder: layers(arch.decoder_layers, "decoder_l")?
                .map(|i| DecoderLayer::load(file, i, dim, heads))
                .collect::<Result<_, _>>()?,
            output: Arc::new(Projection::output_layer(
                file,
                target,
                file.multiplier(output_multiplier)?,
            )?),
            source_embedding,
            target_embedding,
        })
    }

    pub fn source_vocabulary_size(&self) -> usize {
        self.source_embedding.weights.cols()
    }

    pub fn target_vocabulary_size(&self) -> usize {
        self.target_embedding.weights.cols()
    }

    pub fn output(&self) -> &Arc<Projection> {
        &self.output
    }

    pub fn encode(&self, sentences: &[&[TokenId]], scratch: &mut Scratch) -> Encoded {
        let lengths: Vec<usize> = sentences.iter().map(|s| s.len()).collect();
        let mut rows = vec![0.0; lengths.iter().sum::<usize>() * self.dim];
        let tokens = sentences.iter().flat_map(|s| s.iter().enumerate());
        for ((position, token), out) in tokens.zip(rows.chunks_exact_mut(self.dim)) {
            scratch.ops.embed(
                self.source_embedding.weights.column(token.index()),
                self.source_embedding.step,
                self.source_embedding.factor,
                &self.positions.get(position),
                out,
            );
        }
        for layer in &self.encoder {
            layer.forward(&mut rows, &lengths, scratch);
        }
        Encoded { rows, lengths }
    }

    pub fn start(&self, encoded: &Encoded, scratch: &mut Scratch) -> DecoderState {
        let sentences = encoded.lengths.len();
        let mut memories: Vec<Vec<Memory>> = (0..sentences).map(|_| Vec::new()).collect();
        for layer in &self.decoder {
            let of_layer = layer.memories(&encoded.rows, &encoded.lengths, scratch);
            for (memories, memory) in memories.iter_mut().zip(of_layer) {
                memories.push(memory);
            }
        }
        DecoderState {
            dim: self.dim,
            cells: vec![vec![0.0; sentences * self.dim]; self.decoder.len()],
            memories: memories.into_iter().map(Arc::new).collect(),
        }
    }

    /// Feeds the previous token of every row and leaves the features that
    /// predict the next one in `hidden`. Returns each row's attention over its
    /// source tokens.
    pub fn step(
        &self,
        state: &mut DecoderState,
        previous: Previous<'_>,
        position: usize,
        scratch: &mut Scratch,
        hidden: &mut Vec<f32>,
    ) -> Vec<Vec<f32>> {
        let signal = self.positions.get(position);
        let rows = sized(hidden, state.rows() * self.dim).chunks_exact_mut(self.dim);
        match previous {
            Previous::SentenceStart => rows.for_each(|row| row.copy_from_slice(&signal)),
            Previous::Tokens(tokens) => {
                assert_eq!(tokens.len(), state.rows());
                for (token, out) in tokens.iter().zip(rows) {
                    scratch.ops.embed(
                        self.target_embedding.weights.column(token.index()),
                        self.target_embedding.step,
                        self.target_embedding.factor,
                        &signal,
                        out,
                    );
                }
            }
        }
        let mut alignments = Vec::new();
        for (i, (layer, cells)) in self.decoder.iter().zip(&mut state.cells).enumerate() {
            let memories = state.memories.iter().map(|layers| &layers[i]);
            alignments = layer.forward(hidden, cells, memories, scratch);
        }
        alignments
    }
}
