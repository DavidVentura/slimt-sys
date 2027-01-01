use std::sync::Arc;

use crate::layers::{Projection, Scratch};
use crate::ops::Ops;
use crate::spm::{TokenId, Vocabulary};
use crate::transformer::{DecoderState, Encoded, Previous, Transformer};

const LENGTH_FACTOR: f32 = 1.5;
// A purely multiplicative cap starves short sources: 16 source subwords can
// need more than 24 target subwords.
const LENGTH_SLACK: usize = 8;
// Tokens below this probability accrue deficit, tokens above it pay it back.
const DEFICIT_BASELINE: f64 = 0.6;
const BEAM_DEFICIT: f64 = 1.0;
const WIDE_BEAM_DEFICIT: f64 = 1.5;
const MAX_WORD_EXTENSION: usize = 8;
const NEVER: f64 = -1e30;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HarvestLimits {
    pub max_alternatives: usize,
    pub min_probability: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Mode {
    /// Greedy, falling back to beam search where the model was unsure.
    Robust,
    /// Greedy after a forced prefix, recording what else the model considered
    /// at the start of every word.
    Harvest {
        limits: HarvestLimits,
        prefix: Vec<TokenId>,
    },
}

pub struct Sentence<'a> {
    pub tokens: &'a [TokenId],
    /// Sorted target tokens to choose from; `None` allows the whole vocabulary.
    pub candidates: Option<Arc<[TokenId]>>,
    pub mode: &'a Mode,
}

#[derive(Debug, Clone, PartialEq)]
pub struct WordCandidate {
    pub tokens: Vec<TokenId>,
    pub probability: f32,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Hypothesis {
    pub tokens: Vec<TokenId>,
    /// For each target token, its attention over the source tokens.
    pub alignment: Vec<Vec<f32>>,
    /// For each target token, the word chosen there followed by the
    /// alternatives in descending probability. Only filled when harvesting.
    pub alternatives: Vec<Vec<WordCandidate>>,
}

fn length_cap(source_length: usize) -> usize {
    (LENGTH_FACTOR * source_length as f32) as usize + LENGTH_SLACK
}

/// The worst contiguous run of log-probability shortfall seen so far.
#[derive(Clone, Copy, Default)]
struct Deficit {
    current: f64,
    worst: f64,
}

impl Deficit {
    fn record(self, probability: f64) -> Self {
        let shortfall = DEFICIT_BASELINE.ln() - probability.ln();
        let current = shortfall.max(self.current + shortfall);
        Self {
            current,
            worst: self.worst.max(current),
        }
    }
}

struct Distribution<'a> {
    logits: &'a [f32],
    best: usize,
    max: f32,
    denominator: f64,
}

impl<'a> Distribution<'a> {
    fn new(logits: &'a [f32], ops: Ops) -> Self {
        let best = ops.argmax(logits);
        let max = logits[best];
        Self {
            logits,
            best,
            max,
            denominator: f64::from(ops.exp_sum(logits, max)),
        }
    }

    fn probability(&self, index: usize) -> f64 {
        f64::from(self.logits[index] - self.max).exp() / self.denominator
    }

    fn log_probability(&self, index: usize) -> f64 {
        f64::from(self.logits[index] - self.max) - self.denominator.ln()
    }

    fn top(&self, count: usize) -> Vec<usize> {
        let count = count.min(self.logits.len());
        let mut top: Vec<usize> = Vec::with_capacity(count + 1);
        for (i, &logit) in self.logits.iter().enumerate() {
            if top.len() == count && top.last().is_none_or(|&last| logit <= self.logits[last]) {
                continue;
            }
            let at = top.partition_point(|&other| self.logits[other] >= logit);
            top.insert(at, i);
            top.truncate(count);
        }
        top
    }
}

/// The output projection restricted to one request's candidates.
struct Scorer {
    projection: Arc<Projection>,
    candidates: Option<Arc<[TokenId]>>,
}

impl Scorer {
    fn token(&self, index: usize) -> TokenId {
        match &self.candidates {
            Some(candidates) => candidates[index],
            None => TokenId(u32::try_from(index).expect("token ids fit in u32")),
        }
    }

    fn index(&self, token: TokenId) -> Option<usize> {
        match &self.candidates {
            Some(candidates) => candidates.binary_search(&token).ok(),
            None => Some(token.index()),
        }
    }
}

struct Scorers {
    scorers: Vec<Scorer>,
    of_sentence: Vec<usize>,
    gathered: Vec<f32>,
    logits: Vec<f32>,
}

impl Scorers {
    fn new<'s, 'a: 's>(
        sentences: impl Iterator<Item = &'s Sentence<'a>>,
        output: &Arc<Projection>,
    ) -> Self {
        let mut scorers: Vec<Scorer> = Vec::new();
        let of_sentence = sentences
            .map(|sentence| {
                let same = |scorer: &Scorer| match (&scorer.candidates, &sentence.candidates) {
                    (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                    (None, None) => true,
                    _ => false,
                };
                scorers.iter().position(same).unwrap_or_else(|| {
                    scorers.push(Scorer {
                        projection: match &sentence.candidates {
                            Some(candidates) => Arc::new(output.select(candidates)),
                            None => output.clone(),
                        },
                        candidates: sentence.candidates.clone(),
                    });
                    scorers.len() - 1
                })
            })
            .collect();
        Self {
            scorers,
            of_sentence,
            gathered: Vec::new(),
            logits: Vec::new(),
        }
    }

    /// Calls `visit(row, scorer, distribution)` for every row of `hidden`,
    /// where `sentence_of(row)` says whose candidates apply.
    fn score(
        &mut self,
        hidden: &[f32],
        rows: usize,
        sentence_of: impl Fn(usize) -> usize,
        scratch: &mut Scratch,
        mut visit: impl FnMut(usize, &Scorer, &Distribution<'_>, &mut Scratch),
    ) {
        let dim = hidden.len() / rows;
        for (s, scorer) in self.scorers.iter().enumerate() {
            let members: Vec<usize> = (0..rows)
                .filter(|&row| self.of_sentence[sentence_of(row)] == s)
                .collect();
            if members.is_empty() {
                continue;
            }
            let input = if members.len() == rows {
                hidden
            } else {
                self.gathered.clear();
                for &row in &members {
                    self.gathered
                        .extend_from_slice(&hidden[row * dim..(row + 1) * dim]);
                }
                &self.gathered
            };
            scorer.projection.forward(input, scratch, &mut self.logits);
            let logits = self.logits.chunks_exact(scorer.projection.cols());
            for (&row, logits) in members.iter().zip(logits) {
                let distribution = Distribution::new(logits, scratch.ops);
                visit(row, scorer, &distribution, scratch);
            }
        }
    }
}

pub fn translate(
    transformer: &Transformer,
    vocabulary: &Vocabulary,
    sentences: &[Sentence<'_>],
    scratch: &mut Scratch,
) -> Vec<Hypothesis> {
    let tokens: Vec<&[TokenId]> = sentences.iter().map(|s| s.tokens).collect();
    let encoded = transformer.encode(&tokens, scratch);
    let start = transformer.start(&encoded, scratch);
    let greedy = decode_greedy(
        transformer,
        vocabulary,
        sentences,
        &encoded,
        &start,
        scratch,
    );

    let unsure: Vec<Beam> = greedy
        .iter()
        .enumerate()
        .filter(|(i, decoded)| {
            decoded.deficit > BEAM_DEFICIT && *sentences[*i].mode == Mode::Robust
        })
        .map(|(sentence, decoded)| Beam {
            sentence,
            width: if decoded.deficit >= WIDE_BEAM_DEFICIT {
                3
            } else {
                2
            },
        })
        .collect();
    let mut hypotheses: Vec<Hypothesis> = greedy.into_iter().map(|d| d.hypothesis).collect();
    if unsure.is_empty() {
        return hypotheses;
    }
    let improved = decode_beam(transformer, vocabulary, sentences, &unsure, &start, scratch);
    for (beam, hypothesis) in unsure.iter().zip(improved) {
        hypotheses[beam.sentence] = hypothesis;
    }
    hypotheses
}

struct Greedy {
    hypothesis: Hypothesis,
    deficit: f64,
}

fn decode_greedy(
    transformer: &Transformer,
    vocabulary: &Vocabulary,
    sentences: &[Sentence<'_>],
    encoded: &Encoded,
    start: &DecoderState,
    scratch: &mut Scratch,
) -> Vec<Greedy> {
    let mut scorers = Scorers::new(sentences.iter(), transformer.output());
    let mut hypotheses = vec![Hypothesis::default(); sentences.len()];
    let mut deficits = vec![Deficit::default(); sentences.len()];
    let mut active: Vec<usize> = (0..sentences.len()).collect();
    let mut state = start.select(&active);
    let mut previous: Vec<TokenId> = Vec::new();
    let mut hidden = Vec::new();

    for position in 0.. {
        let fed = if position == 0 {
            Previous::SentenceStart
        } else {
            Previous::Tokens(&previous)
        };
        let alignments = transformer.step(&mut state, fed, position, scratch, &mut hidden);
        let mut chosen = vec![vocabulary.eos(); active.len()];
        scorers.score(
            &hidden,
            active.len(),
            |row| active[row],
            scratch,
            |row, scorer, distribution, scratch| {
                let sentence = active[row];
                let deficit = &mut deficits[sentence];
                *deficit = deficit.record(1.0 / distribution.denominator);
                let free = scorer.token(distribution.best);
                chosen[row] = match sentences[sentence].mode {
                    Mode::Robust => free,
                    Mode::Harvest { limits, prefix } => {
                        let forced = prefix.get(position).copied();
                        let expansion = Expansion {
                            transformer,
                            vocabulary,
                            scorer,
                            state: &state,
                            row,
                            position: position + 1,
                        };
                        hypotheses[sentence].alternatives.push(harvest(
                            &expansion,
                            distribution,
                            forced,
                            *limits,
                            scratch,
                        ));
                        forced.unwrap_or(free)
                    }
                };
            },
        );
        for ((&sentence, &token), alignment) in active.iter().zip(&chosen).zip(alignments) {
            hypotheses[sentence].tokens.push(token);
            hypotheses[sentence].alignment.push(alignment);
        }

        let unfinished: Vec<usize> = (0..active.len())
            .filter(|&row| {
                let length = hypotheses[active[row]].tokens.len();
                chosen[row] != vocabulary.eos() && length < length_cap(encoded.lengths[active[row]])
            })
            .collect();
        if unfinished.is_empty() {
            break;
        }
        if unfinished.len() < active.len() {
            state = state.select(&unfinished);
        }
        previous = unfinished.iter().map(|&row| chosen[row]).collect();
        active = unfinished.iter().map(|&row| active[row]).collect();
    }

    hypotheses
        .into_iter()
        .zip(deficits)
        .map(|(hypothesis, deficit)| Greedy {
            hypothesis,
            deficit: deficit.worst,
        })
        .collect()
}

/// Where in the decode a candidate word would be continued from.
struct Expansion<'a> {
    transformer: &'a Transformer,
    vocabulary: &'a Vocabulary,
    scorer: &'a Scorer,
    state: &'a DecoderState,
    row: usize,
    position: usize,
}

impl Expansion<'_> {
    /// Greedily extend `first` until the next word would start.
    fn complete_word(&self, first: TokenId, scratch: &mut Scratch) -> Vec<TokenId> {
        let mut state = self.state.select(&[self.row]);
        let mut word = vec![first];
        let (mut hidden, mut logits) = (Vec::new(), Vec::new());
        for position in self.position..self.position + MAX_WORD_EXTENSION {
            self.transformer.step(
                &mut state,
                Previous::Tokens(&word[word.len() - 1..]),
                position,
                scratch,
                &mut hidden,
            );
            self.scorer
                .projection
                .forward(&hidden, scratch, &mut logits);
            let next = self.scorer.token(scratch.ops.argmax(&logits));
            if next == self.vocabulary.eos() || self.vocabulary.ends_word(next) {
                break;
            }
            word.push(next);
        }
        word
    }
}

fn harvest(
    expansion: &Expansion<'_>,
    distribution: &Distribution<'_>,
    forced: Option<TokenId>,
    limits: HarvestLimits,
    scratch: &mut Scratch,
) -> Vec<WordCandidate> {
    let scorer = expansion.scorer;
    let chosen = forced.unwrap_or_else(|| scorer.token(distribution.best));
    if !expansion.vocabulary.starts_word(chosen) {
        return Vec::new();
    }
    let Some(chosen_index) = scorer.index(chosen) else {
        return Vec::new();
    };
    let probability = |index: usize| distribution.probability(index) as f32;
    let chosen_word = WordCandidate {
        tokens: vec![chosen],
        probability: probability(chosen_index),
    };
    let alternatives = distribution
        .top(limits.max_alternatives + 1)
        .into_iter()
        .filter(|&index| index != chosen_index)
        .map(|index| (scorer.token(index), probability(index)))
        .take_while(|&(_, probability)| probability >= limits.min_probability)
        .filter(|&(token, _)| expansion.vocabulary.starts_word(token))
        .take(limits.max_alternatives)
        .map(|(token, probability)| WordCandidate {
            tokens: expansion.complete_word(token, scratch),
            probability,
        });
    std::iter::once(chosen_word).chain(alternatives).collect()
}

struct Beam {
    sentence: usize,
    width: usize,
}

#[derive(Clone, Default)]
struct Path {
    tokens: Vec<TokenId>,
    alignment: Vec<Vec<f32>>,
    score: f64,
    done: bool,
}

struct Extension {
    parent: usize,
    token: TokenId,
    score: f64,
}

fn decode_beam(
    transformer: &Transformer,
    vocabulary: &Vocabulary,
    sentences: &[Sentence<'_>],
    beams: &[Beam],
    start: &DecoderState,
    scratch: &mut Scratch,
) -> Vec<Hypothesis> {
    let eos = vocabulary.eos();
    let mut scorers = Scorers::new(
        beams.iter().map(|beam| &sentences[beam.sentence]),
        transformer.output(),
    );
    let beam_of: Vec<usize> = beams
        .iter()
        .enumerate()
        .flat_map(|(b, beam)| std::iter::repeat_n(b, beam.width))
        .collect();
    let rows_of: Vec<Vec<usize>> = (0..beams.len())
        .map(|b| (0..beam_of.len()).filter(|&r| beam_of[r] == b).collect())
        .collect();
    // Only one path per beam is live at first, so that the first expansion
    // picks distinct continuations instead of copies of the same token.
    let mut paths: Vec<Path> = (0..beam_of.len())
        .map(|row| Path {
            score: if rows_of[beam_of[row]][0] == row {
                0.0
            } else {
                NEVER
            },
            ..Path::default()
        })
        .collect();
    let sources: Vec<usize> = beam_of.iter().map(|&b| beams[b].sentence).collect();
    let mut state = start.select(&sources);
    let mut previous: Vec<TokenId> = Vec::new();
    let mut hidden = Vec::new();

    for position in 0.. {
        if paths.iter().all(|path| path.done) {
            break;
        }
        let fed = if position == 0 {
            Previous::SentenceStart
        } else {
            Previous::Tokens(&previous)
        };
        let alignments = transformer.step(&mut state, fed, position, scratch, &mut hidden);
        let mut extensions: Vec<Vec<Extension>> = beams.iter().map(|_| Vec::new()).collect();
        scorers.score(
            &hidden,
            paths.len(),
            |row| beam_of[row],
            scratch,
            |row, scorer, distribution, _| {
                let beam = beam_of[row];
                let path = &paths[row];
                // A finished path stays in the running unchanged.
                if path.done {
                    extensions[beam].push(Extension {
                        parent: row,
                        token: eos,
                        score: path.score,
                    });
                    return;
                }
                let top = distribution.top(beams[beam].width);
                extensions[beam].extend(top.into_iter().map(|index| Extension {
                    parent: row,
                    token: scorer.token(index),
                    score: path.score + distribution.log_probability(index),
                }));
            },
        );

        let survivors: Vec<Extension> = extensions
            .into_iter()
            .zip(beams)
            .flat_map(|(mut extensions, beam)| {
                extensions.sort_by(|a, b| b.score.total_cmp(&a.score));
                assert!(extensions.len() >= beam.width);
                extensions.truncate(beam.width);
                extensions
            })
            .collect();
        paths = survivors
            .iter()
            .map(|extension| {
                let parent = &paths[extension.parent];
                if parent.done {
                    return parent.clone();
                }
                let sentence = &sentences[sources[extension.parent]];
                let mut path = parent.clone();
                path.tokens.push(extension.token);
                path.alignment.push(alignments[extension.parent].clone());
                path.score = extension.score;
                path.done = extension.token == eos
                    || path.tokens.len() >= length_cap(sentence.tokens.len());
                path
            })
            .collect();
        let parents: Vec<usize> = survivors.iter().map(|e| e.parent).collect();
        state = state.select(&parents);
        previous = survivors.iter().map(|e| e.token).collect();
    }

    rows_of
        .iter()
        .map(|rows| {
            let normalized = |row: usize| paths[row].score / paths[row].tokens.len() as f64;
            let best = rows[1..].iter().fold(rows[0], |best, &row| {
                if normalized(row) > normalized(best) {
                    row
                } else {
                    best
                }
            });
            Hypothesis {
                tokens: paths[best].tokens.clone(),
                alignment: paths[best].alignment.clone(),
                alternatives: Vec::new(),
            }
        })
        .collect()
}
