use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

mod alignment;
mod alternatives;
mod decode;
mod gemm;
mod layers;
mod model;
mod model_file;
mod ops;
mod service;
mod shortlist;
mod spm;
mod text;
mod transformer;

use alignment::{SoftAlignment, compose, hard_alignments};
use alternatives::word_alternatives;
use decode::{HarvestLimits, Hypothesis, Mode};
use model::{Model, ModelPaths};
use service::{Request, Service, TranslateError};
use text::{Annotated, retokenize, tokenize};

const MAX_SENTENCE_TOKENS: usize = 128;
const DEFAULT_MAX_ALTERNATIVES: usize = 5;
// Candidates harvested beyond the requested count, to leave the filters some
// slack.
const EXTRA_CANDIDATES: usize = 3;

#[derive(Debug, Clone, Copy)]
pub struct TokenAlignment {
    pub src_begin: usize,
    pub src_end: usize,
    pub tgt_begin: usize,
    pub tgt_end: usize,
}

pub struct TranslationWithAlignment {
    pub source: String,
    pub target: String,
    pub alignments: Vec<TokenAlignment>,
}

/// One candidate the model would accept in place of a chosen word, with its
/// softmax probability at that position.
#[derive(Debug, Clone)]
pub struct Alternative {
    pub text: String,
    pub prob: f32,
}

/// A target word the model was not fully confident about, with the alternatives
/// worth offering. `tgt_begin`/`tgt_end` are char offsets into the target text.
#[derive(Debug, Clone)]
pub struct WordAlternatives {
    pub tgt_begin: usize,
    pub tgt_end: usize,
    pub confidence: f32,
    pub options: Vec<Alternative>,
}

#[derive(Debug, Clone)]
pub struct TranslationWithAlternatives {
    pub source: String,
    pub target: String,
    pub alignments: Vec<TokenAlignment>,
    pub alternatives: Vec<WordAlternatives>,
}

/// Knobs for [`BlockingService::translate_with_alternatives`]. `max_alternatives`
/// caps how many options each word carries; `gate` is the minimum probability an
/// alternative needs to be surfaced.
#[derive(Debug, Clone, Copy)]
pub struct AlternativesOptions {
    pub max_alternatives: usize,
    pub gate: f32,
}

impl Default for AlternativesOptions {
    fn default() -> Self {
        Self {
            max_alternatives: 3,
            gate: 0.03,
        }
    }
}

/// Build a lookup table: byte_offset -> char_offset.
fn byte_to_char_offsets(s: &str) -> Vec<usize> {
    let mut table = vec![0usize; s.len() + 1];
    let mut char_idx = 0;
    for (byte_idx, _) in s.char_indices() {
        table[byte_idx] = char_idx;
        char_idx += 1;
    }
    table[s.len()] = char_idx;
    let mut last = char_idx;
    for i in (0..s.len()).rev() {
        if table[i] == 0 && i > 0 {
            table[i] = last;
        } else {
            last = table[i];
        }
    }
    table
}

/// Architecture knobs for a slimt Model. Pass 0 for any field to let the
/// wrapper auto-detect from the binary parameter index (encoder_l*/decoder_l*),
/// or fall back to slimt's tiny preset for fields it cannot detect.
#[derive(Debug, Clone, Copy, Default)]
pub struct ModelArch {
    pub encoder_layers: usize,
    pub decoder_layers: usize,
    pub feed_forward_depth: usize,
    pub num_heads: usize,
}

pub struct TranslationModel {
    model: Arc<Model>,
}

impl TranslationModel {
    pub fn new(
        model: &Path,
        vocabulary: &Path,
        shortlist: &Path,
        ssplit: Option<&Path>,
    ) -> Result<Self, String> {
        Self::with_arch(model, vocabulary, shortlist, ssplit, ModelArch::default())
    }

    pub fn with_arch(
        model: &Path,
        vocabulary: &Path,
        shortlist: &Path,
        ssplit: Option<&Path>,
        arch: ModelArch,
    ) -> Result<Self, String> {
        Self::with_arch_and_target_vocab(model, vocabulary, shortlist, ssplit, arch, None)
    }

    /// Two-vocab models (Mozilla's bergamot en-zh, en-ja, en-ko, en-zh_hant,
    /// zh_hant-en) ship a `srcvocab.*.spm` and a `trgvocab.*.spm` and have
    /// separate `encoder_Wemb` / `decoder_Wemb` tensors. Pass the source
    /// vocab as `vocabulary` and the target vocab via `target_vocabulary`.
    /// Single-vocab models pass `target_vocabulary=None`.
    pub fn with_arch_and_target_vocab(
        model: &Path,
        vocabulary: &Path,
        shortlist: &Path,
        ssplit: Option<&Path>,
        arch: ModelArch,
        target_vocabulary: Option<&Path>,
    ) -> Result<Self, String> {
        let _ = ssplit;
        let paths = ModelPaths {
            model,
            source_vocabulary: vocabulary,
            target_vocabulary,
            // An empty path selects decoding over the whole vocabulary.
            shortlist: Some(shortlist).filter(|path| !path.as_os_str().is_empty()),
        };
        Model::load(&paths, arch)
            .map(|model| Self {
                model: Arc::new(model),
            })
            .map_err(|error| format!("Failed to create slimt model: {error}"))
    }
}

pub struct BlockingService {
    service: Service,
}

impl BlockingService {
    pub fn new(cache_size: usize) -> Self {
        Self::with_workers(4, cache_size)
    }

    pub fn with_workers(workers: usize, cache_size: usize) -> Self {
        Self {
            service: Service::new(workers, cache_size),
        }
    }

    pub fn translate(&self, model: &TranslationModel, inputs: &[&str]) -> Vec<String> {
        self.translate_all(model, inputs, &AtomicBool::new(false), |_| {})
            .unwrap_or_else(|error| panic!("slimt translation failed: {error}"))
            .into_iter()
            .map(|translation| translation.target.text)
            .collect()
    }

    /// Translate `inputs` in a single batch (so the batcher can pack across all
    /// of them) while reporting progress and honoring cancellation.
    ///
    /// `on_progress` is called on the calling thread once per input as it
    /// finishes, with the length in bytes of the input that just completed.
    ///
    /// `cancel` is checked between batches. Setting it to `true` (from any
    /// thread) withdraws the pending batches instead of translating them, so
    /// the call returns within ~one batch. Returns `None`
    /// when the run was cancelled (partial output is discarded), `Some` with
    /// one translation per input otherwise. Pass a fresh `false` flag per call.
    pub fn translate_with_progress<F: Fn(usize) + Sync>(
        &self,
        model: &TranslationModel,
        inputs: &[&str],
        cancel: &AtomicBool,
        on_progress: F,
    ) -> Option<Vec<String>> {
        let translations = self.translate_all(model, inputs, cancel, on_progress);
        Some(
            unless_cancelled(translations)?
                .into_iter()
                .map(|translation| translation.target.text)
                .collect(),
        )
    }

    /// Alignment-bearing counterpart of [`Self::translate_with_progress`]: one
    /// batch, per-input progress, honors `cancel`. Returns `None` on cancel.
    pub fn translate_with_alignment_progress<F: Fn(usize) + Sync>(
        &self,
        model: &TranslationModel,
        inputs: &[&str],
        cancel: &AtomicBool,
        on_progress: F,
    ) -> Option<Vec<TranslationWithAlignment>> {
        let translations = self.translate_all(model, inputs, cancel, on_progress);
        Some(
            unless_cancelled(translations)?
                .into_iter()
                .map(Translation::with_alignment)
                .collect(),
        )
    }

    pub fn translate_with_alignment(
        &self,
        model: &TranslationModel,
        inputs: &[&str],
    ) -> Vec<TranslationWithAlignment> {
        self.translate_all(model, inputs, &AtomicBool::new(false), |_| {})
            .unwrap_or_else(|error| panic!("slimt translation failed: {error}"))
            .into_iter()
            .map(Translation::with_alignment)
            .collect()
    }

    /// Translate and, for each low-confidence target word, surface the
    /// alternatives the model would accept there (filtered to whole-word,
    /// non-reordering, non-inflection candidates above `opts.gate`). Forces a
    /// greedy decode, so hard sentences may translate differently than
    /// [`Self::translate`] would.
    pub fn translate_with_alternatives(
        &self,
        model: &TranslationModel,
        inputs: &[&str],
        opts: AlternativesOptions,
    ) -> Vec<TranslationWithAlternatives> {
        self.harvest(model, inputs, "", opts)
    }

    /// Re-translate `source` with `target_prefix` forced as the start of the
    /// output (the confirmed text up to and including a user-picked word), then
    /// free-run the rest. The result carries fresh alternatives on the free-run
    /// tail so the user can keep steering.
    pub fn translate_with_prefix(
        &self,
        model: &TranslationModel,
        source: &str,
        target_prefix: &str,
        opts: AlternativesOptions,
    ) -> TranslationWithAlternatives {
        self.harvest(model, &[source], target_prefix, opts)
            .pop()
            .expect("one translation per input")
    }

    pub fn pivot(
        &self,
        first: &TranslationModel,
        second: &TranslationModel,
        inputs: &[&str],
    ) -> Vec<String> {
        self.pivot_all(first, second, inputs, &AtomicBool::new(false), |_| {})
            .unwrap_or_else(|error| panic!("slimt translation failed: {error}"))
            .into_iter()
            .map(|pivoted| pivoted.second.target.text)
            .collect()
    }

    /// Cancellable, progress-reporting [`Self::pivot`]. `on_progress` fires once
    /// per input as its two-leg pivot completes, on the calling thread; `cancel`
    /// aborts both legs within ~one batch. Returns `None` on cancel.
    pub fn pivot_with_progress<F: Fn(usize) + Sync>(
        &self,
        first: &TranslationModel,
        second: &TranslationModel,
        inputs: &[&str],
        cancel: &AtomicBool,
        on_progress: F,
    ) -> Option<Vec<String>> {
        let pivoted = self.pivot_all(first, second, inputs, cancel, on_progress);
        Some(
            unless_cancelled(pivoted)?
                .into_iter()
                .map(|pivoted| pivoted.second.target.text)
                .collect(),
        )
    }

    pub fn pivot_with_alignment(
        &self,
        first: &TranslationModel,
        second: &TranslationModel,
        inputs: &[&str],
    ) -> Vec<TranslationWithAlignment> {
        self.pivot_all(first, second, inputs, &AtomicBool::new(false), |_| {})
            .unwrap_or_else(|error| panic!("slimt translation failed: {error}"))
            .into_iter()
            .map(Pivoted::with_alignment)
            .collect()
    }

    /// Cancellable, progress-reporting [`Self::pivot_with_alignment`].
    pub fn pivot_with_alignment_progress<F: Fn(usize) + Sync>(
        &self,
        first: &TranslationModel,
        second: &TranslationModel,
        inputs: &[&str],
        cancel: &AtomicBool,
        on_progress: F,
    ) -> Option<Vec<TranslationWithAlignment>> {
        let pivoted = self.pivot_all(first, second, inputs, cancel, on_progress);
        Some(
            unless_cancelled(pivoted)?
                .into_iter()
                .map(Pivoted::with_alignment)
                .collect(),
        )
    }

    fn translate_all(
        &self,
        model: &TranslationModel,
        inputs: &[&str],
        cancel: &AtomicBool,
        on_progress: impl Fn(usize),
    ) -> Result<Vec<Translation>, TranslateError> {
        self.translate_in_mode(model, inputs, Mode::Robust, cancel, on_progress)
    }

    fn translate_in_mode(
        &self,
        model: &TranslationModel,
        inputs: &[&str],
        mode: Mode,
        cancel: &AtomicBool,
        on_progress: impl Fn(usize),
    ) -> Result<Vec<Translation>, TranslateError> {
        let model = &model.model;
        let mode = Arc::new(mode);
        let (mut sources, requests): (Vec<_>, Vec<_>) = inputs
            .iter()
            .map(|input| tokenize(model.source(), input, MAX_SENTENCE_TOKENS))
            .map(|tokenized| {
                let request = Request {
                    segments: tokenized.segments,
                    mode: mode.clone(),
                };
                (Some(tokenized.source), request)
            })
            .unzip();
        let mut translations: Vec<Option<Translation>> = inputs.iter().map(|_| None).collect();
        let mut call = self.service.call(cancel);
        call.submit(model, requests);
        while let Some((i, hypotheses)) = call.next()? {
            let source = sources[i].take().expect("a request completes once");
            translations[i] = Some(Translation::new(model, source, hypotheses));
            on_progress(inputs[i].len());
        }
        Ok(all_completed(translations))
    }

    fn harvest(
        &self,
        model: &TranslationModel,
        inputs: &[&str],
        prefix: &str,
        opts: AlternativesOptions,
    ) -> Vec<TranslationWithAlternatives> {
        let opts = AlternativesOptions {
            max_alternatives: if opts.max_alternatives == 0 {
                DEFAULT_MAX_ALTERNATIVES
            } else {
                opts.max_alternatives
            },
            ..opts
        };
        let target = model.model.target();
        let mode = Mode::Harvest {
            limits: HarvestLimits {
                max_alternatives: opts.max_alternatives + EXTRA_CANDIDATES,
                min_probability: opts.gate,
            },
            prefix: target.encode(prefix).iter().map(|t| t.id).collect(),
        };
        self.translate_in_mode(model, inputs, mode, &AtomicBool::new(false), |_| {})
            .unwrap_or_else(|error| panic!("slimt translation failed: {error}"))
            .into_iter()
            .map(|translation| {
                let candidates: Vec<_> = translation
                    .hypotheses
                    .iter()
                    .map(|hypothesis| &hypothesis.alternatives[..])
                    .collect();
                let words = word_alternatives(&translation.target, &candidates, target, opts);
                let offsets = byte_to_char_offsets(&translation.target.text);
                let aligned = translation.with_alignment();
                TranslationWithAlternatives {
                    source: aligned.source,
                    target: aligned.target,
                    alignments: aligned.alignments,
                    alternatives: words
                        .into_iter()
                        .map(|word| WordAlternatives {
                            tgt_begin: offsets[word.tgt_begin],
                            tgt_end: offsets[word.tgt_end],
                            ..word
                        })
                        .collect(),
                }
            })
            .collect()
    }

    fn pivot_all(
        &self,
        first: &TranslationModel,
        second: &TranslationModel,
        inputs: &[&str],
        cancel: &AtomicBool,
        on_progress: impl Fn(usize),
    ) -> Result<Vec<Pivoted>, TranslateError> {
        enum Leg {
            First {
                input: usize,
                source: Annotated,
            },
            Second {
                input: usize,
                first: Translation,
                source: Annotated,
            },
        }
        let mode = Arc::new(Mode::Robust);
        // Requests are numbered as they are submitted, so each one's leg sits
        // at its own number.
        let (mut legs, requests): (Vec<_>, Vec<_>) = inputs
            .iter()
            .enumerate()
            .map(|(input, text)| {
                let tokenized = tokenize(first.model.source(), text, MAX_SENTENCE_TOKENS);
                let request = Request {
                    segments: tokenized.segments,
                    mode: mode.clone(),
                };
                let source = tokenized.source;
                (Some(Leg::First { input, source }), request)
            })
            .unzip();
        let mut pivoted: Vec<Option<Pivoted>> = inputs.iter().map(|_| None).collect();
        let mut call = self.service.call(cancel);
        call.submit(&first.model, requests);
        while let Some((i, hypotheses)) = call.next()? {
            match legs[i].take().expect("a request completes once") {
                Leg::First { input, source } => {
                    let first = Translation::new(&first.model, source, hypotheses);
                    let tokenized = retokenize(second.model.source(), &first.target);
                    legs.push(Some(Leg::Second {
                        input,
                        first,
                        source: tokenized.source,
                    }));
                    call.submit(
                        &second.model,
                        [Request {
                            segments: tokenized.segments,
                            mode: mode.clone(),
                        }],
                    );
                }
                Leg::Second {
                    input,
                    first,
                    source,
                } => {
                    let second = Translation::new(&second.model, source, hypotheses);
                    pivoted[input] = Some(Pivoted { first, second });
                    on_progress(1);
                }
            }
        }
        Ok(all_completed(pivoted))
    }
}

fn all_completed<T>(results: Vec<Option<T>>) -> Vec<T> {
    results
        .into_iter()
        .map(|result| result.expect("every request completed"))
        .collect()
}

fn unless_cancelled<T>(result: Result<T, TranslateError>) -> Option<T> {
    match result {
        Ok(value) => Some(value),
        Err(TranslateError::Cancelled) => None,
        Err(error) => panic!("slimt translation failed: {error}"),
    }
}

struct Translation {
    source: Annotated,
    target: Annotated,
    hypotheses: Vec<Arc<Hypothesis>>,
}

impl Translation {
    fn new(model: &Model, source: Annotated, hypotheses: Vec<Arc<Hypothesis>>) -> Self {
        let target = source.translated(model.target(), hypotheses.iter().map(|h| &h.tokens[..]));
        Self {
            source,
            target,
            hypotheses,
        }
    }

    fn with_alignment(self) -> TranslationWithAlignment {
        let soft: Vec<SoftAlignment> = self
            .hypotheses
            .iter()
            .map(|hypothesis| hypothesis.alignment.clone())
            .collect();
        align(self.source, self.target, &soft)
    }
}

struct Pivoted {
    first: Translation,
    second: Translation,
}

impl Pivoted {
    fn with_alignment(self) -> TranslationWithAlignment {
        let Self { first, second } = self;
        let soft: Vec<SoftAlignment> = first
            .hypotheses
            .iter()
            .zip(&second.hypotheses)
            .zip(first.target.sentences.iter().zip(&second.source.sentences))
            .map(|((first, second), (pivot_out, pivot_in))| {
                compose(&first.alignment, pivot_out, pivot_in, &second.alignment)
            })
            .collect();
        align(first.source, second.target, &soft)
    }
}

fn align(source: Annotated, target: Annotated, soft: &[SoftAlignment]) -> TranslationWithAlignment {
    let source_offsets = byte_to_char_offsets(&source.text);
    let target_offsets = byte_to_char_offsets(&target.text);
    let alignments = hard_alignments(&source, &target, soft)
        .into_iter()
        .map(|a| TokenAlignment {
            src_begin: source_offsets[a.src_begin],
            src_end: source_offsets[a.src_end],
            tgt_begin: target_offsets[a.tgt_begin],
            tgt_end: target_offsets[a.tgt_end],
        })
        .collect();
    TranslationWithAlignment {
        source: source.text,
        target: target.text,
        alignments,
    }
}
