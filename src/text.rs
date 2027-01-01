use std::ops::Range;

use crate::spm::{Token, TokenId, Vocabulary};

/// Text together with the byte ranges of its sentences' tokens. Tokens of a
/// sentence are contiguous, and every sentence has at least one.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Annotated {
    pub text: String,
    pub sentences: Vec<Vec<Range<usize>>>,
}

pub struct Tokenized {
    pub source: Annotated,
    pub segments: Vec<Vec<TokenId>>,
}

fn sentence_range(tokens: &[Range<usize>]) -> Range<usize> {
    match tokens {
        [first, .., last] => first.start..last.end,
        [only] => only.clone(),
        [] => unreachable!("sentences have at least one token"),
    }
}

impl Annotated {
    pub fn sentence(&self, index: usize) -> Range<usize> {
        sentence_range(&self.sentences[index])
    }

    /// Whatever separates sentence `index` from the one before it.
    fn gap(&self, index: usize) -> &str {
        let start = match index {
            0 => 0,
            _ => self.sentence(index - 1).end,
        };
        let end = if index == self.sentences.len() {
            self.text.len()
        } else {
            self.sentence(index).start
        };
        &self.text[start..end]
    }

    /// Decodes one translation per sentence of `self`, keeping its gaps.
    pub fn translated<'t>(
        &self,
        vocabulary: &Vocabulary,
        translations: impl Iterator<Item = &'t [TokenId]>,
    ) -> Self {
        let mut target = Self::default();
        for (i, tokens) in translations.enumerate() {
            target.text.push_str(self.gap(i));
            let offset = target.text.len();
            let decoded = vocabulary.decode(tokens);
            target.text.push_str(&decoded.text);
            target.sentences.push(
                decoded
                    .tokens
                    .into_iter()
                    .map(|token| offset + token.start..offset + token.end)
                    .collect(),
            );
        }
        if !target.sentences.is_empty() {
            target.text.push_str(self.gap(self.sentences.len()));
        }
        target
    }
}

fn segment(tokens: &[Token], empty_at: usize, eos: TokenId) -> (Vec<Range<usize>>, Vec<TokenId>) {
    let end = tokens.last().map_or(empty_at, |token| token.range.end);
    let ranges = tokens.iter().map(|token| token.range.clone());
    let ids = tokens.iter().map(|token| token.id);
    (
        ranges.chain(std::iter::once(end..end)).collect(),
        ids.chain([eos]).collect(),
    )
}

/// Tokenizes `input` as one sentence, split only if it is longer than
/// `max_length` tokens including the end-of-sentence marker.
pub fn tokenize(vocabulary: &Vocabulary, input: &str, max_length: usize) -> Tokenized {
    let tokens = vocabulary.encode(input);
    let (sentences, segments) = tokens
        .chunks(max_length - 1)
        .map(|chunk| segment(chunk, 0, vocabulary.eos()))
        .unzip();
    Tokenized {
        source: Annotated {
            text: input.to_string(),
            sentences,
        },
        segments,
    }
}

/// Tokenizes text whose sentences are already known, keeping them one to one.
pub fn retokenize(vocabulary: &Vocabulary, text: &Annotated) -> Tokenized {
    let (sentences, segments) = (0..text.sentences.len())
        .map(|i| {
            let range = text.sentence(i);
            let tokens: Vec<Token> = vocabulary
                .encode(&text.text[range.clone()])
                .into_iter()
                .map(|token| Token {
                    id: token.id,
                    range: range.start + token.range.start..range.start + token.range.end,
                })
                .collect();
            segment(&tokens, range.end, vocabulary.eos())
        })
        .unzip();
    Tokenized {
        source: Annotated {
            text: text.text.clone(),
            sentences,
        },
        segments,
    }
}
