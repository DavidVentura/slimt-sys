use crate::decode::WordCandidate;
use crate::spm::Vocabulary;
use crate::text::Annotated;
use crate::{Alternative, AlternativesOptions, WordAlternatives};

/// Case variants and words that merely extend one another ("gran"/"grande")
/// are not worth offering as alternatives.
fn is_variant(a: &str, b: &str) -> bool {
    let (a, b) = (a.to_ascii_lowercase(), b.to_ascii_lowercase());
    let (shorter, longer) = if a.len() < b.len() { (a, b) } else { (b, a) };
    shorter == longer || (!shorter.is_empty() && longer.starts_with(&shorter))
}

fn continues_word(token: &str) -> bool {
    token
        .bytes()
        .next()
        .is_some_and(|b| b >= 0x80 || b.is_ascii_alphanumeric())
}

/// Picks the candidates to offer for each uncertain word of `target`. Offsets
/// are in bytes.
pub fn word_alternatives(
    target: &Annotated,
    candidates: &[&[Vec<WordCandidate>]],
    vocabulary: &Vocabulary,
    options: AlternativesOptions,
) -> Vec<WordAlternatives> {
    let text = target.text.as_str();
    let mut out = Vec::new();
    for (s, (tokens, candidates)) in target.sentences.iter().zip(candidates).enumerate() {
        let sentence = target.sentence(s);
        for (t, candidates) in candidates.iter().enumerate() {
            let starts_word = t == 0 || text[tokens[t].clone()].starts_with(' ');
            let Some((chosen, alternatives)) = candidates.split_first() else {
                continue;
            };
            if !starts_word {
                continue;
            }
            let end = tokens[t + 1..]
                .iter()
                .take_while(|token| continues_word(&text[(*token).clone()]))
                .last()
                .map_or(tokens[t].end, |token| token.end);
            let begin = tokens[t].start + usize::from(text[tokens[t].start..].starts_with(' '));
            let word = text[begin.min(end)..end].trim_matches(' ');

            // A candidate already present elsewhere in the sentence is another
            // word order, not another word.
            let used_elsewhere = |candidate: &str| {
                text[sentence.clone()]
                    .match_indices(&format!(" {candidate}"))
                    .map(|(at, _)| sentence.start + at + 1)
                    .any(|at| at < begin || at >= end)
            };
            let mut seen: Vec<String> = Vec::new();
            let options: Vec<Alternative> = alternatives
                .iter()
                .take_while(|candidate| candidate.probability >= options.gate)
                .filter_map(|candidate| {
                    let decoded = vocabulary.decode(&candidate.tokens).text;
                    let text = decoded.trim_matches(' ');
                    let key = text.to_ascii_lowercase();
                    if text.is_empty() || is_variant(text, word) || seen.contains(&key) {
                        return None;
                    }
                    seen.push(key);
                    (!used_elsewhere(text)).then(|| Alternative {
                        text: text.to_string(),
                        prob: candidate.probability,
                    })
                })
                .take(options.max_alternatives)
                .collect();
            if !options.is_empty() {
                out.push(WordAlternatives {
                    tgt_begin: begin,
                    tgt_end: end,
                    confidence: chosen.probability,
                    options,
                });
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::is_variant;

    #[test]
    fn variants_differ_only_in_case_or_ending() {
        assert!(is_variant("Mi", "mi"));
        assert!(is_variant("grande", "Gran"));
        assert!(!is_variant("casa", "hogar"));
        assert!(!is_variant("", "hogar"));
    }
}
