use std::ops::Range;

use crate::TokenAlignment;
use crate::text::Annotated;

/// `[target token][source token]` attention of one sentence.
pub type SoftAlignment = Vec<Vec<f32>>;

/// Reduces soft alignments to byte-range pairs: for each source token, the
/// target token that attends to it most. Going from source to target covers
/// every source token, which is what style transfer needs: a styled source
/// word always reaches a target.
pub fn hard_alignments(
    source: &Annotated,
    target: &Annotated,
    alignments: &[SoftAlignment],
) -> Vec<TokenAlignment> {
    let sentences = source.sentences.iter().zip(&target.sentences);
    sentences
        .zip(alignments)
        .flat_map(|((source, target), alignment)| {
            source.iter().enumerate().filter_map(move |(s, source)| {
                let strongest = alignment.iter().zip(target).fold(
                    (-1.0, None),
                    |(best, at), (weights, target)| {
                        if weights[s] > best {
                            (weights[s], Some(target))
                        } else {
                            (best, at)
                        }
                    },
                );
                let target = strongest.1?;
                (!source.is_empty() && !target.is_empty()).then_some(TokenAlignment {
                    src_begin: source.start,
                    src_end: source.end,
                    tgt_begin: target.start,
                    tgt_end: target.end,
                })
            })
        })
        .collect()
}

/// Chains source-to-pivot and pivot-to-target alignments. The two models
/// tokenize the pivot text differently, `pivot_out` and `pivot_in`.
pub fn compose(
    source_given_pivot: &SoftAlignment,
    pivot_out: &[Range<usize>],
    pivot_in: &[Range<usize>],
    pivot_given_target: &SoftAlignment,
) -> SoftAlignment {
    let source_len = source_given_pivot.first().map_or(0, Vec::len);
    transfer_through_bytes(pivot_out, pivot_in, pivot_given_target)
        .iter()
        .map(|pivot_weights| {
            let mut combined = vec![0.0; source_len];
            for (source_weights, pivot_weight) in source_given_pivot.iter().zip(pivot_weights) {
                for (combined, source_weight) in combined.iter_mut().zip(source_weights) {
                    *combined += source_weight * pivot_weight;
                }
            }
            combined
        })
        .collect()
}

/// Re-expresses weights over the `from` tokens as weights over the `to`
/// tokens by spreading each token's weight evenly across its bytes.
fn transfer_through_bytes(
    to: &[Range<usize>],
    from: &[Range<usize>],
    weights: &SoftAlignment,
) -> SoftAlignment {
    let mut shares: Vec<(usize, usize, f32)> = Vec::new();
    let (mut t, mut f) = (0, 0);
    while t < to.len() && f < from.len() {
        let (to, from) = (&to[t], &from[f]);
        if to == from {
            shares.push((t, f, 1.0));
        } else {
            let overlap = to
                .end
                .min(from.end)
                .saturating_sub(to.start.max(from.start));
            if overlap > 0 {
                shares.push((t, f, overlap as f32 / from.len() as f32));
            }
        }
        if to.end <= from.end {
            t += 1;
        }
        if from.end <= to.end {
            f += 1;
        }
    }
    weights
        .iter()
        .map(|weights| {
            let mut transferred = vec![0.0; to.len()];
            for &(t, f, share) in &shares {
                transferred[t] += weights[f] * share;
            }
            // Only the end-of-sentence marker can be left over, when the first
            // model never produced one.
            for surplus in &weights[f..] {
                for weight in &mut transferred {
                    *weight += surplus / to.len() as f32;
                }
            }
            transferred
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_tokens_transfer_unchanged() {
        let tokens = [0..3, 3..7, 7..7];
        let weights = vec![vec![0.2, 0.7, 0.1]];
        assert_eq!(transfer_through_bytes(&tokens, &tokens, &weights), weights);
    }

    #[test]
    fn a_token_split_in_two_shares_its_weight_by_bytes() {
        let out = transfer_through_bytes(&[0..1, 1..4, 4..4], &[0..4, 4..4], &vec![vec![0.8, 0.2]]);
        assert_eq!(out, vec![vec![0.2, 0.6, 0.2]].map_close(&out));
    }

    #[test]
    fn a_surplus_marker_is_spread_over_all_tokens() {
        let out = transfer_through_bytes(
            &[0..2, 2..4],
            &[0..2, 2..4, 4..4],
            &vec![vec![0.5, 0.3, 0.2]],
        );
        assert_eq!(out, vec![vec![0.6, 0.4]].map_close(&out));
    }

    trait MapClose {
        fn map_close(self, actual: &Self) -> Self;
    }

    impl MapClose for SoftAlignment {
        fn map_close(self, actual: &Self) -> Self {
            self.into_iter()
                .zip(actual)
                .map(|(row, actual)| {
                    row.into_iter()
                        .zip(actual)
                        .map(|(x, &a)| if (x - a).abs() < 1e-6 { a } else { x })
                        .collect()
                })
                .collect()
        }
    }

    #[test]
    fn hard_alignment_covers_every_source_token_with_text() {
        let source = Annotated {
            text: "a b".into(),
            sentences: vec![vec![0..1, 1..3, 3..3]],
        };
        let target = Annotated {
            text: "xy".into(),
            sentences: vec![vec![0..1, 1..2, 2..2]],
        };
        let soft = vec![
            vec![0.1, 0.8, 0.1],
            vec![0.3, 0.1, 0.6],
            vec![0.2, 0.2, 0.6],
        ];
        let pairs: Vec<_> = hard_alignments(&source, &target, &[soft])
            .iter()
            .map(|a| (a.src_begin, a.src_end, a.tgt_begin, a.tgt_end))
            .collect();
        assert_eq!(pairs, [(0, 1, 1, 2), (1, 3, 0, 1)]);
    }
}
