use std::fmt;

use crate::spm::{TokenId, Vocabulary};

const MAGIC: u64 = 0xF11A_48D5_0134_17F5;
const MIN_CANDIDATES: usize = 1000;
const ALIGNMENT: usize = 8;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShortlistError {
    Truncated,
    Magic,
    Size,
    Offsets,
    Vocabulary,
}

impl fmt::Display for ShortlistError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Truncated => "shortlist file is truncated",
            Self::Magic => "shortlist file has the wrong magic number",
            Self::Size => "shortlist file size does not match its header",
            Self::Offsets => "shortlist file has an inconsistent offset table",
            Self::Vocabulary => "shortlist file does not match the vocabulary",
        })
    }
}

/// Which target tokens are worth considering given the source tokens.
pub struct Shortlist {
    frequent: usize,
    offsets: Vec<usize>,
    targets: Vec<TokenId>,
    target_size: usize,
    source_digits: Vec<bool>,
    target_digits: Vec<TokenId>,
}

impl Shortlist {
    pub fn parse(
        bytes: &[u8],
        source: &Vocabulary,
        target: &Vocabulary,
    ) -> Result<Self, ShortlistError> {
        let (header, body) = bytes
            .split_first_chunk::<48>()
            .ok_or(ShortlistError::Truncated)?;
        let u64_from = |chunk: &[u8]| u64::from_le_bytes(chunk.try_into().expect("eight bytes"));
        let field = |i: usize| u64_from(&header[i * 8..(i + 1) * 8]);
        let count = |i: usize| usize::try_from(field(i)).map_err(|_| ShortlistError::Size);
        if field(0) != MAGIC {
            return Err(ShortlistError::Magic);
        }
        let (frequent, offset_count, target_count) = (count(2)?, count(4)?, count(5)?);
        let offsets_len = offset_count.checked_mul(8).ok_or(ShortlistError::Size)?;
        let targets_len = target_count.checked_mul(4).ok_or(ShortlistError::Size)?;
        if offsets_len.checked_add(targets_len) != Some(body.len()) {
            return Err(ShortlistError::Size);
        }
        let (offsets, targets) = body.split_at(offsets_len);
        let offsets: Vec<usize> = offsets
            .chunks_exact(8)
            .map(|chunk| usize::try_from(u64_from(chunk)).map_err(|_| ShortlistError::Offsets))
            .collect::<Result<_, _>>()?;
        let targets: Vec<TokenId> = targets
            .chunks_exact(4)
            .map(|chunk| TokenId(u32::from_le_bytes(chunk.try_into().expect("four bytes"))))
            .collect();
        if !offsets.is_sorted() || offsets.last() != Some(&targets.len()) {
            return Err(ShortlistError::Offsets);
        }
        if offsets.len() <= source.len() || targets.iter().any(|t| t.index() >= target.len()) {
            return Err(ShortlistError::Vocabulary);
        }
        Ok(Self {
            frequent: frequent.min(target.len()),
            offsets,
            targets,
            target_size: target.len(),
            source_digits: source.ids().map(|id| source.is_digits(id)).collect(),
            target_digits: target.ids().filter(|&id| target.is_digits(id)).collect(),
        })
    }

    /// The candidates for translating `words`, sorted.
    pub fn candidates(&self, words: &[TokenId]) -> Vec<TokenId> {
        let mut selected = vec![false; self.target_size];
        selected[..self.frequent].fill(true);
        for word in words {
            let range = self.offsets[word.index()]..self.offsets[word.index() + 1];
            for target in &self.targets[range] {
                selected[target.index()] = true;
            }
        }
        // Ids are ordered by frequency, so the next unselected ones are the
        // most useful padding.
        self.pad(&mut selected, MIN_CANDIDATES);
        // Digit pieces come after the frequency top-up so they never displace
        // the frequent pieces that budget exists to supply.
        if words.iter().any(|word| self.source_digits[word.index()]) {
            for digit in &self.target_digits {
                selected[digit.index()] = true;
            }
            self.pad(&mut selected, 0);
        }
        (0u32..)
            .zip(selected)
            .filter(|&(_, selected)| selected)
            .map(|(id, _)| TokenId(id))
            .collect()
    }

    fn pad(&self, selected: &mut [bool], minimum: usize) {
        let count = selected.iter().filter(|&&selected| selected).count();
        let missing = count.max(minimum).next_multiple_of(ALIGNMENT) - count;
        selected[self.frequent..]
            .iter_mut()
            .filter(|selected| !**selected)
            .take(missing)
            .for_each(|selected| *selected = true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spm::tests::vocabulary;

    fn serialized(frequent: u64, offsets: &[u64], targets: &[u32]) -> Vec<u8> {
        let header = [
            MAGIC,
            0,
            frequent,
            0,
            offsets.len() as u64,
            targets.len() as u64,
        ];
        header
            .iter()
            .chain(offsets)
            .flat_map(|x| x.to_le_bytes())
            .chain(targets.iter().flat_map(|x| x.to_le_bytes()))
            .collect()
    }

    fn names(n: usize) -> Vec<String> {
        (0..n).map(|i| format!("p{i}x")).collect()
    }

    fn target(n: usize) -> Vocabulary {
        let mut names = names(n);
        names.push("7".to_string());
        vocabulary(&names.iter().map(String::as_str).collect::<Vec<_>>())
    }

    #[test]
    fn candidates_are_sorted_aligned_and_include_the_translations() {
        let (source, target) = (vocabulary(&["a", "5"]), target(1997));
        let bytes = serialized(10, &[0, 0, 0, 2, 2], &[1500, 1400]);
        let shortlist = Shortlist::parse(&bytes, &source, &target).unwrap();

        let plain = shortlist.candidates(&[TokenId(2)]);
        assert_eq!(plain.len(), MIN_CANDIDATES);
        assert!(plain.is_sorted());
        assert!(plain.contains(&TokenId(1400)) && plain.contains(&TokenId(1500)));
        assert!(!plain.contains(&TokenId(1999)));

        let digits = shortlist.candidates(&[TokenId(3)]);
        assert_eq!(digits.len(), MIN_CANDIDATES + ALIGNMENT);
        assert!(digits.contains(&TokenId(1999)));
    }

    #[test]
    fn a_small_vocabulary_is_used_whole() {
        let (source, target) = (vocabulary(&["a"]), target(18));
        let bytes = serialized(100, &[0, 0, 0, 0], &[]);
        let shortlist = Shortlist::parse(&bytes, &source, &target).unwrap();
        assert_eq!(shortlist.candidates(&[TokenId(2)]).len(), target.len());
    }

    #[test]
    fn inconsistent_files_are_rejected() {
        let (source, target) = (vocabulary(&["a"]), target(18));
        let parse = |bytes: &[u8]| Shortlist::parse(bytes, &source, &target).err();
        let good = serialized(1, &[0, 0, 0, 1], &[3]);
        assert_eq!(parse(&good), None);
        assert_eq!(parse(&good[..40]), Some(ShortlistError::Truncated));
        assert_eq!(parse(&good[..good.len() - 1]), Some(ShortlistError::Size));
        assert_eq!(parse(&[0; 64]), Some(ShortlistError::Magic));
        let descending = serialized(1, &[0, 1, 0, 1], &[3]);
        assert_eq!(parse(&descending), Some(ShortlistError::Offsets));
        let beyond_target = serialized(1, &[0, 0, 0, 1], &[300]);
        assert_eq!(parse(&beyond_target), Some(ShortlistError::Vocabulary));
        let too_few_words = serialized(1, &[0, 1], &[3]);
        assert_eq!(parse(&too_few_words), Some(ShortlistError::Vocabulary));
    }
}
