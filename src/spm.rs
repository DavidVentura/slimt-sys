use std::fmt;
use std::ops::Range;

const SPACE_SYMBOL: &str = "\u{2581}";
const REPLACEMENT: &str = "\u{FFFD}";
const UNKNOWN_PENALTY: f32 = 10.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TokenId(pub u32);

impl TokenId {
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Token {
    pub id: TokenId,
    pub range: Range<usize>,
}

pub struct Decoded {
    pub text: String,
    pub tokens: Vec<Range<usize>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VocabError {
    Truncated,
    InvalidField(&'static str),
    Unsupported(&'static str),
    Missing(&'static str),
}

impl fmt::Display for VocabError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => write!(f, "vocabulary file is truncated"),
            Self::InvalidField(name) => write!(f, "vocabulary has an invalid {name}"),
            Self::Unsupported(name) => write!(f, "vocabulary uses unsupported {name}"),
            Self::Missing(name) => write!(f, "vocabulary defines no {name}"),
        }
    }
}

mod wire {
    use super::VocabError;

    #[derive(Clone, Copy)]
    pub enum Value<'a> {
        Varint(u64),
        Fixed32([u8; 4]),
        Fixed64,
        Bytes(&'a [u8]),
    }

    impl<'a> Value<'a> {
        pub fn bytes(self, name: &'static str) -> Result<&'a [u8], VocabError> {
            match self {
                Self::Bytes(bytes) => Ok(bytes),
                _ => Err(VocabError::InvalidField(name)),
            }
        }

        pub fn string(self, name: &'static str) -> Result<String, VocabError> {
            String::from_utf8(self.bytes(name)?.to_vec())
                .map_err(|_| VocabError::InvalidField(name))
        }

        pub fn varint(self, name: &'static str) -> Result<u64, VocabError> {
            match self {
                Self::Varint(value) => Ok(value),
                _ => Err(VocabError::InvalidField(name)),
            }
        }

        pub fn float(self, name: &'static str) -> Result<f32, VocabError> {
            match self {
                Self::Fixed32(bytes) => Ok(f32::from_le_bytes(bytes)),
                _ => Err(VocabError::InvalidField(name)),
            }
        }
    }

    pub struct Fields<'a>(pub &'a [u8]);

    impl<'a> Fields<'a> {
        fn take(&mut self, n: usize) -> Result<&'a [u8], VocabError> {
            let (head, tail) = self.0.split_at_checked(n).ok_or(VocabError::Truncated)?;
            self.0 = tail;
            Ok(head)
        }

        fn varint(&mut self) -> Result<u64, VocabError> {
            let mut value = 0u64;
            for shift in (0..64).step_by(7) {
                let byte = self.take(1)?[0];
                value |= u64::from(byte & 0x7F) << shift;
                if byte & 0x80 == 0 {
                    return Ok(value);
                }
            }
            Err(VocabError::InvalidField("varint"))
        }

        fn field(&mut self) -> Result<(u64, Value<'a>), VocabError> {
            let key = self.varint()?;
            let value = match key & 7 {
                0 => Value::Varint(self.varint()?),
                1 => self.take(8).map(|_| Value::Fixed64)?,
                2 => {
                    let len = usize::try_from(self.varint()?).map_err(|_| VocabError::Truncated)?;
                    Value::Bytes(self.take(len)?)
                }
                5 => Value::Fixed32(self.take(4)?.try_into().expect("took four bytes")),
                _ => return Err(VocabError::InvalidField("wire type")),
            };
            Ok((key >> 3, value))
        }
    }

    impl<'a> Iterator for Fields<'a> {
        type Item = Result<(u64, Value<'a>), VocabError>;

        fn next(&mut self) -> Option<Self::Item> {
            if self.0.is_empty() {
                return None;
            }
            let field = self.field();
            if field.is_err() {
                self.0 = &[];
            }
            Some(field)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PieceKind {
    Normal,
    Unknown,
    Control,
    UserDefined,
    Unused,
    Byte(u8),
}

struct Piece {
    text: String,
    score: f32,
    kind: PieceKind,
}

impl Piece {
    fn parse(bytes: &[u8]) -> Result<Self, VocabError> {
        let mut text = String::new();
        let mut score = 0.0;
        let mut kind = 1;
        for field in wire::Fields(bytes) {
            match field? {
                (1, value) => text = value.string("piece")?,
                (2, value) => score = value.float("piece score")?,
                (3, value) => kind = value.varint("piece type")?,
                _ => {}
            }
        }
        if text.is_empty() {
            return Err(VocabError::InvalidField("piece"));
        }
        let kind = match kind {
            1 => PieceKind::Normal,
            2 => PieceKind::Unknown,
            3 => PieceKind::Control,
            4 => PieceKind::UserDefined,
            5 => PieceKind::Unused,
            6 => text
                .strip_prefix("<0x")
                .and_then(|rest| rest.strip_suffix('>'))
                .and_then(|hex| u8::from_str_radix(hex, 16).ok())
                .map(PieceKind::Byte)
                .ok_or(VocabError::InvalidField("byte piece"))?,
            _ => return Err(VocabError::InvalidField("piece type")),
        };
        Ok(Self { text, score, kind })
    }
}

struct TrainerSpec {
    unknown_surface: String,
    eos_piece: String,
    byte_fallback: bool,
}

impl TrainerSpec {
    fn parse(bytes: &[u8]) -> Result<Self, VocabError> {
        let mut spec = Self {
            unknown_surface: " \u{2047} ".to_string(),
            eos_piece: "</s>".to_string(),
            byte_fallback: false,
        };
        for field in wire::Fields(bytes) {
            match field? {
                (3, value) if value.varint("model type")? != 1 => {
                    return Err(VocabError::Unsupported("model type (only unigram works)"));
                }
                (24, value) if value.varint("whitespace mode")? != 0 => {
                    return Err(VocabError::Unsupported("whitespace-as-suffix mode"));
                }
                (35, value) => spec.byte_fallback = value.varint("byte fallback")? != 0,
                (44, value) => spec.unknown_surface = value.string("unknown surface")?,
                (47, value) => spec.eos_piece = value.string("eos piece")?,
                _ => {}
            }
        }
        Ok(spec)
    }
}

struct ByteTrie {
    // Children of node n are edges[starts[n]..starts[n + 1]], sorted by byte;
    // edge e leads to node e + 1.
    starts: Vec<u32>,
    edges: Vec<u8>,
    values: Vec<Option<TokenId>>,
}

impl ByteTrie {
    const ROOT: usize = 0;

    fn new(mut entries: Vec<(&[u8], TokenId)>) -> Result<Self, VocabError> {
        entries.sort_unstable();
        if entries.windows(2).any(|pair| pair[0].0 == pair[1].0) {
            return Err(VocabError::InvalidField("duplicate piece"));
        }
        let mut trie = Self {
            starts: vec![0],
            edges: Vec::new(),
            values: vec![None],
        };
        let mut level = vec![(0..entries.len(), 0usize)];
        while !level.is_empty() {
            let mut next = Vec::new();
            for (range, depth) in level {
                let node = trie.starts.len() - 1;
                let mut at = range.start;
                if at < range.end && entries[at].0.len() == depth {
                    trie.values[node] = Some(entries[at].1);
                    at += 1;
                }
                while at < range.end {
                    let byte = entries[at].0[depth];
                    let len = entries[at..range.end].partition_point(|e| e.0[depth] == byte);
                    trie.edges.push(byte);
                    trie.values.push(None);
                    next.push((at..at + len, depth + 1));
                    at += len;
                }
                trie.starts.push(trie.edges.len() as u32);
            }
            level = next;
        }
        Ok(trie)
    }

    fn step(&self, node: usize, byte: u8) -> Option<usize> {
        let (start, end) = (self.starts[node] as usize, self.starts[node + 1] as usize);
        let children = &self.edges[start..end];
        let found = if children.len() > 16 {
            children.binary_search(&byte).ok()
        } else {
            children.iter().position(|&edge| edge == byte)
        };
        found.map(|i| start + i + 1)
    }

    fn prefixes<'a>(&'a self, text: &'a [u8]) -> impl Iterator<Item = (usize, TokenId)> + 'a {
        text.iter()
            .scan(Self::ROOT, |node, &byte| {
                *node = self.step(*node, byte)?;
                Some(self.values[*node])
            })
            .enumerate()
            .filter_map(|(i, value)| value.map(|id| (i + 1, id)))
    }
}

/// Precompiled normalization rules: a darts-clone double array mapping input
/// prefixes to offsets of NUL-terminated replacements.
struct CharsMap {
    units: Vec<u32>,
    replacements: Vec<u8>,
}

impl CharsMap {
    fn parse(blob: &[u8]) -> Result<Self, VocabError> {
        let (size, rest) = blob.split_first_chunk::<4>().ok_or(VocabError::Truncated)?;
        let (trie, replacements) = rest
            .split_at_checked(u32::from_le_bytes(*size) as usize)
            .ok_or(VocabError::Truncated)?;
        let map = Self {
            units: trie
                .chunks_exact(4)
                .map(|unit| u32::from_le_bytes(unit.try_into().expect("four-byte chunk")))
                .collect(),
            replacements: replacements.to_vec(),
        };
        if map.units.is_empty() || map.replacements.last() != Some(&0) {
            return Err(VocabError::InvalidField("normalization rules"));
        }
        Ok(map)
    }

    fn offset(unit: u32) -> usize {
        ((unit >> 10) << ((unit & (1 << 9)) >> 6)) as usize
    }

    fn longest_match(&self, text: &[u8]) -> Option<(usize, &[u8])> {
        let mut position = Self::offset(self.units[0]);
        let mut longest = None;
        for (i, &byte) in text.iter().enumerate() {
            position ^= usize::from(byte);
            let unit = self.units[position];
            if unit & ((1 << 31) | 0xFF) != u32::from(byte) {
                break;
            }
            position ^= Self::offset(unit);
            if (unit >> 8) & 1 == 1 {
                longest = Some((i + 1, (self.units[position] & 0x7FFF_FFFF) as usize));
            }
        }
        longest.map(|(len, start)| {
            let tail = &self.replacements[start..];
            let end = tail.iter().position(|&b| b == 0).expect("NUL-terminated");
            (len, &tail[..end])
        })
    }
}

struct Normalizer {
    rules: Option<CharsMap>,
    add_dummy_prefix: bool,
    remove_extra_whitespaces: bool,
    escape_whitespaces: bool,
}

struct Normalized {
    text: Vec<u8>,
    to_original: Vec<usize>,
}

impl Normalizer {
    fn parse(bytes: &[u8]) -> Result<Self, VocabError> {
        let mut spec = Self {
            rules: None,
            add_dummy_prefix: true,
            remove_extra_whitespaces: true,
            escape_whitespaces: true,
        };
        for field in wire::Fields(bytes) {
            match field? {
                (2, value) => {
                    let blob = value.bytes("normalization rules")?;
                    spec.rules = (!blob.is_empty())
                        .then(|| CharsMap::parse(blob))
                        .transpose()?;
                }
                (3, value) => spec.add_dummy_prefix = value.varint("dummy prefix")? != 0,
                (4, value) => {
                    spec.remove_extra_whitespaces = value.varint("whitespace removal")? != 0;
                }
                (5, value) => spec.escape_whitespaces = value.varint("whitespace escape")? != 0,
                _ => {}
            }
        }
        Ok(spec)
    }

    fn prefix<'a>(&'a self, user_defined: &ByteTrie, text: &'a str) -> (&'a [u8], usize) {
        let bytes = text.as_bytes();
        if let Some((len, _)) = user_defined.prefixes(bytes).last() {
            return (&bytes[..len], len);
        }
        if let Some((len, replacement)) = self.rules.as_ref().and_then(|r| r.longest_match(bytes)) {
            return (replacement, len);
        }
        let len = text.chars().next().map_or(0, char::len_utf8);
        (&bytes[..len], len)
    }

    fn normalize(&self, user_defined: &ByteTrie, input: &str) -> Normalized {
        let mut out = Normalized {
            text: Vec::with_capacity(input.len() * 3 / 2 + 3),
            to_original: Vec::with_capacity(input.len() * 3 / 2 + 4),
        };
        let mut consumed = 0;
        if self.remove_extra_whitespaces {
            while consumed < input.len() {
                let (piece, len) = self.prefix(user_defined, &input[consumed..]);
                if piece != b" " {
                    break;
                }
                consumed += len;
            }
        }
        if consumed == input.len() {
            return out;
        }

        let space: &[u8] = if self.escape_whitespaces {
            SPACE_SYMBOL.as_bytes()
        } else {
            b" "
        };
        let push = |out: &mut Normalized, bytes: &[u8], at: usize| {
            out.text.extend_from_slice(bytes);
            out.to_original.resize(out.text.len(), at);
        };
        if self.add_dummy_prefix {
            push(&mut out, space, consumed);
        }
        let mut previous_is_space = self.remove_extra_whitespaces;
        while consumed < input.len() {
            let (mut piece, len) = self.prefix(user_defined, &input[consumed..]);
            if previous_is_space {
                piece = piece.trim_prefix_spaces();
            }
            if !piece.is_empty() {
                for &byte in piece {
                    if byte == b' ' {
                        push(&mut out, space, consumed);
                    } else {
                        push(&mut out, &[byte], consumed);
                    }
                }
                previous_is_space = piece.ends_with(b" ");
            }
            consumed += len;
            if !self.remove_extra_whitespaces {
                previous_is_space = false;
            }
        }
        if self.remove_extra_whitespaces {
            while out.text.ends_with(space) {
                let len = out.text.len() - space.len();
                consumed = out.to_original[len];
                out.text.truncate(len);
                out.to_original.truncate(len);
            }
        }
        out.to_original.push(consumed);
        out
    }
}

trait TrimSpaces {
    fn trim_prefix_spaces(&self) -> &Self;
}

impl TrimSpaces for [u8] {
    fn trim_prefix_spaces(&self) -> &Self {
        let spaces = self.iter().take_while(|&&b| b == b' ').count();
        &self[spaces..]
    }
}

pub struct Vocabulary {
    pieces: Vec<Piece>,
    pieces_trie: ByteTrie,
    user_defined: ByteTrie,
    normalizer: Normalizer,
    bytes: Option<Box<[TokenId; 256]>>,
    unknown: TokenId,
    unknown_surface: String,
    unknown_score: f32,
    max_score: f32,
    eos: TokenId,
}

impl Vocabulary {
    pub fn parse(serialized: &[u8]) -> Result<Self, VocabError> {
        let mut pieces = Vec::new();
        let mut trainer: &[u8] = &[];
        let mut normalizer: &[u8] = &[];
        for field in wire::Fields(serialized) {
            match field? {
                (1, value) => pieces.push(Piece::parse(value.bytes("piece")?)?),
                (2, value) => trainer = value.bytes("trainer spec")?,
                (3, value) => normalizer = value.bytes("normalizer spec")?,
                (5, value) if !value.bytes("denormalizer spec")?.is_empty() => {
                    return Err(VocabError::Unsupported("denormalizer"));
                }
                _ => {}
            }
        }
        let trainer = TrainerSpec::parse(trainer)?;
        let normalizer = Normalizer::parse(normalizer)?;

        let entries = |keep: fn(PieceKind) -> bool| {
            (0u32..)
                .zip(&pieces)
                .filter(move |(_, piece)| keep(piece.kind))
                .map(|(id, piece)| (piece.text.as_bytes(), TokenId(id)))
                .collect::<Vec<_>>()
        };
        let pieces_trie = ByteTrie::new(entries(|kind| {
            matches!(
                kind,
                PieceKind::Normal | PieceKind::UserDefined | PieceKind::Unused
            )
        }))?;
        let user_defined = ByteTrie::new(entries(|kind| kind == PieceKind::UserDefined))?;
        let find = |matches: &dyn Fn(&Piece) -> bool| {
            (0u32..)
                .zip(&pieces)
                .find(|(_, piece)| matches(piece))
                .map(|(id, _)| TokenId(id))
        };
        let control = |name: &str| find(&|p| p.kind == PieceKind::Control && p.text == name);
        let bytes = trainer
            .byte_fallback
            .then(|| {
                let ids: Option<Vec<TokenId>> = (0..=255)
                    .map(|byte| find(&|p| p.kind == PieceKind::Byte(byte)))
                    .collect();
                ids.and_then(|ids| ids.try_into().ok())
                    .map(Box::new)
                    .ok_or(VocabError::Missing("complete set of byte pieces"))
            })
            .transpose()?;

        let scores = || {
            pieces
                .iter()
                .filter(|piece| piece.kind == PieceKind::Normal)
                .map(|piece| piece.score)
        };
        Ok(Self {
            unknown: find(&|p| p.kind == PieceKind::Unknown)
                .ok_or(VocabError::Missing("unknown piece"))?,
            eos: control(&trainer.eos_piece).ok_or(VocabError::Missing("end-of-sentence piece"))?,
            unknown_score: scores().fold(f32::MAX, f32::min) - UNKNOWN_PENALTY,
            // sentencepiece seeds the maximum with the smallest positive float.
            max_score: scores().fold(f32::MIN_POSITIVE, f32::max),
            unknown_surface: trainer.unknown_surface,
            pieces_trie,
            user_defined,
            normalizer,
            bytes,
            pieces,
        })
    }

    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    pub fn ids(&self) -> impl Iterator<Item = TokenId> + use<> {
        (0..self.pieces.len() as u32).map(TokenId)
    }

    pub fn eos(&self) -> TokenId {
        self.eos
    }

    pub fn starts_word(&self, id: TokenId) -> bool {
        self.pieces[id.index()].text.starts_with(SPACE_SYMBOL)
    }

    pub fn is_digits(&self, id: TokenId) -> bool {
        let text = &self.pieces[id.index()].text;
        let digits = text.strip_prefix(SPACE_SYMBOL).unwrap_or(text);
        !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
    }

    /// A word ends where the next one starts, or at a piece opening with ASCII
    /// punctuation, which attaches to the previous word without a space.
    pub fn ends_word(&self, id: TokenId) -> bool {
        let first = self.pieces[id.index()].text.as_bytes()[0];
        self.starts_word(id) || !(first >= 0x80 || first.is_ascii_alphanumeric())
    }

    pub fn encode(&self, text: &str) -> Vec<Token> {
        let normalized = self.normalizer.normalize(&self.user_defined, text);
        let mut tokens: Vec<Token> = Vec::new();
        let mut previous_unknown = false;
        for (id, piece) in self.best_segmentation(&normalized.text) {
            let begin = normalized.to_original[piece.start];
            let end = normalized.to_original[piece.end];
            let unknown = id == self.unknown;
            match &self.bytes {
                Some(byte_ids) if unknown => {
                    let last = piece.end - 1;
                    tokens.extend(piece.map(|i| Token {
                        id: byte_ids[usize::from(normalized.text[i])],
                        range: begin..if i == last { end } else { begin },
                    }));
                }
                _ if unknown && previous_unknown => {
                    tokens.last_mut().expect("follows an unknown").range.end = end;
                }
                _ => tokens.push(Token {
                    id,
                    range: begin..end,
                }),
            }
            previous_unknown = unknown;
        }
        tokens
    }

    fn best_segmentation(&self, text: &[u8]) -> Vec<(TokenId, Range<usize>)> {
        #[derive(Clone, Copy)]
        struct Best {
            id: TokenId,
            start: usize,
            score: f32,
        }
        // Accumulated in f64 and stored as f32, exactly as sentencepiece does:
        // near-ties between segmentations depend on it.
        fn offer(slot: &mut Option<Best>, id: TokenId, start: usize, score: f64) {
            if slot.is_none_or(|best| score > f64::from(best.score)) {
                *slot = Some(Best {
                    id,
                    start,
                    score: score as f32,
                });
            }
        }

        let mut ending_at: Vec<Option<Best>> = vec![None; text.len() + 1];
        let mut start = 0;
        while start < text.len() {
            let char_len = utf8_len(text[start]).min(text.len() - start);
            let so_far = ending_at[start].map_or(0.0, |best| best.score);
            let mut has_single_char = false;
            for (len, id) in self.pieces_trie.prefixes(&text[start..]) {
                let piece = &self.pieces[id.index()];
                let score = match piece.kind {
                    PieceKind::Unused => continue,
                    PieceKind::UserDefined => f64::from(len as f32 * self.max_score) - 0.1,
                    _ => f64::from(piece.score),
                };
                offer(
                    &mut ending_at[start + len],
                    id,
                    start,
                    score + f64::from(so_far),
                );
                has_single_char |= len == char_len;
            }
            if !has_single_char {
                offer(
                    &mut ending_at[start + char_len],
                    self.unknown,
                    start,
                    f64::from(self.unknown_score + so_far),
                );
            }
            start += char_len;
        }

        let mut path = Vec::new();
        let mut end = text.len();
        while end > 0 {
            let best = ending_at[end].expect("every character boundary is reachable");
            path.push((best.id, best.start..end));
            end = best.start;
        }
        path.reverse();
        path
    }

    pub fn decode(&self, ids: &[TokenId]) -> Decoded {
        let mut text = String::new();
        let mut tokens = Vec::with_capacity(ids.len());
        let strips_first_space =
            self.normalizer.add_dummy_prefix || self.normalizer.remove_extra_whitespaces;
        let mut at_start = true;
        let mut saw_leading_space = false;
        let mut i = 0;
        while i < ids.len() {
            let run = self.byte_run(&ids[i..]);
            if !run.is_empty() {
                push_byte_run(&run, &mut text, &mut tokens);
                i += run.len();
                continue;
            }
            if saw_leading_space || !text.is_empty() {
                at_start = false;
            }
            saw_leading_space = false;
            let begin = text.len();
            let piece = &self.pieces[ids[i].index()];
            match piece.kind {
                PieceKind::Control => {}
                PieceKind::Unknown => text.push_str(&self.unknown_surface),
                _ => {
                    let mut surface = piece.text.as_str();
                    if at_start && strips_first_space {
                        if let Some(rest) = surface.strip_prefix(SPACE_SYMBOL) {
                            surface = rest;
                            saw_leading_space = !self.normalizer.remove_extra_whitespaces;
                        }
                    }
                    for (n, part) in surface.split(SPACE_SYMBOL).enumerate() {
                        if n > 0 {
                            text.push(' ');
                        }
                        text.push_str(part);
                    }
                }
            }
            tokens.push(begin..text.len());
            i += 1;
        }
        Decoded { text, tokens }
    }

    fn byte_run(&self, ids: &[TokenId]) -> Vec<u8> {
        ids.iter()
            .map_while(|id| match self.pieces[id.index()].kind {
                PieceKind::Byte(byte) => Some(byte),
                _ => None,
            })
            .collect()
    }
}

fn utf8_len(first: u8) -> usize {
    match first {
        0xF0.. => 4,
        0xE0.. => 3,
        0xC0.. => 2,
        _ => 1,
    }
}

fn push_byte_run(run: &[u8], text: &mut String, tokens: &mut Vec<Range<usize>>) {
    for chunk in run.utf8_chunks() {
        for c in chunk.valid().chars() {
            let begin = text.len();
            tokens.extend((1..c.len_utf8()).map(|_| begin..begin));
            text.push(c);
            tokens.push(begin..text.len());
        }
        for _ in chunk.invalid() {
            let begin = text.len();
            text.push_str(REPLACEMENT);
            tokens.push(begin..text.len());
        }
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    fn message(field: u8, body: &[u8]) -> Vec<u8> {
        let len = body.len();
        let mut out = vec![field << 3 | 2, (len & 0x7F) as u8 | 0x80, (len >> 7) as u8];
        out.extend_from_slice(body);
        out
    }

    fn piece(text: &str, score: f32, kind: u8) -> Vec<u8> {
        let mut body = message(1, text.as_bytes());
        body.push(2 << 3 | 5);
        body.extend_from_slice(&score.to_le_bytes());
        body.extend_from_slice(&[3 << 3, kind]);
        message(1, &body)
    }

    fn serialized(normal: &[&str]) -> Vec<u8> {
        let mut out = [piece("<unk>", 0.0, 2), piece("</s>", 0.0, 3)].concat();
        for (i, text) in normal.iter().enumerate() {
            out.extend(piece(text, -1.0 - i as f32, 1));
        }
        out
    }

    /// Ids 0 and 1 are the unknown and end-of-sentence pieces, `normal` follows
    /// from most to least likely.
    pub fn vocabulary(normal: &[&str]) -> Vocabulary {
        Vocabulary::parse(&serialized(normal)).unwrap()
    }

    fn encoded(vocabulary: &Vocabulary, text: &str) -> Vec<(u32, Range<usize>)> {
        vocabulary
            .encode(text)
            .into_iter()
            .map(|token| (token.id.0, token.range))
            .collect()
    }

    #[test]
    fn encode_picks_the_likeliest_segmentation() {
        let vocabulary = vocabulary(&["\u{2581}ab", "c", "\u{2581}a", "bc"]);
        assert_eq!(encoded(&vocabulary, "abc"), [(2, 0..2), (3, 2..3)]);
    }

    #[test]
    fn extra_spaces_keep_ranges_in_the_original_text() {
        let vocabulary = vocabulary(&["\u{2581}a", "\u{2581}b"]);
        assert_eq!(encoded(&vocabulary, "  a   b  "), [(2, 2..3), (3, 3..7)]);
        assert_eq!(encoded(&vocabulary, "   "), []);
        assert_eq!(encoded(&vocabulary, ""), []);
    }

    #[test]
    fn consecutive_unknown_characters_merge() {
        let vocabulary = vocabulary(&["\u{2581}a", "b"]);
        assert_eq!(
            encoded(&vocabulary, "a\u{e9}\u{e8}b"),
            [(2, 0..1), (0, 1..5), (3, 5..6)]
        );
    }

    fn with_bytes() -> Vocabulary {
        let mut bytes = serialized(&["\u{2581}a"]);
        for byte in 0..=255u8 {
            bytes.extend(piece(&format!("<0x{byte:02X}>"), 0.0, 6));
        }
        bytes.extend(message(2, &[0x98, 0x02, 1]));
        Vocabulary::parse(&bytes).unwrap()
    }

    #[test]
    fn unknown_characters_fall_back_to_bytes_and_back() {
        let vocabulary = with_bytes();
        let tokens = vocabulary.encode("a\u{20ac}");
        let ids: Vec<TokenId> = tokens.iter().map(|token| token.id).collect();
        assert_eq!(ids, [2, 3 + 0xE2, 3 + 0x82, 3 + 0xAC].map(TokenId));
        assert_eq!(tokens[3].range, 1..4);

        let decoded = vocabulary.decode(&ids);
        assert_eq!(decoded.text, "a\u{20ac}");
        assert_eq!(decoded.tokens, [0..1, 1..1, 1..1, 1..4]);
    }

    #[test]
    fn incomplete_byte_sequences_decode_to_replacements() {
        let vocabulary = with_bytes();
        let decoded = vocabulary.decode(&[2, 3 + 0xE2, 3 + 0x82].map(TokenId));
        assert_eq!(decoded.text, "a\u{fffd}\u{fffd}");
        assert_eq!(decoded.tokens, [0..1, 1..4, 4..7]);
    }

    #[test]
    fn every_truncation_is_an_error_or_a_smaller_vocabulary() {
        let bytes = serialized(&["\u{2581}a", "b"]);
        for len in 0..bytes.len() {
            if let Ok(vocabulary) = Vocabulary::parse(&bytes[..len]) {
                assert!(vocabulary.len() < 4, "{len}");
            }
        }
    }

    #[test]
    fn unsupported_models_are_rejected() {
        let mut bytes = serialized(&["a"]);
        bytes.extend(message(2, &[3 << 3, 2]));
        assert!(matches!(
            Vocabulary::parse(&bytes),
            Err(VocabError::Unsupported(_))
        ));
    }
}
