use std::fmt;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use memmap2::Mmap;

use crate::ModelArch;
use crate::decode::{self, Hypothesis, Mode};
use crate::layers::Scratch;
use crate::model_file::{ModelError, ModelFile};
use crate::shortlist::{Shortlist, ShortlistError};
use crate::spm::{TokenId, VocabError, Vocabulary};
use crate::transformer::Transformer;

#[derive(Debug)]
pub enum LoadError {
    Io(PathBuf, std::io::Error),
    Model(ModelError),
    Vocabulary(PathBuf, VocabError),
    Shortlist(ShortlistError),
    VocabularySize { model: usize, vocabulary: usize },
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(path, error) => write!(f, "{}: {error}", path.display()),
            Self::Model(error) => write!(f, "{error}"),
            Self::Vocabulary(path, error) => write!(f, "{}: {error}", path.display()),
            Self::Shortlist(error) => write!(f, "{error}"),
            Self::VocabularySize { model, vocabulary } => write!(
                f,
                "vocabulary has {vocabulary} pieces but the model embeds {model}"
            ),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ModelId(u64);

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

pub struct Model {
    id: ModelId,
    transformer: Transformer,
    source: Arc<Vocabulary>,
    target: Arc<Vocabulary>,
    shortlist: Option<Shortlist>,
}

pub struct ModelPaths<'a> {
    pub model: &'a Path,
    pub source_vocabulary: &'a Path,
    pub target_vocabulary: Option<&'a Path>,
    pub shortlist: Option<&'a Path>,
}

/// One sentence to translate. Sentences of the same request share `context`,
/// whose words select the target candidates for all of them.
#[derive(Clone)]
pub struct Segment {
    pub context: Arc<Vec<Vec<TokenId>>>,
    pub index: usize,
    pub mode: Arc<Mode>,
}

impl Segment {
    pub fn tokens(&self) -> &[TokenId] {
        &self.context[self.index]
    }
}

fn load_vocabulary(path: &Path) -> Result<Vocabulary, LoadError> {
    let bytes = std::fs::read(path).map_err(|e| LoadError::Io(path.to_path_buf(), e))?;
    Vocabulary::parse(&bytes).map_err(|e| LoadError::Vocabulary(path.to_path_buf(), e))
}

fn map(path: &Path) -> Result<Mmap, LoadError> {
    File::open(path)
        .and_then(|file| unsafe { Mmap::map(&file) })
        .map_err(|e| LoadError::Io(path.to_path_buf(), e))
}

impl Model {
    pub fn load(paths: &ModelPaths<'_>, arch: ModelArch) -> Result<Self, LoadError> {
        let file = ModelFile::parse(map(paths.model)?).map_err(LoadError::Model)?;
        let transformer = Transformer::load(&file, arch).map_err(LoadError::Model)?;
        let source = Arc::new(load_vocabulary(paths.source_vocabulary)?);
        let target = match paths.target_vocabulary {
            Some(path) => Arc::new(load_vocabulary(path)?),
            None => source.clone(),
        };
        for (model, vocabulary) in [
            (transformer.source_vocabulary_size(), source.len()),
            (transformer.target_vocabulary_size(), target.len()),
        ] {
            if vocabulary > model {
                return Err(LoadError::VocabularySize { model, vocabulary });
            }
        }
        let shortlist = paths
            .shortlist
            .map(|path| {
                Shortlist::parse(&map(path)?, &source, &target).map_err(LoadError::Shortlist)
            })
            .transpose()?;
        Ok(Self {
            id: ModelId(NEXT_ID.fetch_add(1, Ordering::Relaxed)),
            transformer,
            source,
            target,
            shortlist,
        })
    }

    pub fn id(&self) -> ModelId {
        self.id
    }

    pub fn source(&self) -> &Vocabulary {
        &self.source
    }

    pub fn target(&self) -> &Vocabulary {
        &self.target
    }

    pub fn translate(&self, segments: &[&Segment], scratch: &mut Scratch) -> Vec<Hypothesis> {
        let mut candidates: Vec<Option<Arc<[TokenId]>>> = Vec::with_capacity(segments.len());
        for (i, segment) in segments.iter().enumerate() {
            let shared = segments[..i]
                .iter()
                .position(|other| Arc::ptr_eq(&other.context, &segment.context));
            candidates.push(match (shared, &self.shortlist) {
                (Some(j), _) => candidates[j].clone(),
                (None, Some(shortlist)) => {
                    Some(shortlist.candidates(&segment.context.concat()).into())
                }
                (None, None) => None,
            });
        }
        let sentences: Vec<decode::Sentence<'_>> = segments
            .iter()
            .zip(candidates)
            .map(|(segment, candidates)| decode::Sentence {
                tokens: segment.tokens(),
                candidates,
                mode: &segment.mode,
            })
            .collect();
        decode::translate(&self.transformer, &self.target, &sentences, scratch)
    }
}
