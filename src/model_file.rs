use std::collections::HashMap;
use std::fmt;
use std::ops::Range;
use std::sync::Arc;

use memmap2::Mmap;

use crate::gemm::Weights;

const VERSION: u64 = 1;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelError {
    Truncated,
    Version(u64),
    TensorType(u64),
    InvalidName,
    Missing(String),
    WrongShape(String),
    WrongType(String),
    Architecture(&'static str),
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => write!(f, "model file is truncated"),
            Self::Version(v) => write!(f, "model file is v{v}, expected v{VERSION}"),
            Self::TensorType(t) => write!(f, "model file contains an unsupported tensor type {t}"),
            Self::InvalidName => write!(f, "model file contains an invalid tensor name"),
            Self::Missing(name) => write!(f, "model file has no tensor {name}"),
            Self::WrongShape(name) => write!(f, "model tensor {name} has an unexpected shape"),
            Self::WrongType(name) => write!(f, "model tensor {name} has an unexpected type"),
            Self::Architecture(what) => write!(f, "unsupported model architecture: {what}"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TensorType {
    Int8,
    Intgemm8,
    Float32,
}

impl TensorType {
    fn parse(raw: u64) -> Result<Self, ModelError> {
        match raw {
            0x0101 => Ok(Self::Int8),
            0x4101 => Ok(Self::Intgemm8),
            0x0404 => Ok(Self::Float32),
            _ => Err(ModelError::TensorType(raw)),
        }
    }

    fn byte_len(self, elements: usize) -> Option<usize> {
        match self {
            Self::Int8 => Some(elements),
            Self::Intgemm8 => elements.checked_add(size_of::<f32>()),
            Self::Float32 => elements.checked_mul(size_of::<f32>()),
        }
    }
}

struct Tensor {
    kind: TensorType,
    shape: Vec<usize>,
    elements: usize,
    bytes: Range<usize>,
}

pub struct QuantizedMatrix {
    pub weights: Weights,
    pub scale: f32,
}

pub struct ModelFile {
    file: Arc<Mmap>,
    tensors: HashMap<String, Tensor>,
}

struct Reader<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> Reader<'a> {
    fn range(&mut self, len: u64) -> Result<Range<usize>, ModelError> {
        let end = usize::try_from(len)
            .ok()
            .and_then(|len| self.position.checked_add(len))
            .filter(|&end| end <= self.bytes.len())
            .ok_or(ModelError::Truncated)?;
        let range = self.position..end;
        self.position = end;
        Ok(range)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], ModelError> {
        let range = self.range(N as u64)?;
        Ok(self.bytes[range].try_into().expect("range has N bytes"))
    }

    fn u64(&mut self) -> Result<u64, ModelError> {
        self.array().map(u64::from_le_bytes)
    }
}

struct Header {
    name_len: u64,
    kind: TensorType,
    dimensions: u64,
    data_len: u64,
}

impl ModelFile {
    pub fn parse(file: Mmap) -> Result<Self, ModelError> {
        let mut reader = Reader {
            bytes: &file,
            position: 0,
        };
        let version = reader.u64()?;
        if version != VERSION {
            return Err(ModelError::Version(version));
        }
        let count = reader.u64()?;
        let headers = (0..count)
            .map(|_| {
                Ok(Header {
                    name_len: reader.u64()?,
                    kind: TensorType::parse(reader.u64()?)?,
                    dimensions: reader.u64()?,
                    data_len: reader.u64()?,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let names = headers
            .iter()
            .map(|header| {
                let range = reader.range(header.name_len)?;
                let name = file[range]
                    .strip_suffix(b"\0")
                    .ok_or(ModelError::InvalidName)?;
                String::from_utf8(name.to_vec()).map_err(|_| ModelError::InvalidName)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let shapes = headers
            .iter()
            .zip(&names)
            .map(|(header, name)| {
                (0..header.dimensions)
                    .map(|_| {
                        usize::try_from(i32::from_le_bytes(reader.array()?))
                            .map_err(|_| ModelError::WrongShape(name.clone()))
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<Vec<_>, _>>()?;
        let padding = reader.u64()?;
        reader.range(padding)?;

        let tensors = headers
            .iter()
            .zip(names)
            .zip(shapes)
            .map(|((header, name), shape)| {
                let bytes = reader.range(header.data_len)?;
                let elements = shape
                    .iter()
                    .try_fold(1usize, |product, &dim| product.checked_mul(dim))
                    .filter(|&n| {
                        header
                            .kind
                            .byte_len(n)
                            .is_some_and(|len| len <= bytes.len())
                    })
                    .ok_or_else(|| ModelError::WrongShape(name.clone()))?;
                Ok((
                    name,
                    Tensor {
                        kind: header.kind,
                        shape,
                        elements,
                        bytes,
                    },
                ))
            })
            .collect::<Result<HashMap<_, _>, _>>()?;
        Ok(Self {
            file: Arc::new(file),
            tensors,
        })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// The highest `N` among tensors named `<prefix>N_...`.
    pub fn highest_layer(&self, prefix: &str) -> usize {
        self.tensors
            .keys()
            .filter_map(|name| name.strip_prefix(prefix)?.split_once('_')?.0.parse().ok())
            .max()
            .unwrap_or(0)
    }

    fn tensor(&self, name: &str) -> Result<&Tensor, ModelError> {
        self.tensors
            .get(name)
            .ok_or_else(|| ModelError::Missing(name.to_string()))
    }

    fn float_at(&self, offset: usize) -> f32 {
        let bytes = &self.file[offset..offset + size_of::<f32>()];
        f32::from_le_bytes(bytes.try_into().expect("four bytes"))
    }

    pub fn floats(&self, name: &str, len: usize) -> Result<Vec<f32>, ModelError> {
        let tensor = self.tensor(name)?;
        if tensor.kind != TensorType::Float32 {
            return Err(ModelError::WrongType(name.to_string()));
        }
        if tensor.elements != len {
            return Err(ModelError::WrongShape(name.to_string()));
        }
        Ok(self.file[tensor.bytes.clone()]
            .chunks_exact(size_of::<f32>())
            .take(len)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("four-byte chunk")))
            .collect())
    }

    /// An activation multiplier, stored either as a float or quantized to one
    /// int8 followed by its own multiplier.
    pub fn multiplier(&self, name: &str) -> Result<f32, ModelError> {
        let tensor = self.tensor(name)?;
        if tensor.elements != 1 {
            return Err(ModelError::WrongShape(name.to_string()));
        }
        let start = tensor.bytes.start;
        let value = match tensor.kind {
            TensorType::Float32 => self.float_at(start),
            TensorType::Intgemm8 => {
                f32::from(self.file[start].cast_signed()) / self.float_at(start + 1)
            }
            TensorType::Int8 => return Err(ModelError::WrongType(name.to_string())),
        };
        if !(value.is_finite() && value > 0.0) {
            return Err(ModelError::WrongType(name.to_string()));
        }
        Ok(value)
    }

    fn quantized(&self, name: &str) -> Result<(&Tensor, [usize; 2], f32), ModelError> {
        let tensor = self.tensor(name)?;
        if tensor.kind != TensorType::Intgemm8 {
            return Err(ModelError::WrongType(name.to_string()));
        }
        let shape: [usize; 2] = tensor.shape[..]
            .try_into()
            .ok()
            .filter(|shape: &[usize; 2]| !shape.contains(&0))
            .ok_or_else(|| ModelError::WrongShape(name.to_string()))?;
        let scale = self.float_at(tensor.bytes.start + tensor.elements);
        if !(scale.is_finite() && scale > 0.0) {
            return Err(ModelError::WrongType(name.to_string()));
        }
        Ok((tensor, shape, scale))
    }

    /// Projection weights are stored transposed, so a tensor of shape
    /// `[width, cols]` already holds each output column contiguously.
    pub fn projection(&self, name: &str, width: usize) -> Result<QuantizedMatrix, ModelError> {
        let (tensor, [rows, cols], scale) = self.quantized(name)?;
        if rows != width {
            return Err(ModelError::WrongShape(name.to_string()));
        }
        Ok(QuantizedMatrix {
            weights: Weights::mapped(self.file.clone(), tensor.bytes.start, width, cols),
            scale,
        })
    }

    /// Embeddings are stored one token per row; each token becomes a column.
    pub fn embedding(&self, name: &str) -> Result<QuantizedMatrix, ModelError> {
        let (tensor, [tokens, width], scale) = self.quantized(name)?;
        Ok(QuantizedMatrix {
            weights: Weights::mapped(self.file.clone(), tensor.bytes.start, width, tokens),
            scale,
        })
    }
}
