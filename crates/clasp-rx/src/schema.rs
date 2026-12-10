//! Tensor schema definitions and load-time verification for TensorRT neural receiver engines.

use core::fmt;
use zeph_iq::{OfdmGridShape, SampleDtype};

/// TensorRT tensor element data type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TensorDtype {
    /// 32-bit floating-point (`kFLOAT`).
    F32,
    /// 16-bit half-precision floating-point (`kHALF`).
    F16,
    /// 8-bit signed integer (`kINT8`).
    Int8,
    /// Unsupported or unrecognized TensorRT data type.
    Unknown(u8),
}

impl From<SampleDtype> for TensorDtype {
    fn from(dt: SampleDtype) -> Self {
        match dt {
            SampleDtype::F32 => Self::F32,
            SampleDtype::F16 => Self::F16,
        }
    }
}

impl TensorDtype {
    pub(crate) const fn from_raw(tag: u8) -> Self {
        match tag {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Int8,
            other => Self::Unknown(other),
        }
    }

    pub(crate) const fn to_raw(self) -> u8 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Int8 => 2,
            Self::Unknown(v) => v,
        }
    }
}

/// Concrete tensor metadata reported by a deserialized TensorRT engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorDescriptor {
    /// Tensor name inside the ONNX / TensorRT network.
    pub name: String,
    /// Dimensions (negative entries denote dynamic dimensions).
    pub dims: Vec<i64>,
    /// Tensor element data type.
    pub dtype: TensorDtype,
    /// `true` for network input, `false` for network output.
    pub is_input: bool,
}

/// Expected I/O contract for a Sionna 5G NR PUSCH neural receiver engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineSchema {
    /// Input I/Q tensor binding name (default: `"iq_grid"`).
    pub iq_tensor_name: String,
    /// Output LLR tensor binding name (default: `"llrs"`).
    pub llr_tensor_name: String,
    /// Expected OFDM resource grid geometry.
    pub shape: OfdmGridShape,
    /// Expected element data type for I/O tensors.
    pub dtype: TensorDtype,
}

impl EngineSchema {
    /// Standard Sionna PUSCH neural receiver schema (`iq_grid` -> `llrs`).
    #[must_use]
    pub fn for_pusch(shape: OfdmGridShape, dtype: TensorDtype) -> Self {
        Self {
            iq_tensor_name: "iq_grid".to_string(),
            llr_tensor_name: "llrs".to_string(),
            shape,
            dtype,
        }
    }

    /// Expected input tensor shape `[B, 2*N_rx, N_sym, N_sc]`.
    #[must_use]
    pub fn expected_iq_dims(&self) -> [i64; 4] {
        self.shape.iq_dims().map(|d| d as i64)
    }

    /// Expected output tensor shape `[B, N_sym, N_sc, bits_per_sym]`.
    #[must_use]
    pub fn expected_llr_dims(&self) -> [i64; 4] {
        self.shape.llr_dims().map(|d| d as i64)
    }

    /// Verify that a reported tensor matches expected direction, dtype, and dimensions.
    ///
    /// Dynamic batch dimension (`dims[0] == -1`) is accepted if all spatial dimensions match.
    pub fn validate_tensor(
        &self,
        actual: &TensorDescriptor,
        expected_dims: &[i64],
        expected_is_input: bool,
    ) -> Result<(), SchemaError> {
        if actual.is_input != expected_is_input {
            return Err(SchemaError::DirectionMismatch {
                tensor: actual.name.clone(),
                expected_input: expected_is_input,
                actual_input: actual.is_input,
            });
        }
        if actual.dtype != self.dtype {
            return Err(SchemaError::DtypeMismatch {
                tensor: actual.name.clone(),
                expected: self.dtype,
                actual: actual.dtype,
            });
        }
        if actual.dims.len() != expected_dims.len() {
            return Err(SchemaError::ShapeMismatch {
                tensor: actual.name.clone(),
                expected: expected_dims.to_vec(),
                actual: actual.dims.clone(),
            });
        }
        for (axis, (&exp, &act)) in expected_dims.iter().zip(actual.dims.iter()).enumerate() {
            let dynamic_batch_ok = axis == 0 && act == -1;
            if !dynamic_batch_ok && exp != act {
                return Err(SchemaError::ShapeMismatch {
                    tensor: actual.name.clone(),
                    expected: expected_dims.to_vec(),
                    actual: actual.dims.clone(),
                });
            }
        }
        Ok(())
    }
}

/// Strict load-time or enqueue-time validation error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SchemaError {
    /// Required tensor binding is missing from the engine.
    MissingTensor {
        /// Missing tensor name.
        tensor: String,
    },
    /// Tensor direction (input vs output) does not match expectation.
    DirectionMismatch {
        /// Tensor name.
        tensor: String,
        /// Expected direction.
        expected_input: bool,
        /// Actual direction reported by TensorRT.
        actual_input: bool,
    },
    /// Tensor element data type does not match expectation.
    DtypeMismatch {
        /// Tensor name.
        tensor: String,
        /// Expected dtype.
        expected: TensorDtype,
        /// Actual dtype.
        actual: TensorDtype,
    },
    /// Tensor rank or dimension sizes do not match expectation.
    ShapeMismatch {
        /// Tensor name.
        tensor: String,
        /// Expected dimensions.
        expected: Vec<i64>,
        /// Actual dimensions.
        actual: Vec<i64>,
    },
}

impl fmt::Display for SchemaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingTensor { tensor } => write!(f, "missing TensorRT tensor '{tensor}'"),
            Self::DirectionMismatch {
                tensor,
                expected_input,
                actual_input,
            } => write!(
                f,
                "tensor '{tensor}' direction mismatch: expected is_input={expected_input}, got {actual_input}"
            ),
            Self::DtypeMismatch {
                tensor,
                expected,
                actual,
            } => write!(
                f,
                "tensor '{tensor}' dtype mismatch: expected {expected:?}, got {actual:?}"
            ),
            Self::ShapeMismatch {
                tensor,
                expected,
                actual,
            } => write!(
                f,
                "tensor '{tensor}' shape mismatch: expected {expected:?}, got {actual:?}"
            ),
        }
    }
}

impl std::error::Error for SchemaError {}
