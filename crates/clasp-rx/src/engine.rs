//! Safe RAII TensorRT engine and execution context bindings.

use core::fmt;
use core::marker::PhantomData;
use std::ffi::CString;
use std::fs;
use std::path::Path;

use zeph_iq::{CudaStream, InFlightSlot, OfdmGridShape};

use crate::ffi::{RawTrtContext, RawTrtEngine, TrtFfiError};
use crate::schema::{EngineSchema, SchemaError, TensorDescriptor, TensorDtype};

/// Unified error type for `clasp-rx`.
#[derive(Debug)]
pub enum ClaspError {
    /// Filesystem I/O failure while reading a serialized `.engine` file.
    Io(std::io::Error),
    /// Low-level TensorRT FFI error.
    Ffi(TrtFfiError),
    /// Load-time or enqueue-time tensor shape/dtype/direction mismatch.
    Schema(SchemaError),
    /// Slot grid geometry did not match the loaded engine schema.
    SlotShapeMismatch {
        /// Shape required by the engine.
        expected: OfdmGridShape,
        /// Shape carried by the incoming slot.
        actual: OfdmGridShape,
    },
    /// Invalid tensor binding name (contains interior NUL byte).
    InvalidTensorName(String),
}

impl fmt::Display for ClaspError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error loading TensorRT engine: {e}"),
            Self::Ffi(e) => write!(f, "{e}"),
            Self::Schema(e) => write!(f, "TensorRT schema validation failed: {e}"),
            Self::SlotShapeMismatch { expected, actual } => {
                write!(f, "slot shape mismatch: engine expects {expected:?}, got {actual:?}")
            }
            Self::InvalidTensorName(name) => write!(f, "invalid tensor name '{name}'"),
        }
    }
}

impl std::error::Error for ClaspError {}

impl From<std::io::Error> for ClaspError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<TrtFfiError> for ClaspError {
    fn from(e: TrtFfiError) -> Self {
        Self::Ffi(e)
    }
}

impl From<SchemaError> for ClaspError {
    fn from(e: SchemaError) -> Self {
        Self::Schema(e)
    }
}

/// Build a valid serialized mock TensorRT plan buffer for unit tests and CPU-only runs.
///
/// Encodes `shape` and `dtype` in a 56-byte binary header verified at load time by
/// [`NeuralRxEngine::from_plan_bytes`].
#[must_use]
pub fn build_mock_plan(shape: OfdmGridShape, dtype: TensorDtype) -> Vec<u8> {
    let mut buf = Vec::with_capacity(56);
    buf.extend_from_slice(b"BPHY_MOCK_TRT01\0");
    buf.extend_from_slice(&(shape.batch_size as u64).to_le_bytes());
    buf.extend_from_slice(&(shape.num_rx_ant as u64).to_le_bytes());
    buf.extend_from_slice(&(shape.num_ofdm_symbols as u64).to_le_bytes());
    buf.extend_from_slice(&(shape.num_subcarriers as u64).to_le_bytes());
    buf.extend_from_slice(&(shape.bits_per_symbol as u32).to_le_bytes());
    buf.push(dtype.to_raw());
    buf.extend_from_slice(&[0u8; 3]);
    buf
}

/// RAII wrapper around a deserialized TensorRT `ICudaEngine` with verified I/O schema.
pub struct NeuralRxEngine {
    raw: RawTrtEngine,
    schema: EngineSchema,
    iq_name_c: CString,
    llr_name_c: CString,
    iq_desc: TensorDescriptor,
    llr_desc: TensorDescriptor,
}

impl NeuralRxEngine {
    /// Load and validate a serialized TensorRT `.engine` file from disk.
    pub fn from_plan_file(
        path: impl AsRef<Path>,
        schema: EngineSchema,
    ) -> Result<Self, ClaspError> {
        let bytes = fs::read(path)?;
        Self::from_plan_bytes(&bytes, schema)
    }

    /// Deserialize a TensorRT engine from raw plan bytes and strictly validate both
    /// input (`iq_grid`) and output (`llrs`) tensor names, shapes, ranks, directions,
    /// and dtypes against `schema`.
    pub fn from_plan_bytes(plan_bytes: &[u8], schema: EngineSchema) -> Result<Self, ClaspError> {
        let iq_name_c = CString::new(schema.iq_tensor_name.as_str())
            .map_err(|_| ClaspError::InvalidTensorName(schema.iq_tensor_name.clone()))?;
        let llr_name_c = CString::new(schema.llr_tensor_name.as_str())
            .map_err(|_| ClaspError::InvalidTensorName(schema.llr_tensor_name.clone()))?;

        let raw = RawTrtEngine::deserialize(plan_bytes)?;

        let iq_desc = raw
            .get_tensor_info(&schema.iq_tensor_name)
            .map_err(|_| SchemaError::MissingTensor {
                tensor: schema.iq_tensor_name.clone(),
            })?;
        schema.validate_tensor(&iq_desc, &schema.expected_iq_dims(), true)?;

        let llr_desc = raw
            .get_tensor_info(&schema.llr_tensor_name)
            .map_err(|_| SchemaError::MissingTensor {
                tensor: schema.llr_tensor_name.clone(),
            })?;
        schema.validate_tensor(&llr_desc, &schema.expected_llr_dims(), false)?;

        Ok(Self {
            raw,
            schema,
            iq_name_c,
            llr_name_c,
            iq_desc,
            llr_desc,
        })
    }

    /// Verified engine schema.
    #[must_use]
    pub fn schema(&self) -> &EngineSchema {
        &self.schema
    }

    /// Verified OFDM resource grid geometry.
    #[must_use]
    pub const fn shape(&self) -> OfdmGridShape {
        self.schema.shape
    }

    /// Input tensor descriptor reported by TensorRT.
    #[must_use]
    pub fn iq_descriptor(&self) -> &TensorDescriptor {
        &self.iq_desc
    }

    /// Output tensor descriptor reported by TensorRT.
    #[must_use]
    pub fn llr_descriptor(&self) -> &TensorDescriptor {
        &self.llr_desc
    }

    /// Create an independent per-stream [`ExecutionContext`] borrowing this engine.
    ///
    /// Rust's lifetime `'engine` statically prevents dropping [`NeuralRxEngine`] while
    /// any [`ExecutionContext`] is still alive.
    pub fn create_context(&self) -> Result<ExecutionContext<'_>, ClaspError> {
        let raw = self.raw.create_context()?;
        Ok(ExecutionContext {
            raw,
            engine: self,
            _not_sync: PhantomData,
        })
    }
}

/// Per-stream RAII wrapper around TensorRT `IExecutionContext`.
///
/// Borrows `&'engine NeuralRxEngine` so the underlying `ICudaEngine` cannot be freed
/// while execution contexts exist.
pub struct ExecutionContext<'engine> {
    raw: RawTrtContext,
    engine: &'engine NeuralRxEngine,
    _not_sync: PhantomData<core::cell::Cell<()>>,
}

impl<'engine> ExecutionContext<'engine> {
    /// Select an active TensorRT optimization profile asynchronously on `stream`.
    pub fn set_optimization_profile(
        &mut self,
        profile_index: i32,
        stream: &CudaStream,
    ) -> Result<(), ClaspError> {
        self.raw
            .set_optimization_profile(profile_index, stream.raw_handle_addr())?;
        Ok(())
    }

    /// Bind `slot`'s GPU device I/Q and LLR slices directly to TensorRT I/O addresses
    /// (zero intermediate copies) and enqueue asynchronous `enqueueV3` inference on `stream`.
    ///
    /// If the loaded engine declares a dynamic batch axis (`dims[0] == -1`), automatically
    /// calls `setInputShape` with the slot's concrete dimensions before `enqueueV3`.
    pub fn enqueue_slot(
        &mut self,
        slot: &mut InFlightSlot<'_>,
        stream: &CudaStream,
    ) -> Result<(), ClaspError> {
        if slot.shape() != self.engine.shape() {
            return Err(ClaspError::SlotShapeMismatch {
                expected: self.engine.shape(),
                actual: slot.shape(),
            });
        }
        let actual_dtype = TensorDtype::from(slot.dtype());
        if actual_dtype != self.engine.schema().dtype {
            return Err(ClaspError::Schema(SchemaError::DtypeMismatch {
                tensor: self.engine.schema().iq_tensor_name.clone(),
                expected: self.engine.schema().dtype,
                actual: actual_dtype,
            }));
        }
        if self
            .engine
            .iq_descriptor()
            .dims
            .iter()
            .any(|&d| d < 0)
        {
            let concrete_dims = slot.shape().iq_dims().map(|d| d as i64);
            self.raw
                .set_input_shape(&self.engine.iq_name_c, &concrete_dims)?;
        }
        let bindings = slot.device_bindings();
        self.raw.enqueue_v3(
            &self.engine.iq_name_c,
            bindings.iq_device_addr(),
            bindings.iq_len(),
            &self.engine.llr_name_c,
            bindings.llr_device_addr(),
            bindings.llr_len(),
            stream.raw_handle_addr(),
        )?;
        Ok(())
    }

    /// Enqueue a dynamic-batch / variable-PRB slot (`active_shape`) whose footprint fits
    /// within the pre-allocated `slot` backing buffer, invoking `setInputShape` before `enqueueV3`.
    pub fn enqueue_slot_dynamic(
        &mut self,
        slot: &mut InFlightSlot<'_>,
        active_shape: OfdmGridShape,
        stream: &CudaStream,
    ) -> Result<(), ClaspError> {
        let actual_dtype = TensorDtype::from(slot.dtype());
        if actual_dtype != self.engine.schema().dtype {
            return Err(ClaspError::Schema(SchemaError::DtypeMismatch {
                tensor: self.engine.schema().iq_tensor_name.clone(),
                expected: self.engine.schema().dtype,
                actual: actual_dtype,
            }));
        }
        let bindings = slot.device_bindings();
        if active_shape.iq_len() > bindings.iq_len() || active_shape.llr_len() > bindings.llr_len() {
            return Err(ClaspError::SlotShapeMismatch {
                expected: slot.shape(),
                actual: active_shape,
            });
        }
        let concrete_dims = active_shape.iq_dims().map(|d| d as i64);
        self.raw
            .set_input_shape(&self.engine.iq_name_c, &concrete_dims)?;
        self.raw.enqueue_v3(
            &self.engine.iq_name_c,
            bindings.iq_device_addr(),
            active_shape.iq_len(),
            &self.engine.llr_name_c,
            bindings.llr_device_addr(),
            active_shape.llr_len(),
            stream.raw_handle_addr(),
        )?;
        Ok(())
    }
}
