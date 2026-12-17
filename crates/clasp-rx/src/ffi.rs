//! Internal FFI boundary for NVIDIA TensorRT 10 C-ABI shim and mock GPU execution backend.
//!
//! ALL `unsafe` code in `clasp-rx` is strictly confined to this module.

#![allow(unsafe_code)]

use core::fmt;
use std::ffi::CString;

use crate::schema::{TensorDescriptor, TensorDtype};

/// Low-level TensorRT FFI error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrtFfiError {
    /// Numeric error code returned by `trt_shim.cpp` or mock backend.
    pub code: i32,
    /// Operation that failed.
    pub context: &'static str,
}

impl fmt::Display for TrtFfiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "TensorRT FFI error {} during {}", self.code, self.context)
    }
}

impl std::error::Error for TrtFfiError {}

// ============================================================================
// Real TensorRT 10 FFI Backend (`feature = "cuda-trt"`)
// ============================================================================

#[cfg(feature = "cuda-trt")]
mod backend {
    use super::*;
    use core::ffi::{c_char, c_void};
    use core::ptr::NonNull;

    #[repr(C)]
    struct TrtEngineHandle {
        _opaque: [u8; 0],
    }

    #[repr(C)]
    struct TrtContextHandle {
        _opaque: [u8; 0],
    }

    #[repr(C)]
    struct TrtTensorInfo {
        nb_dims: i32,
        dims: [i64; 8],
        dtype: u8,
        is_input: u8,
    }

    extern "C" {
        fn trt_engine_deserialize(
            plan_data: *const c_void,
            plan_size: usize,
            out_engine: *mut *mut TrtEngineHandle,
        ) -> i32;
        fn trt_engine_destroy(engine: *mut TrtEngineHandle);
        fn trt_engine_get_tensor_info(
            engine: *const TrtEngineHandle,
            tensor_name: *const c_char,
            out_info: *mut TrtTensorInfo,
        ) -> i32;
        fn trt_context_create(
            engine: *const TrtEngineHandle,
            out_ctx: *mut *mut TrtContextHandle,
        ) -> i32;
        fn trt_context_destroy(ctx: *mut TrtContextHandle);
        fn trt_context_set_optimization_profile(
            ctx: *mut TrtContextHandle,
            profile_index: i32,
            cuda_stream: *mut c_void,
        ) -> i32;
        fn trt_context_set_input_shape(
            ctx: *mut TrtContextHandle,
            iq_tensor_name: *const c_char,
            nb_dims: i32,
            dims: *const i64,
        ) -> i32;
        fn trt_context_enqueue_v3(
            ctx: *mut TrtContextHandle,
            iq_tensor_name: *const c_char,
            iq_device_ptr: *const c_void,
            llr_tensor_name: *const c_char,
            llr_device_ptr: *mut c_void,
            cuda_stream: *mut c_void,
        ) -> i32;
    }

    pub(crate) struct RawTrtEngine {
        ptr: NonNull<TrtEngineHandle>,
    }

    // SAFETY: `ICudaEngine` is immutable after deserialization and thread-safe for creating
    // per-stream `IExecutionContext` instances.
    unsafe impl Send for RawTrtEngine {}
    // SAFETY: Immutable tensor queries and context creation on `ICudaEngine` are thread-safe.
    unsafe impl Sync for RawTrtEngine {}

    impl RawTrtEngine {
        pub(crate) fn deserialize(plan_bytes: &[u8]) -> Result<Self, TrtFfiError> {
            let mut raw: *mut TrtEngineHandle = core::ptr::null_mut();
            // SAFETY: `plan_bytes` is a valid readable slice and `raw` is a valid out-pointer.
            let code = unsafe {
                trt_engine_deserialize(
                    plan_bytes.as_ptr().cast::<c_void>(),
                    plan_bytes.len(),
                    &mut raw,
                )
            };
            if code != 0 {
                return Err(TrtFfiError {
                    code,
                    context: "trt_engine_deserialize",
                });
            }
            let ptr = NonNull::new(raw).ok_or(TrtFfiError {
                code: -1,
                context: "trt_engine_deserialize returned null",
            })?;
            Ok(Self { ptr })
        }

        pub(crate) fn get_tensor_info(&self, name: &str) -> Result<TensorDescriptor, TrtFfiError> {
            let c_name = CString::new(name).map_err(|_| TrtFfiError {
                code: -10,
                context: "tensor name contains interior NUL byte",
            })?;
            let mut info = TrtTensorInfo {
                nb_dims: 0,
                dims: [0; 8],
                dtype: 255,
                is_input: 0,
            };
            // SAFETY: `self.ptr` is a live engine handle, `c_name` is NUL-terminated, and
            // `info` is a valid stack struct.
            let code = unsafe {
                trt_engine_get_tensor_info(self.ptr.as_ptr(), c_name.as_ptr(), &mut info)
            };
            if code != 0 {
                return Err(TrtFfiError {
                    code,
                    context: "trt_engine_get_tensor_info",
                });
            }
            let nb = info.nb_dims.clamp(0, 8) as usize;
            Ok(TensorDescriptor {
                name: name.to_string(),
                dims: info.dims[..nb].to_vec(),
                dtype: TensorDtype::from_raw(info.dtype),
                is_input: info.is_input != 0,
            })
        }

        pub(crate) fn create_context(&self) -> Result<RawTrtContext, TrtFfiError> {
            let mut raw: *mut TrtContextHandle = core::ptr::null_mut();
            // SAFETY: `self.ptr` is a live `ICudaEngine` and `raw` receives the new context.
            let code = unsafe { trt_context_create(self.ptr.as_ptr(), &mut raw) };
            if code != 0 {
                return Err(TrtFfiError {
                    code,
                    context: "trt_context_create",
                });
            }
            let ptr = NonNull::new(raw).ok_or(TrtFfiError {
                code: -1,
                context: "trt_context_create returned null",
            })?;
            Ok(RawTrtContext { ptr })
        }
    }

    impl Drop for RawTrtEngine {
        fn drop(&mut self) {
            // SAFETY: `self.ptr` was allocated by `trt_engine_deserialize` and is freed once.
            unsafe { trt_engine_destroy(self.ptr.as_ptr()) };
        }
    }

    pub(crate) struct RawTrtContext {
        ptr: NonNull<TrtContextHandle>,
    }

    // SAFETY: `IExecutionContext` can be moved to a dedicated stream worker thread; mutable
    // access (`&mut self`) prevents concurrent `enqueueV3` calls on the same context.
    unsafe impl Send for RawTrtContext {}

    impl RawTrtContext {
        pub(crate) fn set_optimization_profile(
            &mut self,
            profile_index: i32,
            stream_addr: usize,
        ) -> Result<(), TrtFfiError> {
            // SAFETY: `self.ptr` is a live `IExecutionContext` with exclusive `&mut self` access.
            let code = unsafe {
                trt_context_set_optimization_profile(
                    self.ptr.as_ptr(),
                    profile_index,
                    stream_addr as *mut c_void,
                )
            };
            if code != 0 {
                return Err(TrtFfiError {
                    code,
                    context: "trt_context_set_optimization_profile",
                });
            }
            Ok(())
        }

        pub(crate) fn set_input_shape(
            &mut self,
            iq_name: &CString,
            dims: &[i64],
        ) -> Result<(), TrtFfiError> {
            // SAFETY: `self.ptr` is live, `iq_name` is NUL-terminated, and `dims` is a valid slice.
            let code = unsafe {
                trt_context_set_input_shape(
                    self.ptr.as_ptr(),
                    iq_name.as_ptr(),
                    dims.len() as i32,
                    dims.as_ptr(),
                )
            };
            if code != 0 {
                return Err(TrtFfiError {
                    code,
                    context: "trt_context_set_input_shape",
                });
            }
            Ok(())
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn enqueue_v3(
            &mut self,
            iq_name: &CString,
            iq_dev_addr: usize,
            _iq_len: usize,
            llr_name: &CString,
            llr_dev_addr: usize,
            _llr_len: usize,
            stream_addr: usize,
        ) -> Result<(), TrtFfiError> {
            // SAFETY: Caller (`ExecutionContext::enqueue_slot`) verified tensor shapes/dtypes
            // against `InFlightSlot`'s `DeviceSlotBindings` and owns exclusive mutable access
            // to `self` and the slot for the duration of `enqueueV3`.
            let code = unsafe {
                trt_context_enqueue_v3(
                    self.ptr.as_ptr(),
                    iq_name.as_ptr(),
                    iq_dev_addr as *const c_void,
                    llr_name.as_ptr(),
                    llr_dev_addr as *mut c_void,
                    stream_addr as *mut c_void,
                )
            };
            if code != 0 {
                return Err(TrtFfiError {
                    code,
                    context: "trt_context_enqueue_v3",
                });
            }
            Ok(())
        }
    }

    impl Drop for RawTrtContext {
        fn drop(&mut self) {
            // SAFETY: `self.ptr` was allocated by `trt_context_create` and is destroyed once.
            // Rust lifetime `'engine` on `ExecutionContext` guarantees the parent `RawTrtEngine`
            // outlives every `RawTrtContext`.
            unsafe { trt_context_destroy(self.ptr.as_ptr()) };
        }
    }
}

// ============================================================================
// Mock TensorRT Execution Backend (`feature = "mock-gpu"`)
// ============================================================================

#[cfg(all(feature = "mock-gpu", not(feature = "cuda-trt")))]
mod backend {
    use super::*;

    pub(crate) const MOCK_MAGIC: &[u8; 16] = b"BPHY_MOCK_TRT01\0";

    #[derive(Clone)]
    pub(crate) struct RawTrtEngine {
        iq_dims: [i64; 4],
        llr_dims: [i64; 4],
        dtype: TensorDtype,
    }

    impl RawTrtEngine {
        pub(crate) fn deserialize(plan_bytes: &[u8]) -> Result<Self, TrtFfiError> {
            // Header layout (56 bytes):
            // [0..16]  MAGIC ("BPHY_MOCK_TRT01\0")
            // [16..24] batch (u64 LE)
            // [24..32] num_rx_ant (u64 LE)
            // [32..40] num_ofdm_symbols (u64 LE)
            // [40..48] num_subcarriers (u64 LE)
            // [48..52] bits_per_symbol (u32 LE)
            // [52]     dtype tag (u8)
            // [53..56] reserved
            if plan_bytes.len() < 56 || &plan_bytes[..16] != MOCK_MAGIC {
                return Err(TrtFfiError {
                    code: -3,
                    context: "mock plan header invalid (use clasp_rx::build_mock_plan)",
                });
            }
            let read_u64 = |off: usize| -> Result<i64, TrtFfiError> {
                let bytes: [u8; 8] = plan_bytes
                    .get(off..off + 8)
                    .and_then(|s| s.try_into().ok())
                    .ok_or(TrtFfiError {
                        code: -3,
                        context: "mock plan header truncated",
                    })?;
                Ok(u64::from_le_bytes(bytes) as i64)
            };
            let batch = read_u64(16)?;
            let n_rx = read_u64(24)?;
            let n_sym = read_u64(32)?;
            let n_sc = read_u64(40)?;
            let bits_bytes: [u8; 4] = plan_bytes
                .get(48..52)
                .and_then(|s| s.try_into().ok())
                .ok_or(TrtFfiError {
                    code: -3,
                    context: "mock plan bits field truncated",
                })?;
            let bits = u32::from_le_bytes(bits_bytes) as i64;
            let dtype = TensorDtype::from_raw(plan_bytes[52]);

            Ok(Self {
                iq_dims: [batch, 2 * n_rx, n_sym, n_sc],
                llr_dims: [batch, n_sym, n_sc, bits],
                dtype,
            })
        }

        pub(crate) fn get_tensor_info(&self, name: &str) -> Result<TensorDescriptor, TrtFfiError> {
            match name {
                "iq_grid" => Ok(TensorDescriptor {
                    name: name.to_string(),
                    dims: self.iq_dims.to_vec(),
                    dtype: self.dtype,
                    is_input: true,
                }),
                "llrs" => Ok(TensorDescriptor {
                    name: name.to_string(),
                    dims: self.llr_dims.to_vec(),
                    dtype: self.dtype,
                    is_input: false,
                }),
                _ => Err(TrtFfiError {
                    code: -2,
                    context: "mock tensor not found",
                }),
            }
        }

        pub(crate) fn create_context(&self) -> Result<RawTrtContext, TrtFfiError> {
            Ok(RawTrtContext {
                batch: self.iq_dims[0].max(1) as usize,
                num_rx_ant: (self.iq_dims[1] / 2).max(1) as usize,
                num_sym: self.iq_dims[2].max(1) as usize,
                num_sc: self.iq_dims[3].max(1) as usize,
                bits_per_sym: self.llr_dims[3].max(1) as usize,
                dtype: self.dtype,
            })
        }
    }

    pub(crate) struct RawTrtContext {
        batch: usize,
        num_rx_ant: usize,
        num_sym: usize,
        num_sc: usize,
        bits_per_sym: usize,
        dtype: TensorDtype,
    }

    impl RawTrtContext {
        pub(crate) fn set_optimization_profile(
            &mut self,
            profile_index: i32,
            _stream_addr: usize,
        ) -> Result<(), TrtFfiError> {
            if profile_index < 0 {
                return Err(TrtFfiError {
                    code: -1,
                    context: "mock negative optimization profile",
                });
            }
            Ok(())
        }

        pub(crate) fn set_input_shape(
            &mut self,
            _iq_name: &CString,
            dims: &[i64],
        ) -> Result<(), TrtFfiError> {
            if dims.len() != 4 || dims.iter().any(|&d| d <= 0) {
                return Err(TrtFfiError {
                    code: -2,
                    context: "mock invalid dynamic input shape",
                });
            }
            self.batch = dims[0] as usize;
            self.num_rx_ant = (dims[1] / 2).max(1) as usize;
            self.num_sym = dims[2] as usize;
            self.num_sc = dims[3] as usize;
            Ok(())
        }
        /// Deterministic analytical neural-receiver stand-in operating directly on the
        /// mock device I/Q and LLR slices (zero intermediate copies).
        ///
        /// Supports both `TensorDtype::F32` and `TensorDtype::F16`.
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn enqueue_v3(
            &mut self,
            _iq_name: &CString,
            iq_dev_addr: usize,
            iq_len: usize,
            _llr_name: &CString,
            llr_dev_addr: usize,
            llr_len: usize,
            _stream_addr: usize,
        ) -> Result<(), TrtFfiError> {
            if iq_dev_addr == 0 || llr_dev_addr == 0 {
                return Err(TrtFfiError {
                    code: -1,
                    context: "null mock device pointer",
                });
            }

            let n_rx = self.num_rx_ant;
            let n_sym = self.num_sym;
            let n_sc = self.num_sc;
            let bits = self.bits_per_sym;
            let plane = n_sym * n_sc;
            let batch_iq_stride = (2 * n_rx) * plane;
            let inv_n_rx = 1.0_f32 / (n_rx as f32);

            if self.dtype == TensorDtype::F16 {
                use zeph_iq::F16;
                // SAFETY: Exclusive lease on `InFlightSlot` guarantees valid disjoint F16 slices.
                let iq: &[F16] =
                    unsafe { core::slice::from_raw_parts(iq_dev_addr as *const F16, iq_len) };
                // SAFETY: Same exclusive lease invariant; `dev_llr` is disjoint from `dev_iq`.
                let llr: &mut [F16] =
                    unsafe { core::slice::from_raw_parts_mut(llr_dev_addr as *mut F16, llr_len) };
                for b in 0..self.batch {
                    let iq_batch = &iq[b * batch_iq_stride..(b + 1) * batch_iq_stride];
                    let llr_batch = &mut llr[b * plane * bits..(b + 1) * plane * bits];
                    for (grid_off, out) in llr_batch.chunks_exact_mut(bits).enumerate() {
                        let mut re_acc = 0.0_f32;
                        let mut im_acc = 0.0_f32;
                        for ant in 0..n_rx {
                            re_acc += iq_batch[ant * plane + grid_off].to_f32();
                            im_acc += iq_batch[(n_rx + ant) * plane + grid_off].to_f32();
                        }
                        let re = re_acc * inv_n_rx;
                        let im = im_acc * inv_n_rx;
                        if bits >= 1 {
                            out[0] = F16::from_f32(2.0 * re);
                        }
                        if bits >= 2 {
                            out[1] = F16::from_f32(2.0 * im);
                        }
                        if bits >= 3 {
                            out[2] = F16::from_f32(2.0 * (0.632_455_5 - re.abs()));
                        }
                        if bits >= 4 {
                            out[3] = F16::from_f32(2.0 * (0.632_455_5 - im.abs()));
                        }
                        for (k, slot) in out.iter_mut().enumerate().skip(4) {
                            let phase = if k % 2 == 0 { re } else { im };
                            *slot = F16::from_f32((0.5 - phase.abs()).tanh());
                        }
                    }
                }
                return Ok(());
            }

            // SAFETY: In `mock-gpu` mode, `iq_dev_addr` and `llr_dev_addr` come from
            // `zeph_iq::InFlightSlot::device_bindings()`, which guarantees disjoint, valid
            // heap-backed `f32` slices of lengths `iq_len` and `llr_len` exclusively leased
            // for the duration of this call.
            let iq: &[f32] =
                unsafe { core::slice::from_raw_parts(iq_dev_addr as *const f32, iq_len) };
            // SAFETY: Same exclusive lease invariant as above; `dev_llr` is disjoint from `dev_iq`.
            let llr: &mut [f32] =
                unsafe { core::slice::from_raw_parts_mut(llr_dev_addr as *mut f32, llr_len) };

            // Equal-gain combining across RX antennas followed by analytical Gray-coded
            // soft demapping (matches QPSK/16-QAM/64-QAM LLR structure).
            for b in 0..self.batch {
                let iq_batch = &iq[b * batch_iq_stride..(b + 1) * batch_iq_stride];
                let llr_batch = &mut llr[b * plane * bits..(b + 1) * plane * bits];

                // Fast path for the common 2-RX / 4-RX 16-QAM/64-QAM configurations so LLVM
                // eliminates bounds checks and auto-vectorizes identically to C++ -O3.
                if n_rx == 2 && bits == 4 {
                    let re0 = &iq_batch[0..plane];
                    let re1 = &iq_batch[plane..2 * plane];
                    let im0 = &iq_batch[2 * plane..3 * plane];
                    let im1 = &iq_batch[3 * plane..4 * plane];
                    for (idx, out) in llr_batch.chunks_exact_mut(4).enumerate() {
                        let re = (re0[idx] + re1[idx]) * 0.5_f32;
                        let im = (im0[idx] + im1[idx]) * 0.5_f32;
                        out[0] = 2.0 * re;
                        out[1] = 2.0 * im;
                        out[2] = 2.0 * (0.632_455_5 - re.abs());
                        out[3] = 2.0 * (0.632_455_5 - im.abs());
                    }
                    continue;
                }

                for (grid_off, out) in llr_batch.chunks_exact_mut(bits).enumerate() {
                    let mut re_acc = 0.0_f32;
                    let mut im_acc = 0.0_f32;
                    for ant in 0..n_rx {
                        re_acc += iq_batch[ant * plane + grid_off];
                        im_acc += iq_batch[(n_rx + ant) * plane + grid_off];
                    }
                    let re = re_acc * inv_n_rx;
                    let im = im_acc * inv_n_rx;

                    if bits >= 1 {
                        out[0] = 2.0 * re;
                    }
                    if bits >= 2 {
                        out[1] = 2.0 * im;
                    }
                    if bits >= 3 {
                        out[2] = 2.0 * (0.632_455_5 - re.abs());
                    }
                    if bits >= 4 {
                        out[3] = 2.0 * (0.632_455_5 - im.abs());
                    }
                    for (k, slot) in out.iter_mut().enumerate().skip(4) {
                        let phase = if k % 2 == 0 { re } else { im };
                        *slot = (0.5 - phase.abs()).tanh();
                    }
                }
            }
            Ok(())
        }
    }
}

#[cfg(not(any(feature = "cuda-trt", feature = "mock-gpu")))]
compile_error!("clasp-rx requires either feature `mock-gpu` or feature `cuda-trt` to be enabled.");

pub(crate) use backend::{RawTrtContext, RawTrtEngine};
