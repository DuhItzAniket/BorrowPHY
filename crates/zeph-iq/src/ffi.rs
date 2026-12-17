//! Internal FFI boundary for CUDA runtime DMA, streams, events, and pinned memory.
//!
//! ALL `unsafe` code in `zeph-iq` is strictly confined to this module.
//! Every `unsafe` block documents the exact invariants that make it sound.

#![allow(unsafe_code)]

#[cfg(all(feature = "mock-gpu", not(feature = "cuda-trt")))]
use core::cell::UnsafeCell;
use core::ffi::c_void;
use core::fmt;
#[cfg(feature = "cuda-trt")]
use core::ptr::NonNull;
use core::sync::atomic::{AtomicBool, Ordering};

use crate::grid::{SampleDtype, F16};

/// GPU device memory telemetry returned by [`query_gpu_memory_info`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuMemoryInfo {
    /// Free GPU device memory in bytes.
    pub free_bytes: usize,
    /// Total GPU device memory in bytes.
    pub total_bytes: usize,
}

/// Error returned by the CUDA runtime or mock GPU backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaError {
    /// Numeric CUDA error code (`cudaError_t`), or `-1` for internal invariant failures.
    pub code: i32,
    /// Human-readable operation context.
    pub context: &'static str,
    /// Optional driver error string from `cudaGetErrorString`.
    pub detail: Option<String>,
}

impl CudaError {
    #[inline]
    pub(crate) fn new(code: i32, context: &'static str) -> Self {
        Self {
            code,
            context,
            detail: None,
        }
    }
}

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.detail {
            Some(msg) => write!(f, "CUDA error {} ({msg}) during {}", self.code, self.context),
            None => write!(f, "CUDA error {} during {}", self.code, self.context),
        }
    }
}

impl std::error::Error for CudaError {}

// ============================================================================
// Real CUDA Runtime FFI Backend (`feature = "cuda-trt"`)
// ============================================================================

#[cfg(feature = "cuda-trt")]
mod backend {
    use super::*;
    use core::ffi::c_char;

    const CUDA_SUCCESS: i32 = 0;
    const CUDA_HOST_ALLOC_DEFAULT: u32 = 0x00;
    const CUDA_STREAM_NON_BLOCKING: u32 = 0x01;
    const CUDA_EVENT_DISABLE_TIMING: u32 = 0x02;
    const CUDA_MEMCPY_HOST_TO_DEVICE: i32 = 1;
    const CUDA_MEMCPY_DEVICE_TO_HOST: i32 = 2;
    const CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL: i32 = 1;

    extern "C" {
        fn cudaGetErrorString(error: i32) -> *const c_char;
        fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
        fn cudaHostAlloc(p_host: *mut *mut c_void, size: usize, flags: u32) -> i32;
        fn cudaFreeHost(ptr: *mut c_void) -> i32;
        fn cudaMalloc(dev_ptr: *mut *mut c_void, size: usize) -> i32;
        fn cudaFree(dev_ptr: *mut c_void) -> i32;
        fn cudaMemcpyAsync(
            dst: *mut c_void,
            src: *const c_void,
            count: usize,
            kind: i32,
            stream: *mut c_void,
        ) -> i32;
        fn cudaStreamCreateWithFlags(p_stream: *mut *mut c_void, flags: u32) -> i32;
        fn cudaStreamDestroy(stream: *mut c_void) -> i32;
        fn cudaStreamSynchronize(stream: *mut c_void) -> i32;
        fn cudaEventCreateWithFlags(event: *mut *mut c_void, flags: u32) -> i32;
        fn cudaEventDestroy(event: *mut c_void) -> i32;
        fn cudaEventRecord(event: *mut c_void, stream: *mut c_void) -> i32;
        fn cudaEventSynchronize(event: *mut c_void) -> i32;
        fn cudaEventQuery(event: *mut c_void) -> i32;
        fn cudaStreamBeginCapture(stream: *mut c_void, mode: i32) -> i32;
        fn cudaStreamEndCapture(stream: *mut c_void, p_graph: *mut *mut c_void) -> i32;
        fn cudaGraphInstantiateWithFlags(
            p_graph_exec: *mut *mut c_void,
            graph: *mut c_void,
            flags: u64,
        ) -> i32;
        fn cudaGraphDestroy(graph: *mut c_void) -> i32;
        fn cudaGraphExecDestroy(graph_exec: *mut c_void) -> i32;
        fn cudaGraphLaunch(graph_exec: *mut c_void, stream: *mut c_void) -> i32;
    }

    #[inline]
    fn check(code: i32, context: &'static str) -> Result<(), CudaError> {
        if code == CUDA_SUCCESS {
            Ok(())
        } else {
            // SAFETY: `cudaGetErrorString` returns a static NUL-terminated ASCII string.
            let detail = unsafe {
                let p = cudaGetErrorString(code);
                if p.is_null() {
                    None
                } else {
                    std::ffi::CStr::from_ptr(p).to_str().ok().map(String::from)
                }
            };
            Err(CudaError { code, context, detail })
        }
    }

    pub(crate) fn query_gpu_memory_info() -> Result<GpuMemoryInfo, CudaError> {
        let (mut free_bytes, mut total_bytes) = (0usize, 0usize);
        // SAFETY: Both pointers refer to valid stack `usize` out-parameters.
        let code = unsafe { cudaMemGetInfo(&mut free_bytes, &mut total_bytes) };
        check(code, "cudaMemGetInfo")?;
        Ok(GpuMemoryInfo { free_bytes, total_bytes })
    }

    pub(crate) struct RawStream {
        ptr: NonNull<c_void>,
    }

    // SAFETY: CUDA streams are thread-safe handles when operations are properly ordered.
    unsafe impl Send for RawStream {}
    // SAFETY: Sharing an immutable reference to a CUDA stream handle is thread-safe in CUDA 12+.
    unsafe impl Sync for RawStream {}

    impl RawStream {
        pub(crate) fn new() -> Result<Self, CudaError> {
            let mut raw: *mut c_void = core::ptr::null_mut();
            // SAFETY: `raw` is a valid stack pointer to receive the newly created stream handle.
            let code = unsafe { cudaStreamCreateWithFlags(&mut raw, CUDA_STREAM_NON_BLOCKING) };
            check(code, "cudaStreamCreateWithFlags")?;
            let ptr = NonNull::new(raw)
                .ok_or_else(|| CudaError::new(-1, "cudaStreamCreateWithFlags returned null"))?;
            Ok(Self { ptr })
        }

        pub(crate) fn as_raw(&self) -> *mut c_void {
            self.ptr.as_ptr()
        }

        pub(crate) fn synchronize(&self) -> Result<(), CudaError> {
            // SAFETY: `self.ptr` is a live CUDA stream owned by `self`.
            let code = unsafe { cudaStreamSynchronize(self.ptr.as_ptr()) };
            check(code, "cudaStreamSynchronize")
        }

        pub(crate) fn begin_capture(&self) -> Result<(), CudaError> {
            // SAFETY: `self.ptr` is a valid non-blocking CUDA stream owned by `self`.
            let code = unsafe {
                cudaStreamBeginCapture(self.ptr.as_ptr(), CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            };
            check(code, "cudaStreamBeginCapture")
        }

        pub(crate) fn end_capture_instantiate(&self) -> Result<RawGraphExec, CudaError> {
            let mut graph: *mut c_void = core::ptr::null_mut();
            // SAFETY: `self.ptr` is actively capturing; `graph` receives the captured `cudaGraph_t`.
            let end_code = unsafe { cudaStreamEndCapture(self.ptr.as_ptr(), &mut graph) };
            check(end_code, "cudaStreamEndCapture")?;
            let mut exec: *mut c_void = core::ptr::null_mut();
            // SAFETY: `graph` is a valid captured `cudaGraph_t`; instantiate then release `graph`.
            let inst_code = unsafe { cudaGraphInstantiateWithFlags(&mut exec, graph, 0) };
            // SAFETY: `graph` is always destroyed after instantiation attempt to avoid leaks.
            unsafe {
                let _ = cudaGraphDestroy(graph);
            }
            check(inst_code, "cudaGraphInstantiateWithFlags")?;
            let ptr = NonNull::new(exec)
                .ok_or_else(|| CudaError::new(-1, "cudaGraphInstantiateWithFlags returned null"))?;
            Ok(RawGraphExec { ptr })
        }
    }

    impl Drop for RawStream {
        fn drop(&mut self) {
            // SAFETY: `self.ptr` was created by `cudaStreamCreateWithFlags` and is destroyed once.
            let _ = unsafe { cudaStreamDestroy(self.ptr.as_ptr()) };
        }
    }

    pub(crate) struct RawGraphExec {
        ptr: NonNull<c_void>,
    }

    // SAFETY: `cudaGraphExec_t` can be moved between threads and launched onto streams sequentially.
    unsafe impl Send for RawGraphExec {}
    // SAFETY: Launching a captured graph is synchronized by the owning slot's typestate lifecycle.
    unsafe impl Sync for RawGraphExec {}

    impl RawGraphExec {
        pub(crate) fn launch(&self, stream: &RawStream) -> Result<(), CudaError> {
            // SAFETY: `self.ptr` is a live `cudaGraphExec_t` and `stream` is a live CUDA stream.
            let code = unsafe { cudaGraphLaunch(self.ptr.as_ptr(), stream.as_raw()) };
            check(code, "cudaGraphLaunch")
        }
    }

    impl Drop for RawGraphExec {
        fn drop(&mut self) {
            // SAFETY: `self.ptr` was instantiated by `cudaGraphInstantiateWithFlags` and freed once.
            let _ = unsafe { cudaGraphExecDestroy(self.ptr.as_ptr()) };
        }
    }

    pub(crate) struct RawEvent {
        ptr: NonNull<c_void>,
    }

    // SAFETY: CUDA event handles are thread-safe to record, query, and synchronize.
    unsafe impl Send for RawEvent {}
    // SAFETY: Sharing an immutable reference to a CUDA event handle is thread-safe.
    unsafe impl Sync for RawEvent {}

    impl RawEvent {
        pub(crate) fn new() -> Result<Self, CudaError> {
            let mut raw: *mut c_void = core::ptr::null_mut();
            // SAFETY: `raw` is a valid stack pointer to receive the newly created event handle.
            let code = unsafe { cudaEventCreateWithFlags(&mut raw, CUDA_EVENT_DISABLE_TIMING) };
            check(code, "cudaEventCreateWithFlags")?;
            let ptr = NonNull::new(raw)
                .ok_or_else(|| CudaError::new(-1, "cudaEventCreateWithFlags returned null"))?;
            Ok(Self { ptr })
        }

        pub(crate) fn record(&self, stream: &RawStream) -> Result<(), CudaError> {
            // SAFETY: Both `self.ptr` and `stream.ptr` are valid live CUDA handles.
            let code = unsafe { cudaEventRecord(self.ptr.as_ptr(), stream.as_raw()) };
            check(code, "cudaEventRecord")
        }

        pub(crate) fn synchronize(&self) -> Result<(), CudaError> {
            // SAFETY: `self.ptr` is a valid live CUDA event handle.
            let code = unsafe { cudaEventSynchronize(self.ptr.as_ptr()) };
            check(code, "cudaEventSynchronize")
        }

        pub(crate) fn is_complete(&self) -> bool {
            // SAFETY: `self.ptr` is a valid live CUDA event handle.
            unsafe { cudaEventQuery(self.ptr.as_ptr()) == CUDA_SUCCESS }
        }
    }

    impl Drop for RawEvent {
        fn drop(&mut self) {
            // SAFETY: `self.ptr` was created by `cudaEventCreateWithFlags` and is destroyed once.
            let _ = unsafe { cudaEventDestroy(self.ptr.as_ptr()) };
        }
    }

    pub(crate) struct RawPinnedBuffer {
        ptr: NonNull<u8>,
        len: usize,
        dtype: SampleDtype,
    }

    // SAFETY: Page-locked host memory allocated by `cudaHostAlloc` can be sent across threads.
    unsafe impl Send for RawPinnedBuffer {}
    // SAFETY: Shared references only allow access when guarded by `SlotStorage::in_use`.
    unsafe impl Sync for RawPinnedBuffer {}

    impl RawPinnedBuffer {
        pub(crate) fn new_zeroed(len: usize, dtype: SampleDtype) -> Result<Self, CudaError> {
            let bytes = len
                .checked_mul(dtype.byte_size())
                .ok_or_else(|| CudaError::new(-1, "pinned buffer byte size overflow"))?;
            let mut raw: *mut c_void = core::ptr::null_mut();
            // SAFETY: `raw` receives a page-locked allocation of `bytes` bytes from CUDA runtime.
            let code = unsafe { cudaHostAlloc(&mut raw, bytes.max(4), CUDA_HOST_ALLOC_DEFAULT) };
            check(code, "cudaHostAlloc")?;
            let ptr = NonNull::new(raw.cast::<u8>())
                .ok_or_else(|| CudaError::new(-1, "cudaHostAlloc returned null"))?;
            // SAFETY: `ptr` is newly allocated and exclusively owned; zero-initializing `bytes` is valid.
            unsafe { core::ptr::write_bytes(ptr.as_ptr(), 0, bytes) };
            Ok(Self { ptr, len, dtype })
        }

        /// # Safety
        /// Caller must hold exclusive lease on `SlotStorage` and ensure no GPU DMA writes concurrently.
        pub(crate) unsafe fn as_f32_slice(&self) -> &[f32] {
            assert_eq!(self.dtype, SampleDtype::F32, "slot buffer is not SampleDtype::F32");
            // SAFETY: Page-locked allocation is 4096-byte aligned; exclusive lease upheld by caller.
            unsafe { core::slice::from_raw_parts(self.ptr.as_ptr().cast::<f32>(), self.len) }
        }

        /// # Safety
        /// Caller must hold exclusive lease on `SlotStorage` and ensure no GPU DMA accesses concurrently.
        #[allow(clippy::mut_from_ref)]
        pub(crate) unsafe fn as_f32_mut_slice(&self) -> &mut [f32] {
            assert_eq!(self.dtype, SampleDtype::F32, "slot buffer is not SampleDtype::F32");
            // SAFETY: Page-locked allocation is 4096-byte aligned; exclusive lease upheld by caller.
            unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr().cast::<f32>(), self.len) }
        }

        /// # Safety
        /// Caller must hold exclusive lease on `SlotStorage` and ensure no GPU DMA writes concurrently.
        pub(crate) unsafe fn as_f16_slice(&self) -> &[F16] {
            assert_eq!(self.dtype, SampleDtype::F16, "slot buffer is not SampleDtype::F16");
            // SAFETY: Page-locked allocation is 4096-byte aligned; exclusive lease upheld by caller.
            unsafe { core::slice::from_raw_parts(self.ptr.as_ptr().cast::<F16>(), self.len) }
        }

        /// # Safety
        /// Caller must hold exclusive lease on `SlotStorage` and ensure no GPU DMA accesses concurrently.
        #[allow(clippy::mut_from_ref)]
        pub(crate) unsafe fn as_f16_mut_slice(&self) -> &mut [F16] {
            assert_eq!(self.dtype, SampleDtype::F16, "slot buffer is not SampleDtype::F16");
            // SAFETY: Page-locked allocation is 4096-byte aligned; exclusive lease upheld by caller.
            unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr().cast::<F16>(), self.len) }
        }

        pub(crate) fn as_void_ptr(&self) -> *mut c_void {
            self.ptr.as_ptr().cast::<c_void>()
        }

        pub(crate) fn byte_len(&self) -> usize {
            self.len * self.dtype.byte_size()
        }
    }

    impl Drop for RawPinnedBuffer {
        fn drop(&mut self) {
            // SAFETY: `self.ptr` was allocated by `cudaHostAlloc` and is freed exactly once.
            let _ = unsafe { cudaFreeHost(self.ptr.as_ptr().cast::<c_void>()) };
        }
    }

    pub(crate) struct RawDeviceBuffer {
        ptr: NonNull<c_void>,
        len: usize,
        dtype: SampleDtype,
    }

    // SAFETY: CUDA device pointers are valid across host threads within the CUDA context.
    unsafe impl Send for RawDeviceBuffer {}
    // SAFETY: Access is serialized by `SlotStorage`'s exclusive lease and CUDA stream ordering.
    unsafe impl Sync for RawDeviceBuffer {}

    impl RawDeviceBuffer {
        pub(crate) fn new(len: usize, dtype: SampleDtype) -> Result<Self, CudaError> {
            let bytes = len
                .checked_mul(dtype.byte_size())
                .ok_or_else(|| CudaError::new(-1, "device buffer byte size overflow"))?;
            let mut raw: *mut c_void = core::ptr::null_mut();
            // SAFETY: `raw` receives a device allocation of `bytes` bytes from `cudaMalloc`.
            let code = unsafe { cudaMalloc(&mut raw, bytes.max(4)) };
            check(code, "cudaMalloc")?;
            let ptr = NonNull::new(raw)
                .ok_or_else(|| CudaError::new(-1, "cudaMalloc returned null"))?;
            Ok(Self { ptr, len, dtype })
        }

        pub(crate) fn as_void_ptr(&self) -> *mut c_void {
            self.ptr.as_ptr()
        }

        pub(crate) fn len(&self) -> usize {
            self.len
        }

        pub(crate) fn byte_len(&self) -> usize {
            self.len * self.dtype.byte_size()
        }
    }

    impl Drop for RawDeviceBuffer {
        fn drop(&mut self) {
            // SAFETY: `self.ptr` was allocated by `cudaMalloc` and is freed exactly once.
            let _ = unsafe { cudaFree(self.ptr.as_ptr()) };
        }
    }

    pub(crate) fn memcpy_h2d_async(
        dst: &RawDeviceBuffer,
        src: &RawPinnedBuffer,
        stream: &RawStream,
    ) -> Result<(), CudaError> {
        debug_assert_eq!(dst.byte_len(), src.byte_len());
        // SAFETY: `dst` is a valid device allocation and `src` is a valid page-locked host
        // allocation of identical byte length; typestate guarantees host will not mutate `src`
        // until the stream event completes.
        let code = unsafe {
            cudaMemcpyAsync(
                dst.as_void_ptr(),
                src.as_void_ptr(),
                src.byte_len(),
                CUDA_MEMCPY_HOST_TO_DEVICE,
                stream.as_raw(),
            )
        };
        check(code, "cudaMemcpyAsync(H2D)")
    }

    pub(crate) fn memcpy_d2h_async(
        dst: &RawPinnedBuffer,
        src: &RawDeviceBuffer,
        stream: &RawStream,
    ) -> Result<(), CudaError> {
        debug_assert_eq!(src.byte_len(), dst.byte_len());
        // SAFETY: `dst` is a valid page-locked host allocation and `src` is a valid device
        // allocation of identical byte length; typestate guarantees host will not read `dst`
        // until the stream event completes.
        let code = unsafe {
            cudaMemcpyAsync(
                dst.as_void_ptr(),
                src.as_void_ptr(),
                dst.byte_len(),
                CUDA_MEMCPY_DEVICE_TO_HOST,
                stream.as_raw(),
            )
        };
        check(code, "cudaMemcpyAsync(D2H)")
    }
}

// ============================================================================
// Mock GPU Backend (`feature = "mock-gpu"` when `cuda-trt` is disabled)
// ============================================================================

#[cfg(all(feature = "mock-gpu", not(feature = "cuda-trt")))]
mod backend {
    use super::*;
    use core::sync::atomic::AtomicU64;

    static NEXT_STREAM_ID: AtomicU64 = AtomicU64::new(1);

    pub(crate) fn query_gpu_memory_info() -> Result<GpuMemoryInfo, CudaError> {
        // Report synthetic 24 GiB mock GPU VRAM for CPU-only CI verification.
        Ok(GpuMemoryInfo {
            free_bytes: 20 * 1024 * 1024 * 1024,
            total_bytes: 24 * 1024 * 1024 * 1024,
        })
    }

    pub(crate) struct RawStream {
        id: u64,
    }

    impl RawStream {
        pub(crate) fn new() -> Result<Self, CudaError> {
            Ok(Self {
                id: NEXT_STREAM_ID.fetch_add(1, Ordering::Relaxed),
            })
        }

        pub(crate) fn as_raw(&self) -> *mut c_void {
            self.id as usize as *mut c_void
        }

        pub(crate) fn synchronize(&self) -> Result<(), CudaError> {
            Ok(())
        }

        pub(crate) fn begin_capture(&self) -> Result<(), CudaError> {
            Ok(())
        }

        pub(crate) fn end_capture_instantiate(&self) -> Result<RawGraphExec, CudaError> {
            Ok(RawGraphExec { captured: true })
        }
    }

    pub(crate) struct RawGraphExec {
        captured: bool,
    }

    impl RawGraphExec {
        pub(crate) fn launch(&self, _stream: &RawStream) -> Result<(), CudaError> {
            if self.captured {
                Ok(())
            } else {
                Err(CudaError::new(-1, "mock graph not captured"))
            }
        }
    }

    pub(crate) struct RawEvent {
        completed: AtomicBool,
    }

    impl RawEvent {
        pub(crate) fn new() -> Result<Self, CudaError> {
            Ok(Self {
                completed: AtomicBool::new(true),
            })
        }

        pub(crate) fn record(&self, _stream: &RawStream) -> Result<(), CudaError> {
            self.completed.store(true, Ordering::Release);
            Ok(())
        }

        pub(crate) fn synchronize(&self) -> Result<(), CudaError> {
            self.completed.store(true, Ordering::Release);
            Ok(())
        }

        pub(crate) fn is_complete(&self) -> bool {
            self.completed.load(Ordering::Acquire)
        }
    }

    pub(crate) struct RawPinnedBuffer {
        // 4-byte-aligned backing storage valid for both `f32` and `F16` (`u16`).
        data: UnsafeCell<Box<[u32]>>,
        len: usize,
        dtype: SampleDtype,
    }

    // SAFETY: Mock buffer owns a heap-allocated boxed slice; access is strictly serialized by
    // `SlotStorage::in_use` exclusive lease.
    unsafe impl Send for RawPinnedBuffer {}
    // SAFETY: Shared references never alias because `SlotStorage::try_acquire` enforces exclusivity.
    unsafe impl Sync for RawPinnedBuffer {}

    impl RawPinnedBuffer {
        pub(crate) fn new_zeroed(len: usize, dtype: SampleDtype) -> Result<Self, CudaError> {
            let bytes = len
                .checked_mul(dtype.byte_size())
                .ok_or_else(|| CudaError::new(-1, "mock pinned buffer byte size overflow"))?;
            let words = bytes.div_ceil(4).max(1);
            Ok(Self {
                data: UnsafeCell::new(vec![0_u32; words].into_boxed_slice()),
                len,
                dtype,
            })
        }

        /// # Safety
        /// Caller must hold exclusive lease on `SlotStorage`.
        pub(crate) unsafe fn as_f32_slice(&self) -> &[f32] {
            assert_eq!(self.dtype, SampleDtype::F32, "slot buffer is not SampleDtype::F32");
            // SAFETY: 4-byte aligned `u32` backing slice has >= `len * 4` bytes; exclusive lease held.
            unsafe { core::slice::from_raw_parts((*self.data.get()).as_ptr().cast::<f32>(), self.len) }
        }

        /// # Safety
        /// Caller must hold exclusive lease on `SlotStorage`.
        #[allow(clippy::mut_from_ref)]
        pub(crate) unsafe fn as_f32_mut_slice(&self) -> &mut [f32] {
            assert_eq!(self.dtype, SampleDtype::F32, "slot buffer is not SampleDtype::F32");
            // SAFETY: 4-byte aligned `u32` backing slice has >= `len * 4` bytes; unique lease held.
            unsafe { core::slice::from_raw_parts_mut((*self.data.get()).as_mut_ptr().cast::<f32>(), self.len) }
        }

        /// # Safety
        /// Caller must hold exclusive lease on `SlotStorage`.
        pub(crate) unsafe fn as_f16_slice(&self) -> &[F16] {
            assert_eq!(self.dtype, SampleDtype::F16, "slot buffer is not SampleDtype::F16");
            // SAFETY: 4-byte aligned `u32` backing slice has >= `len * 2` bytes; exclusive lease held.
            unsafe { core::slice::from_raw_parts((*self.data.get()).as_ptr().cast::<F16>(), self.len) }
        }

        /// # Safety
        /// Caller must hold exclusive lease on `SlotStorage`.
        #[allow(clippy::mut_from_ref)]
        pub(crate) unsafe fn as_f16_mut_slice(&self) -> &mut [F16] {
            assert_eq!(self.dtype, SampleDtype::F16, "slot buffer is not SampleDtype::F16");
            // SAFETY: 4-byte aligned `u32` backing slice has >= `len * 2` bytes; unique lease held.
            unsafe { core::slice::from_raw_parts_mut((*self.data.get()).as_mut_ptr().cast::<F16>(), self.len) }
        }
    }

    pub(crate) struct RawDeviceBuffer {
        data: UnsafeCell<Box<[u32]>>,
        len: usize,
    }

    // SAFETY: Mock device buffer owns a heap-allocated boxed slice; access is serialized by lease.
    unsafe impl Send for RawDeviceBuffer {}
    // SAFETY: Shared references never alias because `SlotStorage::try_acquire` enforces exclusivity.
    unsafe impl Sync for RawDeviceBuffer {}

    impl RawDeviceBuffer {
        pub(crate) fn new(len: usize, dtype: SampleDtype) -> Result<Self, CudaError> {
            let bytes = len
                .checked_mul(dtype.byte_size())
                .ok_or_else(|| CudaError::new(-1, "mock device buffer byte size overflow"))?;
            let words = bytes.div_ceil(4).max(1);
            Ok(Self {
                data: UnsafeCell::new(vec![0_u32; words].into_boxed_slice()),
                len,
            })
        }

        pub(crate) fn as_void_ptr(&self) -> *mut c_void {
            // SAFETY: Caller holds `ExclusiveSlotLease` on `SlotStorage`; dereferencing raw
            // `UnsafeCell` pointer directly without creating an intermediate `&mut` preserves
            // Miri Stacked Borrows provenance for downstream slice reconstruction.
            unsafe { (*self.data.get()).as_mut_ptr().cast::<c_void>() }
        }

        pub(crate) fn len(&self) -> usize {
            self.len
        }
    }

    pub(crate) fn memcpy_h2d_async(
        dst: &RawDeviceBuffer,
        src: &RawPinnedBuffer,
        _stream: &RawStream,
    ) -> Result<(), CudaError> {
        // SAFETY: Called only through `ExclusiveSlotLease`, guaranteeing unique access to both
        // `dst` and `src` within this slot.
        unsafe {
            let d = &mut *dst.data.get();
            let s = &*src.data.get();
            d.copy_from_slice(s);
        }
        Ok(())
    }

    pub(crate) fn memcpy_d2h_async(
        dst: &RawPinnedBuffer,
        src: &RawDeviceBuffer,
        _stream: &RawStream,
    ) -> Result<(), CudaError> {
        // SAFETY: Called only through `ExclusiveSlotLease`, guaranteeing unique access to both
        // `dst` and `src` within this slot.
        unsafe {
            let d = &mut *dst.data.get();
            let s = &*src.data.get();
            d.copy_from_slice(s);
        }
        Ok(())
    }
}

#[cfg(not(any(feature = "cuda-trt", feature = "mock-gpu")))]
compile_error!("zeph-iq requires either feature `mock-gpu` or feature `cuda-trt` to be enabled.");

pub(crate) use backend::{RawEvent, RawGraphExec, RawStream};

/// Query free and total GPU device memory (`cudaMemGetInfo`, or synthetic 24 GiB in `mock-gpu`).
pub fn query_gpu_memory_info() -> Result<GpuMemoryInfo, CudaError> {
    backend::query_gpu_memory_info()
}

/// Backing pinned-host and GPU-device allocations for a single pipeline slot.
///
/// Enforces single-owner exclusivity at runtime via an atomic lease flag so the
/// higher-level typestate API (`PinnedSlot`, `InFlightSlot`, `CompletedSlot`)
/// requires zero `unsafe` code.
pub(crate) struct SlotStorage {
    in_use: AtomicBool,
    host_iq: backend::RawPinnedBuffer,
    dev_iq: backend::RawDeviceBuffer,
    dev_llr: backend::RawDeviceBuffer,
    host_llr: backend::RawPinnedBuffer,
    event: RawEvent,
}

impl SlotStorage {
    pub(crate) fn new(iq_len: usize, llr_len: usize, dtype: SampleDtype) -> Result<Self, CudaError> {
        Ok(Self {
            in_use: AtomicBool::new(false),
            host_iq: backend::RawPinnedBuffer::new_zeroed(iq_len, dtype)?,
            dev_iq: backend::RawDeviceBuffer::new(iq_len, dtype)?,
            dev_llr: backend::RawDeviceBuffer::new(llr_len, dtype)?,
            host_llr: backend::RawPinnedBuffer::new_zeroed(llr_len, dtype)?,
            event: RawEvent::new()?,
        })
    }

    pub(crate) fn try_acquire(&self) -> Option<ExclusiveSlotLease<'_>> {
        self.in_use
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .ok()
            .map(|_| ExclusiveSlotLease { storage: self })
    }
}

/// Exclusive runtime lease on a single `SlotStorage` entry.
///
/// Guarantees that at most one `RxSlotBuffer` can access the underlying host/device
/// buffers at any time.
pub(crate) struct ExclusiveSlotLease<'pool> {
    storage: &'pool SlotStorage,
}

impl<'pool> ExclusiveSlotLease<'pool> {
    pub(crate) fn host_iq_f32(&self) -> &[f32] {
        // SAFETY: `ExclusiveSlotLease` guarantees unique access to `self.storage`.
        unsafe { self.storage.host_iq.as_f32_slice() }
    }

    pub(crate) fn host_iq_f32_mut(&mut self) -> &mut [f32] {
        // SAFETY: `ExclusiveSlotLease` guarantees unique mutable access to `self.storage`.
        unsafe { self.storage.host_iq.as_f32_mut_slice() }
    }

    pub(crate) fn host_llr_f32(&self) -> &[f32] {
        // SAFETY: `ExclusiveSlotLease` guarantees unique access to `self.storage`.
        unsafe { self.storage.host_llr.as_f32_slice() }
    }

    pub(crate) fn host_iq_f16(&self) -> &[F16] {
        // SAFETY: `ExclusiveSlotLease` guarantees unique access to `self.storage`.
        unsafe { self.storage.host_iq.as_f16_slice() }
    }

    pub(crate) fn host_iq_f16_mut(&mut self) -> &mut [F16] {
        // SAFETY: `ExclusiveSlotLease` guarantees unique mutable access to `self.storage`.
        unsafe { self.storage.host_iq.as_f16_mut_slice() }
    }

    pub(crate) fn host_llr_f16(&self) -> &[F16] {
        // SAFETY: `ExclusiveSlotLease` guarantees unique access to `self.storage`.
        unsafe { self.storage.host_llr.as_f16_slice() }
    }

    pub(crate) fn memcpy_h2d_async(&mut self, stream: &RawStream) -> Result<(), CudaError> {
        backend::memcpy_h2d_async(&self.storage.dev_iq, &self.storage.host_iq, stream)
    }

    pub(crate) fn memcpy_d2h_async(&mut self, stream: &RawStream) -> Result<(), CudaError> {
        backend::memcpy_d2h_async(&self.storage.host_llr, &self.storage.dev_llr, stream)
    }

    pub(crate) fn record_event(&self, stream: &RawStream) -> Result<(), CudaError> {
        self.storage.event.record(stream)
    }

    pub(crate) fn sync_event(&self) -> Result<(), CudaError> {
        self.storage.event.synchronize()
    }

    pub(crate) fn is_event_complete(&self) -> bool {
        self.storage.event.is_complete()
    }

    pub(crate) fn device_iq_addr(&self) -> usize {
        self.storage.dev_iq.as_void_ptr() as usize
    }

    pub(crate) fn device_iq_len(&self) -> usize {
        self.storage.dev_iq.len()
    }

    pub(crate) fn device_llr_addr(&mut self) -> usize {
        self.storage.dev_llr.as_void_ptr() as usize
    }

    pub(crate) fn device_llr_len(&self) -> usize {
        self.storage.dev_llr.len()
    }
}

impl Drop for ExclusiveSlotLease<'_> {
    fn drop(&mut self) {
        self.storage.in_use.store(false, Ordering::Release);
    }
}
