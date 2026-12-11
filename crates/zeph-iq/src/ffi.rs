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

/// Error returned by the CUDA runtime or mock GPU backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaError {
    /// Numeric CUDA error code (`cudaError_t`), or `-1` for internal invariant failures.
    pub code: i32,
    /// Human-readable operation context.
    pub context: &'static str,
}

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CUDA error {} during {}", self.code, self.context)
    }
}

impl std::error::Error for CudaError {}

// ============================================================================
// Real CUDA Runtime FFI Backend (`feature = "cuda-trt"`)
// ============================================================================

#[cfg(feature = "cuda-trt")]
mod backend {
    use super::*;

    const CUDA_SUCCESS: i32 = 0;
    const CUDA_HOST_ALLOC_DEFAULT: u32 = 0x00;
    const CUDA_STREAM_NON_BLOCKING: u32 = 0x01;
    const CUDA_EVENT_DISABLE_TIMING: u32 = 0x02;
    const CUDA_MEMCPY_HOST_TO_DEVICE: i32 = 1;
    const CUDA_MEMCPY_DEVICE_TO_HOST: i32 = 2;

    extern "C" {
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
    }

    #[inline]
    fn check(code: i32, context: &'static str) -> Result<(), CudaError> {
        if code == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(CudaError { code, context })
        }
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
            let ptr = NonNull::new(raw).ok_or(CudaError {
                code: -1,
                context: "cudaStreamCreateWithFlags returned null",
            })?;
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
    }

    impl Drop for RawStream {
        fn drop(&mut self) {
            // SAFETY: `self.ptr` was created by `cudaStreamCreateWithFlags` and is destroyed once.
            let _ = unsafe { cudaStreamDestroy(self.ptr.as_ptr()) };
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
            let ptr = NonNull::new(raw).ok_or(CudaError {
                code: -1,
                context: "cudaEventCreateWithFlags returned null",
            })?;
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
        ptr: NonNull<f32>,
        len: usize,
    }

    // SAFETY: Page-locked host memory allocated by `cudaHostAlloc` can be sent across threads.
    unsafe impl Send for RawPinnedBuffer {}
    // SAFETY: Shared references only allow access when guarded by `SlotStorage::in_use`.
    unsafe impl Sync for RawPinnedBuffer {}

    impl RawPinnedBuffer {
        pub(crate) fn new_zeroed(len: usize) -> Result<Self, CudaError> {
            let bytes = len
                .checked_mul(core::mem::size_of::<f32>())
                .ok_or(CudaError {
                    code: -1,
                    context: "pinned buffer byte size overflow",
                })?;
            let mut raw: *mut c_void = core::ptr::null_mut();
            // SAFETY: `raw` receives a page-locked allocation of `bytes` bytes from CUDA runtime.
            let code = unsafe { cudaHostAlloc(&mut raw, bytes.max(4), CUDA_HOST_ALLOC_DEFAULT) };
            check(code, "cudaHostAlloc")?;
            let ptr = NonNull::new(raw.cast::<f32>()).ok_or(CudaError {
                code: -1,
                context: "cudaHostAlloc returned null",
            })?;
            // SAFETY: `ptr` is newly allocated and exclusively owned; zero-initializing `len` f32s is valid.
            unsafe { core::ptr::write_bytes(ptr.as_ptr(), 0, len) };
            Ok(Self { ptr, len })
        }

        /// # Safety
        /// Caller must hold exclusive lease on the owning `SlotStorage` and ensure no GPU DMA
        /// is currently writing to this host buffer.
        pub(crate) unsafe fn as_slice(&self) -> &[f32] {
            // SAFETY: Upheld by caller's exclusive lease and non-overlapping DMA invariant.
            unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
        }

        /// # Safety
        /// Caller must hold exclusive lease on the owning `SlotStorage` and ensure no GPU DMA
        /// is currently reading from or writing to this host buffer.
        #[allow(clippy::mut_from_ref)]
        pub(crate) unsafe fn as_mut_slice(&self) -> &mut [f32] {
            // SAFETY: Upheld by caller's exclusive lease and typestate `HostPinned` invariant.
            unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
        }

        pub(crate) fn as_void_ptr(&self) -> *mut c_void {
            self.ptr.as_ptr().cast::<c_void>()
        }

        pub(crate) fn byte_len(&self) -> usize {
            self.len * core::mem::size_of::<f32>()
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
    }

    // SAFETY: CUDA device pointers are valid across host threads within the CUDA context.
    unsafe impl Send for RawDeviceBuffer {}
    // SAFETY: Access is serialized by `SlotStorage`'s exclusive lease and CUDA stream ordering.
    unsafe impl Sync for RawDeviceBuffer {}

    impl RawDeviceBuffer {
        pub(crate) fn new(len: usize) -> Result<Self, CudaError> {
            let bytes = len
                .checked_mul(core::mem::size_of::<f32>())
                .ok_or(CudaError {
                    code: -1,
                    context: "device buffer byte size overflow",
                })?;
            let mut raw: *mut c_void = core::ptr::null_mut();
            // SAFETY: `raw` receives a device allocation of `bytes` bytes from `cudaMalloc`.
            let code = unsafe { cudaMalloc(&mut raw, bytes.max(4)) };
            check(code, "cudaMalloc")?;
            let ptr = NonNull::new(raw).ok_or(CudaError {
                code: -1,
                context: "cudaMalloc returned null",
            })?;
            Ok(Self { ptr, len })
        }

        pub(crate) fn as_void_ptr(&self) -> *mut c_void {
            self.ptr.as_ptr()
        }

        pub(crate) fn len(&self) -> usize {
            self.len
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
        debug_assert_eq!(dst.len() * core::mem::size_of::<f32>(), src.byte_len());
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
        debug_assert_eq!(src.len() * core::mem::size_of::<f32>(), dst.byte_len());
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
        data: UnsafeCell<Box<[f32]>>,
    }

    // SAFETY: Mock buffer owns a heap-allocated boxed slice; access is strictly serialized by
    // `SlotStorage::in_use` exclusive lease.
    unsafe impl Send for RawPinnedBuffer {}
    // SAFETY: Shared references never alias because `SlotStorage::try_acquire` enforces exclusivity.
    unsafe impl Sync for RawPinnedBuffer {}

    impl RawPinnedBuffer {
        pub(crate) fn new_zeroed(len: usize) -> Result<Self, CudaError> {
            Ok(Self {
                data: UnsafeCell::new(vec![0.0_f32; len].into_boxed_slice()),
            })
        }

        /// # Safety
        /// Caller must hold exclusive lease on the owning `SlotStorage`.
        pub(crate) unsafe fn as_slice(&self) -> &[f32] {
            // SAFETY: Exclusive lease on `SlotStorage` guarantees no concurrent mutable reference.
            unsafe { &*self.data.get() }
        }

        /// # Safety
        /// Caller must hold exclusive lease on the owning `SlotStorage`.
        #[allow(clippy::mut_from_ref)]
        pub(crate) unsafe fn as_mut_slice(&self) -> &mut [f32] {
            // SAFETY: Exclusive lease on `SlotStorage` guarantees unique mutable access.
            unsafe { &mut *self.data.get() }
        }
    }

    pub(crate) struct RawDeviceBuffer {
        data: UnsafeCell<Box<[f32]>>,
        len: usize,
    }

    // SAFETY: Mock device buffer owns a heap-allocated boxed slice; access is serialized by lease.
    unsafe impl Send for RawDeviceBuffer {}
    // SAFETY: Shared references never alias because `SlotStorage::try_acquire` enforces exclusivity.
    unsafe impl Sync for RawDeviceBuffer {}

    impl RawDeviceBuffer {
        pub(crate) fn new(len: usize) -> Result<Self, CudaError> {
            Ok(Self {
                data: UnsafeCell::new(vec![0.0_f32; len].into_boxed_slice()),
                len,
            })
        }

        pub(crate) fn as_void_ptr(&self) -> *mut c_void {
            // SAFETY: Caller holds `ExclusiveSlotLease` on `SlotStorage`, so accessing the
            // underlying slice base pointer does not alias any live Rust reference.
            unsafe { (&mut *self.data.get()).as_mut_ptr().cast::<c_void>() }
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

pub(crate) use backend::{RawEvent, RawStream};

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
    pub(crate) fn new(iq_len: usize, llr_len: usize) -> Result<Self, CudaError> {
        Ok(Self {
            in_use: AtomicBool::new(false),
            host_iq: backend::RawPinnedBuffer::new_zeroed(iq_len)?,
            dev_iq: backend::RawDeviceBuffer::new(iq_len)?,
            dev_llr: backend::RawDeviceBuffer::new(llr_len)?,
            host_llr: backend::RawPinnedBuffer::new_zeroed(llr_len)?,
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
    pub(crate) fn host_iq(&self) -> &[f32] {
        // SAFETY: `ExclusiveSlotLease` guarantees unique access to `self.storage`.
        unsafe { self.storage.host_iq.as_slice() }
    }

    pub(crate) fn host_iq_mut(&mut self) -> &mut [f32] {
        // SAFETY: `ExclusiveSlotLease` guarantees unique mutable access to `self.storage`.
        unsafe { self.storage.host_iq.as_mut_slice() }
    }

    pub(crate) fn host_llr(&self) -> &[f32] {
        // SAFETY: `ExclusiveSlotLease` guarantees unique access to `self.storage`.
        unsafe { self.storage.host_llr.as_slice() }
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
