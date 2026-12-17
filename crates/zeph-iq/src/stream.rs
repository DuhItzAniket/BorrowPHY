//! Safe RAII wrappers around CUDA streams, synchronization events, and captured CUDA Graphs.

use crate::ffi::{CudaError, RawEvent, RawGraphExec, RawStream};

/// Safe RAII handle to a non-blocking CUDA stream.
///
/// Automatically destroys the underlying stream on [`Drop`].
pub struct CudaStream {
    raw: RawStream,
}

impl CudaStream {
    /// Create a new non-blocking CUDA stream (`cudaStreamNonBlocking`).
    pub fn new() -> Result<Self, CudaError> {
        Ok(Self {
            raw: RawStream::new()?,
        })
    }

    /// Block the host thread until all work enqueued on this stream completes.
    pub fn synchronize(&self) -> Result<(), CudaError> {
        self.raw.synchronize()
    }

    /// Capture a sequence of asynchronous CUDA operations (e.g., H2D → TensorRT `enqueueV3` → D2H)
    /// bound to `slot_id` into an executable [`CudaGraphExec`].
    ///
    /// Uses `cudaStreamCaptureModeThreadLocal` so concurrent host threads are never disrupted.
    pub fn capture_slot_graph<F, E>(&self, slot_id: usize, capture_fn: F) -> Result<CudaGraphExec, E>
    where
        F: FnOnce(&CudaStream) -> Result<(), E>,
        E: From<CudaError>,
    {
        self.raw.begin_capture()?;
        let body_res = capture_fn(self);
        let graph_res = self.raw.end_capture_instantiate();
        body_res?;
        let raw = graph_res?;
        Ok(CudaGraphExec { raw, slot_id })
    }

    /// Internal handle accessor for DMA submission within `zeph-iq`.
    pub(crate) fn raw(&self) -> &RawStream {
        &self.raw
    }

    /// Opaque raw stream address for downstream execution engines (`clasp-rx`).
    ///
    /// Returns an opaque integer address rather than a raw pointer so callers
    /// in `#![forbid(unsafe_code)]` crates never handle raw pointers.
    #[must_use]
    pub fn raw_handle_addr(&self) -> usize {
        self.raw.as_raw() as usize
    }
}

/// Safe RAII handle to an instantiated CUDA Graph (`cudaGraphExec_t`) bound to a specific pool slot.
///
/// Replays `[H2D -> TensorRT enqueueV3 -> D2H]` in a single `cudaGraphLaunch` call (~3–5 µs CPU overhead).
pub struct CudaGraphExec {
    raw: RawGraphExec,
    slot_id: usize,
}

impl CudaGraphExec {
    /// Pool slot index this captured graph's fixed pinned/device addresses belong to.
    #[must_use]
    pub const fn slot_id(&self) -> usize {
        self.slot_id
    }

    pub(crate) fn launch(&self, stream: &RawStream) -> Result<(), CudaError> {
        self.raw.launch(stream)
    }
}

/// Safe RAII handle to a CUDA event (`cudaEventDisableTiming`).
pub struct CudaEvent {
    raw: RawEvent,
}

impl CudaEvent {
    /// Allocate a lightweight synchronization event.
    pub fn new() -> Result<Self, CudaError> {
        Ok(Self {
            raw: RawEvent::new()?,
        })
    }

    /// Record this event on `stream`.
    pub fn record(&self, stream: &CudaStream) -> Result<(), CudaError> {
        self.raw.record(stream.raw())
    }

    /// Block the calling host thread until the recorded event completes.
    pub fn synchronize(&self) -> Result<(), CudaError> {
        self.raw.synchronize()
    }

    /// Non-blocking check for whether the recorded event has completed.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.raw.is_complete()
    }
}
