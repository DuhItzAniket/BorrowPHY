//! Safe RAII wrappers around CUDA streams and synchronization events.

use crate::ffi::{CudaError, RawEvent, RawStream};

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
