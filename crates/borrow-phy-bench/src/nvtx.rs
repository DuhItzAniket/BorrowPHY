//! Optional NVIDIA NVTX range markers for Nsight Systems (`nsys`) timeline profiling.

/// RAII scoped NVTX range guard. Compiles to a zero-cost no-op unless `--features nvtx` is enabled.
pub struct NvtxRange {
    #[cfg(feature = "nvtx")]
    _active: (),
}

impl NvtxRange {
    /// Push a named NVTX range onto the calling thread's stack.
    #[inline]
    #[must_use]
    pub fn push(_name: &'static [u8]) -> Self {
        #[cfg(feature = "nvtx")]
        {
            // SAFETY: `_name` is a static NUL-terminated C string passed to NVTX.
            unsafe {
                nvtx_ffi::nvtxRangePushA(_name.as_ptr().cast());
            }
            Self { _active: () }
        }
        #[cfg(not(feature = "nvtx"))]
        {
            Self {}
        }
    }
}

impl Drop for NvtxRange {
    #[inline]
    fn drop(&mut self) {
        #[cfg(feature = "nvtx")]
        {
            // SAFETY: Matches the `nvtxRangePushA` call made in `NvtxRange::push`.
            unsafe {
                nvtx_ffi::nvtxRangePop();
            }
        }
    }
}

#[cfg(feature = "nvtx")]
#[allow(unsafe_code)]
mod nvtx_ffi {
    use core::ffi::c_char;

    #[link(name = "nvToolsExt")]
    extern "C" {
        pub(super) fn nvtxRangePushA(message: *const c_char) -> i32;
        pub(super) fn nvtxRangePop() -> i32;
    }
}
