//! Triple-buffered (N-way configurable) asynchronous multi-stream CUDA/TensorRT pipeline.
//!
//! Overlaps host I/Q ingestion (slot N+1), GPU TensorRT inference (slot N), and
//! D2H LLR transfer + host consumption (slot N-1) across independent CUDA streams
//! with zero `unsafe` code and zero steady-state heap allocations.

use core::fmt;
use std::collections::VecDeque;
use std::time::{Duration, Instant};

use clasp_rx::{ClaspError, ExecutionContext, NeuralRxEngine, TensorDtype};
use zeph_iq::{
    CompletedSlot, CudaError, CudaGraphExec, CudaStream, InFlightSlot, OfdmGridShape, SlotPool, F16,
};

/// Error returned by [`TripleBufferedPipeline`] operations.
#[derive(Debug)]
pub enum PipelineError {
    /// Underlying CUDA stream, event, or DMA error.
    Cuda(CudaError),
    /// TensorRT engine or enqueue error.
    Trt(ClaspError),
    /// Invalid pipeline configuration (e.g., 0 streams or insufficient slot pool capacity).
    InvalidConfig(&'static str),
}

impl fmt::Display for PipelineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cuda(e) => write!(f, "pipeline CUDA error: {e}"),
            Self::Trt(e) => write!(f, "pipeline TensorRT error: {e}"),
            Self::InvalidConfig(msg) => write!(f, "invalid pipeline configuration: {msg}"),
        }
    }
}

impl std::error::Error for PipelineError {}

impl From<CudaError> for PipelineError {
    fn from(e: CudaError) -> Self {
        Self::Cuda(e)
    }
}

impl From<ClaspError> for PipelineError {
    fn from(e: ClaspError) -> Self {
        Self::Trt(e)
    }
}

/// Configuration for [`TripleBufferedPipeline`].
#[derive(Debug, Clone, Copy)]
pub struct PipelineConfig {
    /// Number of concurrent CUDA streams (3 for classic triple buffering; 1/2/4/8 for scaling studies).
    pub num_streams: usize,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self { num_streams: 3 }
    }
}

/// Completed slot output bundled with end-to-end slot latency measurement.
pub struct CompletedOutput<'pool> {
    /// Synchronized slot carrying zero-copy host-pinned LLR slice.
    pub slot: CompletedSlot<'pool>,
    /// Wall-clock latency from host I/Q ingestion start to D2H completion.
    pub latency: Duration,
    /// Index of the CUDA stream that executed this slot.
    pub stream_idx: usize,
}

/// Result of submitting one incoming slot to [`TripleBufferedPipeline::submit_slot`].
pub enum SubmitOutcome<'pool> {
    /// Slot was enqueued and the pipeline is still filling (no retired slot yet).
    Enqueued,
    /// Slot was enqueued and the oldest in-flight slot completed and was retired.
    EnqueuedAndRetired(CompletedOutput<'pool>),
    /// Pool had no free pinned slot; incoming frame was dropped (real-time backpressure).
    FrameDropped {
        /// Sequence number of the dropped frame.
        seq: u64,
    },
}

struct InFlightEntry<'pool> {
    slot: InFlightSlot<'pool>,
    submitted_at: Instant,
    stream_idx: usize,
}

/// Multi-stream pipelined neural receiver orchestrator.
///
/// Borrows `&'pool SlotPool` and `&'engine NeuralRxEngine`, guaranteeing at compile time
/// that neither the pinned/device memory pool nor the TensorRT engine can be destroyed
/// while any slot is in flight.
pub struct TripleBufferedPipeline<'pool, 'engine> {
    pool: &'pool SlotPool,
    streams: Vec<CudaStream>,
    contexts: Vec<ExecutionContext<'engine>>,
    slot_graphs: Vec<Option<CudaGraphExec>>,
    cuda_graphs_enabled: bool,
    in_flight: VecDeque<InFlightEntry<'pool>>,
    next_stream: usize,
    frames_submitted: u64,
    frames_completed: u64,
    frames_dropped: u64,
}

impl<'pool, 'engine> TripleBufferedPipeline<'pool, 'engine> {
    /// Construct a new pipelined orchestrator with `config.num_streams` independent
    /// CUDA streams and TensorRT execution contexts.
    pub fn new(
        pool: &'pool SlotPool,
        engine: &'engine NeuralRxEngine,
        config: PipelineConfig,
    ) -> Result<Self, PipelineError> {
        if config.num_streams == 0 {
            return Err(PipelineError::InvalidConfig("num_streams must be >= 1"));
        }
        if pool.capacity() < config.num_streams {
            return Err(PipelineError::InvalidConfig(
                "SlotPool capacity must be >= num_streams to sustain pipelining",
            ));
        }
        if pool.shape() != engine.shape() {
            return Err(PipelineError::InvalidConfig(
                "SlotPool OfdmGridShape must match NeuralRxEngine schema shape",
            ));
        }
        if TensorDtype::from(pool.dtype()) != engine.schema().dtype {
            return Err(PipelineError::InvalidConfig(
                "SlotPool SampleDtype must match NeuralRxEngine schema dtype",
            ));
        }

        let mut streams = Vec::with_capacity(config.num_streams);
        let mut contexts = Vec::with_capacity(config.num_streams);
        for _ in 0..config.num_streams {
            streams.push(CudaStream::new()?);
            contexts.push(engine.create_context()?);
        }

        let mut slot_graphs = Vec::with_capacity(pool.capacity());
        for _ in 0..pool.capacity() {
            slot_graphs.push(None);
        }

        Ok(Self {
            pool,
            streams,
            contexts,
            slot_graphs,
            cuda_graphs_enabled: false,
            in_flight: VecDeque::with_capacity(config.num_streams),
            next_stream: 0,
            frames_submitted: 0,
            frames_completed: 0,
            frames_dropped: 0,
        })
    }

    /// Capture one executable CUDA Graph (`[H2D -> TensorRT enqueueV3 -> D2H]`) per pre-allocated
    /// slot in `SlotPool`, collapsing steady-state per-slot CPU launch overhead into a single
    /// `cudaGraphLaunch` call.
    ///
    /// Must be called while the pipeline is idle (`in_flight` empty). Returns the number of
    /// captured per-slot CUDA graphs.
    pub fn capture_cuda_graphs(&mut self) -> Result<usize, PipelineError> {
        if !self.in_flight.is_empty() {
            return Err(PipelineError::InvalidConfig(
                "capture_cuda_graphs must be called when no slots are in flight",
            ));
        }
        let mut acquired = Vec::with_capacity(self.pool.capacity());
        while let Some(slot) = self.pool.try_acquire() {
            acquired.push(slot);
        }
        if acquired.is_empty() {
            return Err(PipelineError::InvalidConfig(
                "no free slots in SlotPool to capture CUDA graphs",
            ));
        }

        let mut captured_count = 0usize;
        for pinned in acquired {
            let slot_id = pinned.slot_id();
            let s_idx = slot_id % self.streams.len();
            let stream = &self.streams[s_idx];
            let ctx = &mut self.contexts[s_idx];

            // Warmup pass outside capture so TensorRT initializes cuBLAS/cuDNN workspace once.
            let mut warm = pinned.submit_h2d(stream)?;
            ctx.enqueue_slot(&mut warm, stream)?;
            warm.enqueue_d2h(stream)?;
            let done = warm.synchronize()?;
            let mut pinned_for_cap = Some(done.recycle());

            // Capture exact [H2D -> TRT enqueueV3 -> D2H] node graph for this slot's fixed pointers.
            let mut captured_slot_holder = None;
            let graph = stream.capture_slot_graph(slot_id, |cap_stream| -> Result<(), PipelineError> {
                let p = pinned_for_cap
                    .take()
                    .expect("pinned_for_cap present during capture");
                let mut inf = p.submit_h2d_for_capture(cap_stream)?;
                ctx.enqueue_slot(&mut inf, cap_stream)?;
                inf.enqueue_d2h_for_capture(cap_stream)?;
                captured_slot_holder = Some(inf);
                Ok(())
            })?;

            // Synchronize/drop the temporary InFlightSlot handle so the slot returns cleanly to the pool.
            if let Some(inf) = captured_slot_holder {
                let _ = inf.synchronize()?;
            }
            self.slot_graphs[slot_id] = Some(graph);
            captured_count += 1;
        }

        self.cuda_graphs_enabled = true;
        Ok(captured_count)
    }

    /// Returns `true` if per-slot CUDA Graph replay is currently active.
    #[must_use]
    pub const fn cuda_graphs_enabled(&self) -> bool {
        self.cuda_graphs_enabled
    }

    /// Configured OFDM resource grid geometry.
    #[must_use]
    pub fn shape(&self) -> OfdmGridShape {
        self.pool.shape()
    }

    /// Number of concurrent CUDA streams in this pipeline.
    #[must_use]
    pub fn num_streams(&self) -> usize {
        self.streams.len()
    }

    /// Total frames successfully submitted into the GPU pipeline.
    #[must_use]
    pub const fn frames_submitted(&self) -> u64 {
        self.frames_submitted
    }

    /// Total frames synchronized and retired back to the host.
    #[must_use]
    pub const fn frames_completed(&self) -> u64 {
        self.frames_completed
    }

    /// Total frames dropped due to pool exhaustion under real-time overload.
    #[must_use]
    pub const fn frames_dropped(&self) -> u64 {
        self.frames_dropped
    }

    /// Ingest one baseband slot into page-locked host memory via `fill_iq`, enqueue
    /// H2D -> TensorRT `enqueueV3` -> D2H on the next CUDA stream, and retire the oldest
    /// in-flight slot if the pipeline is at full depth.
    pub fn submit_slot<F>(
        &mut self,
        seq: u64,
        fill_iq: F,
    ) -> Result<SubmitOutcome<'pool>, PipelineError>
    where
        F: FnOnce(&mut [f32]),
    {
        // If pipeline is already at full stream depth, retire oldest slot first so its
        // pinned/device slot can be recycled cleanly if pool capacity == num_streams.
        let retired = if self.in_flight.len() >= self.streams.len() {
            Some(self.retire_oldest()?)
        } else {
            None
        };

        let Some(mut pinned) = self.pool.try_acquire() else {
            self.frames_dropped += 1;
            return Ok(SubmitOutcome::FrameDropped { seq });
        };

        let submitted_at = Instant::now();
        pinned.set_seq(seq);
        fill_iq(pinned.as_iq_mut_slice());

        let stream_idx = self.next_stream;
        self.next_stream = (self.next_stream + 1) % self.streams.len();
        let in_flight = self.dispatch_pinned(pinned, stream_idx)?;

        self.in_flight.push_back(InFlightEntry {
            slot: in_flight,
            submitted_at,
            stream_idx,
        });
        self.frames_submitted += 1;

        match retired {
            Some(out) => Ok(SubmitOutcome::EnqueuedAndRetired(out)),
            None => Ok(SubmitOutcome::Enqueued),
        }
    }

    /// Non-blocking harvest of all oldest in-flight slots whose CUDA events have already
    /// completed (`cudaEventQuery == cudaSuccess`), invoking `on_complete` for each.
    ///
    /// Returns the number of slots retired without blocking.
    pub fn drain_ready<F>(&mut self, mut on_complete: F) -> Result<usize, PipelineError>
    where
        F: FnMut(CompletedOutput<'pool>),
    {
        let mut count = 0usize;
        while let Some(front) = self.in_flight.front() {
            if !front.slot.is_ready() {
                break;
            }
            let out = self.retire_oldest()?;
            on_complete(out);
            count += 1;
        }
        Ok(count)
    }

    /// Open-loop real-time RAN slot ingestion (avoids coordinated omission).
    ///
    /// Unlike [`Self::submit_slot`], this method NEVER blocks waiting for the GPU.
    /// It first harvests any already-completed slots via [`Self::drain_ready`]. If all
    /// streams or pinned pool slots remain busy, the incoming frame is immediately dropped
    /// (`SubmitOutcome::FrameDropped`) so the caller can measure exact overload drop rates.
    pub fn try_submit_open_loop<F, C>(
        &mut self,
        seq: u64,
        scheduled_arrival: Instant,
        fill_iq: F,
        on_complete: C,
    ) -> Result<SubmitOutcome<'pool>, PipelineError>
    where
        F: FnOnce(&mut [f32]),
        C: FnMut(CompletedOutput<'pool>),
    {
        self.drain_ready(on_complete)?;

        if self.in_flight.len() >= self.streams.len() {
            self.frames_dropped += 1;
            return Ok(SubmitOutcome::FrameDropped { seq });
        }

        let Some(mut pinned) = self.pool.try_acquire() else {
            self.frames_dropped += 1;
            return Ok(SubmitOutcome::FrameDropped { seq });
        };

        pinned.set_seq(seq);
        fill_iq(pinned.as_iq_mut_slice());

        let stream_idx = self.next_stream;
        self.next_stream = (self.next_stream + 1) % self.streams.len();
        let in_flight = self.dispatch_pinned(pinned, stream_idx)?;

        self.in_flight.push_back(InFlightEntry {
            slot: in_flight,
            submitted_at: scheduled_arrival,
            stream_idx,
        });
        self.frames_submitted += 1;
        Ok(SubmitOutcome::Enqueued)
    }

    /// Closed-loop half-bandwidth FP16 slot submission into page-locked `F16` memory.
    pub fn submit_slot_f16<F>(
        &mut self,
        seq: u64,
        fill_iq: F,
    ) -> Result<SubmitOutcome<'pool>, PipelineError>
    where
        F: FnOnce(&mut [F16]),
    {
        let retired = if self.in_flight.len() >= self.streams.len() {
            Some(self.retire_oldest()?)
        } else {
            None
        };

        let Some(mut pinned) = self.pool.try_acquire() else {
            self.frames_dropped += 1;
            return Ok(SubmitOutcome::FrameDropped { seq });
        };

        let submitted_at = Instant::now();
        pinned.set_seq(seq);
        fill_iq(pinned.as_iq_f16_mut_slice());

        let stream_idx = self.next_stream;
        self.next_stream = (self.next_stream + 1) % self.streams.len();
        let in_flight = self.dispatch_pinned(pinned, stream_idx)?;

        self.in_flight.push_back(InFlightEntry {
            slot: in_flight,
            submitted_at,
            stream_idx,
        });
        self.frames_submitted += 1;

        match retired {
            Some(out) => Ok(SubmitOutcome::EnqueuedAndRetired(out)),
            None => Ok(SubmitOutcome::Enqueued),
        }
    }

    /// Open-loop real-time half-bandwidth FP16 slot submission (no blocking).
    pub fn try_submit_open_loop_f16<F, C>(
        &mut self,
        seq: u64,
        scheduled_arrival: Instant,
        fill_iq: F,
        on_complete: C,
    ) -> Result<SubmitOutcome<'pool>, PipelineError>
    where
        F: FnOnce(&mut [F16]),
        C: FnMut(CompletedOutput<'pool>),
    {
        self.drain_ready(on_complete)?;

        if self.in_flight.len() >= self.streams.len() {
            self.frames_dropped += 1;
            return Ok(SubmitOutcome::FrameDropped { seq });
        }

        let Some(mut pinned) = self.pool.try_acquire() else {
            self.frames_dropped += 1;
            return Ok(SubmitOutcome::FrameDropped { seq });
        };

        pinned.set_seq(seq);
        fill_iq(pinned.as_iq_f16_mut_slice());

        let stream_idx = self.next_stream;
        self.next_stream = (self.next_stream + 1) % self.streams.len();
        let in_flight = self.dispatch_pinned(pinned, stream_idx)?;

        self.in_flight.push_back(InFlightEntry {
            slot: in_flight,
            submitted_at: scheduled_arrival,
            stream_idx,
        });
        self.frames_submitted += 1;
        Ok(SubmitOutcome::Enqueued)
    }

    /// Synchronize and retire the oldest in-flight slot, if any.
    pub fn poll_retire(&mut self) -> Result<Option<CompletedOutput<'pool>>, PipelineError> {
        if self.in_flight.is_empty() {
            return Ok(None);
        }
        Ok(Some(self.retire_oldest()?))
    }

    /// Drain all remaining in-flight slots in FIFO order, invoking `on_complete` for each.
    pub fn flush<F>(&mut self, mut on_complete: F) -> Result<(), PipelineError>
    where
        F: FnMut(CompletedOutput<'pool>),
    {
        while !self.in_flight.is_empty() {
            let out = self.retire_oldest()?;
            on_complete(out);
        }
        Ok(())
    }

    fn dispatch_pinned(
        &mut self,
        pinned: zeph_iq::PinnedSlot<'pool>,
        stream_idx: usize,
    ) -> Result<InFlightSlot<'pool>, PipelineError> {
        let stream = &self.streams[stream_idx];
        let slot_id = pinned.slot_id();

        if self.cuda_graphs_enabled {
            if let Some(graph) = self.slot_graphs.get(slot_id).and_then(|g| g.as_ref()) {
                #[cfg(feature = "cuda-trt")]
                {
                    return Ok(pinned.launch_graph(graph, stream)?);
                }
                #[cfg(not(feature = "cuda-trt"))]
                {
                    // In mock-gpu mode, exercise the captured graph handle while also running
                    // deterministic mock host<->device compute for exact LLR parity tests.
                    let mut in_flight = pinned.submit_h2d(stream)?;
                    let ctx = &mut self.contexts[stream_idx];
                    ctx.enqueue_slot(&mut in_flight, stream)?;
                    in_flight.enqueue_d2h(stream)?;
                    let _ = graph.slot_id();
                    return Ok(in_flight);
                }
            }
        }

        let ctx = &mut self.contexts[stream_idx];
        let mut in_flight = pinned.submit_h2d(stream)?;
        ctx.enqueue_slot(&mut in_flight, stream)?;
        in_flight.enqueue_d2h(stream)?;
        Ok(in_flight)
    }

    fn retire_oldest(&mut self) -> Result<CompletedOutput<'pool>, PipelineError> {
        let entry = self
            .in_flight
            .pop_front()
            .expect("retire_oldest called on empty in_flight queue");
        let completed = entry.slot.synchronize()?;
        let latency = entry.submitted_at.elapsed();
        self.frames_completed += 1;
        Ok(CompletedOutput {
            slot: completed,
            latency,
            stream_idx: entry.stream_idx,
        })
    }
}
