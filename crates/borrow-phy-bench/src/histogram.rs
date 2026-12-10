//! Zero-dependency high-dynamic-range latency histogram for tail-jitter benchmarking.

/// Exact-percentile latency recorder storing nanosecond samples.
///
/// Pre-allocates capacity upfront so recording on the benchmark hot path performs
/// zero heap allocations.
pub struct LatencyHistogram {
    samples_ns: Vec<u64>,
    sum_ns: u128,
}

/// Summary statistics extracted from [`LatencyHistogram`].
#[derive(Debug, Clone, Copy)]
pub struct LatencySummary {
    /// Total recorded samples.
    pub count: usize,
    /// Minimum observed latency in microseconds.
    pub min_us: f64,
    /// Arithmetic mean latency in microseconds.
    pub mean_us: f64,
    /// Median (50th percentile) latency in microseconds.
    pub p50_us: f64,
    /// 90th percentile latency in microseconds.
    pub p90_us: f64,
    /// 99th percentile latency in microseconds.
    pub p99_us: f64,
    /// 99.9th percentile latency in microseconds.
    pub p999_us: f64,
    /// Maximum observed latency in microseconds.
    pub max_us: f64,
    /// Tail jitter (`P99.9 - P50`) in microseconds.
    pub tail_jitter_us: f64,
}

impl LatencyHistogram {
    /// Allocate a histogram with reserved capacity for `expected_samples`.
    #[must_use]
    pub fn with_capacity(expected_samples: usize) -> Self {
        Self {
            samples_ns: Vec::with_capacity(expected_samples),
            sum_ns: 0,
        }
    }

    /// Record a single latency observation in nanoseconds.
    #[inline]
    pub fn record_ns(&mut self, ns: u64) {
        self.samples_ns.push(ns);
        self.sum_ns += u128::from(ns);
    }

    /// Count how many recorded samples exceeded `budget_ns`.
    #[must_use]
    pub fn count_over_budget(&self, budget_ns: u64) -> usize {
        self.samples_ns.iter().filter(|&&v| v > budget_ns).count()
    }

    /// Compute exact percentile summary statistics.
    #[must_use]
    pub fn summarize(&mut self) -> LatencySummary {
        let count = self.samples_ns.len();
        if count == 0 {
            return LatencySummary {
                count: 0,
                min_us: 0.0,
                mean_us: 0.0,
                p50_us: 0.0,
                p90_us: 0.0,
                p99_us: 0.0,
                p999_us: 0.0,
                max_us: 0.0,
                tail_jitter_us: 0.0,
            };
        }
        self.samples_ns.sort_unstable();
        let at_q = |q: f64| -> f64 {
            let idx = ((q * (count.saturating_sub(1) as f64)).ceil() as usize).min(count - 1);
            (self.samples_ns[idx] as f64) / 1_000.0
        };
        let p50_us = at_q(0.50);
        let p999_us = at_q(0.999);
        LatencySummary {
            count,
            min_us: (self.samples_ns[0] as f64) / 1_000.0,
            mean_us: (self.sum_ns as f64) / (count as f64) / 1_000.0,
            p50_us,
            p90_us: at_q(0.90),
            p99_us: at_q(0.99),
            p999_us,
            max_us: (self.samples_ns[count - 1] as f64) / 1_000.0,
            tail_jitter_us: p999_us - p50_us,
        }
    }
}
