// BorrowPHY — Apples-to-Apples C++17 TensorRT 10 Reference Baseline
//
// Matches `borrow-phy-core::TripleBufferedPipeline` and `borrow-phy-bench` 1-for-1:
// - Pre-allocated page-locked host buffers + device buffers (zero per-slot allocations)
// - Configurable N in {1, 2, 3, 4, 8} non-blocking CUDA streams & per-stream IExecutionContext
// - Same warmup, measurement window, steady_clock latency percentiles, and CSV output schema
//
// Build (mock-gpu on CPU):
//   g++ -std=c++17 -O3 -DBORROWPHY_MOCK_GPU baseline_rx.cpp -o baseline_rx_mock
// Build (CUDA + TensorRT 10 on GPU):
//   g++ -std=c++17 -O3 -DBORROWPHY_CUDA_TRT baseline_rx.cpp -I/usr/local/cuda/include -L/usr/local/cuda/lib64 -lnvinfer -lcudart -o baseline_rx_cuda

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#ifdef BORROWPHY_CUDA_TRT
#include <NvInfer.h>
#include <cuda_runtime_api.h>
#endif

struct GridShape {
    size_t batch = 1;
    size_t n_rx = 2;
    size_t n_sym = 14;
    size_t n_sc = 72;
    size_t bits = 4;

    size_t iq_len() const { return batch * (2 * n_rx) * n_sym * n_sc; }
    size_t llr_len() const { return batch * n_sym * n_sc * bits; }
};

static GridShape shape_from_profile(const std::string& profile) {
    if (profile == "compact") return {1, 2, 14, 72, 4};
    if (profile == "51rb") return {1, 4, 14, 612, 4};
    if (profile == "273rb") return {1, 4, 14, 3276, 6};
    std::cerr << "error: unknown profile '" << profile << "'\n";
    std::exit(1);
}

#ifdef BORROWPHY_CUDA_TRT
class TrtLogger final : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::fprintf(stderr, "[C++Baseline/TRT] %s\n", msg);
        }
    }
};

struct SlotMem {
    void* host_iq = nullptr;
    void* dev_iq = nullptr;
    void* dev_llr = nullptr;
    void* host_llr = nullptr;
    cudaEvent_t ev = nullptr;

    void init(size_t iq_bytes, size_t llr_bytes) {
        cudaHostAlloc(&host_iq, iq_bytes, cudaHostAllocDefault);
        cudaMalloc(&dev_iq, iq_bytes);
        cudaMalloc(&dev_llr, llr_bytes);
        cudaHostAlloc(&host_llr, llr_bytes, cudaHostAllocDefault);
        cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
    }

    void destroy() {
        if (ev) cudaEventDestroy(ev);
        if (host_iq) cudaFreeHost(host_iq);
        if (dev_iq) cudaFree(dev_iq);
        if (dev_llr) cudaFree(dev_llr);
        if (host_llr) cudaFreeHost(host_llr);
    }
};
#else
struct SlotMem {
    std::vector<float> host_iq;
    std::vector<float> dev_iq;
    std::vector<float> dev_llr;
    std::vector<float> host_llr;

    void init(size_t iq_len, size_t llr_len) {
        host_iq.assign(iq_len, 0.0f);
        dev_iq.assign(iq_len, 0.0f);
        dev_llr.assign(llr_len, 0.0f);
        host_llr.assign(llr_len, 0.0f);
    }

    void destroy() {}
};

static void mock_enqueue(const GridShape& g, const float* iq, float* llr) {
    const size_t plane = g.n_sym * g.n_sc;
    const size_t batch_iq_stride = (2 * g.n_rx) * plane;
    const float inv_n_rx = 1.0f / static_cast<float>(g.n_rx);

    for (size_t b = 0; b < g.batch; ++b) {
        const size_t iq_base = b * batch_iq_stride;
        for (size_t s = 0; s < g.n_sym; ++s) {
            for (size_t sc = 0; sc < g.n_sc; ++sc) {
                const size_t grid_off = s * g.n_sc + sc;
                float re_acc = 0.0f;
                float im_acc = 0.0f;
                for (size_t ant = 0; ant < g.n_rx; ++ant) {
                    re_acc += iq[iq_base + ant * plane + grid_off];
                    im_acc += iq[iq_base + (g.n_rx + ant) * plane + grid_off];
                }
                const float re = re_acc * inv_n_rx;
                const float im = im_acc * inv_n_rx;
                const size_t out_base = ((b * g.n_sym + s) * g.n_sc + sc) * g.bits;
                if (g.bits >= 1) llr[out_base] = 2.0f * re;
                if (g.bits >= 2) llr[out_base + 1] = 2.0f * im;
                if (g.bits >= 3) llr[out_base + 2] = 2.0f * (0.6324555f - std::fabs(re));
                if (g.bits >= 4) llr[out_base + 3] = 2.0f * (0.6324555f - std::fabs(im));
                for (size_t k = 4; k < g.bits; ++k) {
                    const float phase = (k % 2 == 0) ? re : im;
                    llr[out_base + k] = std::tanh(0.5f - std::fabs(phase));
                }
            }
        }
    }
}
#endif

int main(int argc, char** argv) {
    size_t num_streams = 3;
    size_t warmup_slots = 200;
    size_t measure_slots = 2000;
    int numerology = 1;
    std::string profile = "compact";
    std::string dtype = "f32";
    std::string engine_path;
    std::string csv_path;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "missing value for " << arg << "\n";
                std::exit(1);
            }
            return argv[++i];
        };
        if (arg == "--streams") num_streams = std::stoull(next());
        else if (arg == "--warmup") warmup_slots = std::stoull(next());
        else if (arg == "--slots") measure_slots = std::stoull(next());
        else if (arg == "--numerology") numerology = std::stoi(next());
        else if (arg == "--profile") profile = next();
        else if (arg == "--dtype") dtype = next();
        else if (arg == "--engine") engine_path = next();
        else if (arg == "--csv") csv_path = next();
    }

    const bool is_f16 = (dtype == "f16" || dtype == "fp16");
    const size_t elem_bytes = is_f16 ? 2 : 4;
    const GridShape shape = shape_from_profile(profile);
    const size_t iq_bytes = shape.iq_len() * elem_bytes;
    const size_t llr_bytes = shape.llr_len() * elem_bytes;
    const uint64_t slot_budget_us = (numerology == 2) ? 250 : 500;
    const size_t pool_size = num_streams + 1;

    std::vector<SlotMem> pool(pool_size);
#ifdef BORROWPHY_CUDA_TRT
    for (auto& s : pool) s.init(iq_bytes, llr_bytes);
    std::vector<uint8_t> template_iq_bytes(iq_bytes, 0x38);
#else
    (void)iq_bytes;
    (void)llr_bytes;
    for (auto& s : pool) s.init(shape.iq_len(), shape.llr_len());
    std::vector<float> template_iq(shape.iq_len());
    for (size_t i = 0; i < shape.iq_len(); ++i) {
        template_iq[i] = (static_cast<float>(i % 97) / 48.5f) - 1.0f;
    }
#endif

#ifdef BORROWPHY_CUDA_TRT
    if (engine_path.empty()) {
        std::cerr << "error: --engine <path> required in CUDA_TRT mode\n";
        return 1;
    }
    std::ifstream ef(engine_path, std::ios::binary | std::ios::ate);
    if (!ef) {
        std::cerr << "error: failed to open " << engine_path << "\n";
        return 1;
    }
    const size_t plan_size = static_cast<size_t>(ef.tellg());
    ef.seekg(0);
    std::vector<char> plan(plan_size);
    ef.read(plan.data(), static_cast<std::streamsize>(plan_size));

    TrtLogger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(logger));
    std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(plan.data(), plan.size()));
    if (!engine) {
        std::cerr << "error: deserializeCudaEngine failed\n";
        return 1;
    }

    std::vector<cudaStream_t> streams(num_streams);
    std::vector<std::unique_ptr<nvinfer1::IExecutionContext>> contexts;
    for (size_t i = 0; i < num_streams; ++i) {
        cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking);
        contexts.emplace_back(engine->createExecutionContext());
    }
#endif

    using Clock = std::chrono::steady_clock;
    struct InFlight {
        size_t slot_idx;
        Clock::time_point submitted_at;
    };

    auto run_burst = [&](size_t count, std::vector<uint64_t>* samples_ns) {
        std::deque<InFlight> q;
        size_t next_slot = 0;
        size_t next_stream = 0;

        auto retire_one = [&]() {
            auto entry = q.front();
            q.pop_front();
#ifdef BORROWPHY_CUDA_TRT
            cudaEventSynchronize(pool[entry.slot_idx].ev);
#endif
            if (samples_ns) {
                auto dt = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    Clock::now() - entry.submitted_at
                ).count();
                samples_ns->push_back(static_cast<uint64_t>(dt));
            }
        };

        for (size_t i = 0; i < count; ++i) {
            if (q.size() >= num_streams) retire_one();
            const size_t sid = next_slot;
            next_slot = (next_slot + 1) % pool_size;
            const size_t st = next_stream;
            next_stream = (next_stream + 1) % num_streams;

            auto t0 = Clock::now();
#ifdef BORROWPHY_CUDA_TRT
            std::memcpy(pool[sid].host_iq, template_iq_bytes.data(), iq_bytes);
            cudaMemcpyAsync(pool[sid].dev_iq, pool[sid].host_iq,
                            iq_bytes, cudaMemcpyHostToDevice, streams[st]);
            contexts[st]->setTensorAddress("iq_grid", pool[sid].dev_iq);
            contexts[st]->setTensorAddress("llrs", pool[sid].dev_llr);
            contexts[st]->enqueueV3(streams[st]);
            cudaMemcpyAsync(pool[sid].host_llr, pool[sid].dev_llr,
                            llr_bytes, cudaMemcpyDeviceToHost, streams[st]);
            cudaEventRecord(pool[sid].ev, streams[st]);
#else
            (void)st;
            std::memcpy(pool[sid].host_iq.data(), template_iq.data(), shape.iq_len() * sizeof(float));
            std::memcpy(pool[sid].dev_iq.data(), pool[sid].host_iq.data(), shape.iq_len() * sizeof(float));
            mock_enqueue(shape, pool[sid].dev_iq.data(), pool[sid].dev_llr.data());
            std::memcpy(pool[sid].host_llr.data(), pool[sid].dev_llr.data(), shape.llr_len() * sizeof(float));
#endif
            q.push_back({sid, t0});
        }
        while (!q.empty()) retire_one();
    };

    run_burst(warmup_slots, nullptr);

    std::vector<uint64_t> samples_ns;
    samples_ns.reserve(measure_slots);
    auto wall_start = Clock::now();
    run_burst(measure_slots, &samples_ns);
    double wall_sec = std::chrono::duration<double>(Clock::now() - wall_start).count();

    std::sort(samples_ns.begin(), samples_ns.end());
    auto at_q = [&](double q) -> double {
        size_t idx = static_cast<size_t>(std::ceil(q * static_cast<double>(samples_ns.size() - 1)));
        if (idx >= samples_ns.size()) idx = samples_ns.size() - 1;
        return static_cast<double>(samples_ns[idx]) / 1000.0;
    };

    double sum_ns = 0.0;
    size_t over_budget = 0;
    for (uint64_t v : samples_ns) {
        sum_ns += static_cast<double>(v);
        if (v > slot_budget_us * 1000ULL) ++over_budget;
    }

    const double min_us = static_cast<double>(samples_ns.front()) / 1000.0;
    const double mean_us = (sum_ns / static_cast<double>(samples_ns.size())) / 1000.0;
    const double p50_us = at_q(0.50);
    const double p90_us = at_q(0.90);
    const double p99_us = at_q(0.99);
    const double p999_us = at_q(0.999);
    const double max_us = static_cast<double>(samples_ns.back()) / 1000.0;
    const double jitter_us = p999_us - p50_us;
    const double slots_per_sec = static_cast<double>(samples_ns.size()) / wall_sec;
    const double mbps = (slots_per_sec * static_cast<double>(shape.llr_len())) / 1e6;
    const double miss_pct = static_cast<double>(over_budget) * 100.0 / static_cast<double>(samples_ns.size());

#ifdef BORROWPHY_CUDA_TRT
    const char* backend_short = is_f16 ? "cuda-trt-f16" : "cuda-trt";
    for (auto& st : streams) cudaStreamDestroy(st);
#else
    const char* backend_short = is_f16 ? "mock-gpu-f16" : "mock-gpu";
#endif
    for (auto& s : pool) s.destroy();

    std::printf("=== C++17 Reference Baseline Report ===\n");
    std::printf("  Backend            : %s\n", backend_short);
    std::printf("  Grid profile       : %s\n", profile.c_str());
    std::printf("  Concurrent streams : %zu\n", num_streams);
    std::printf("  Measured slots     : %zu\n", samples_ns.size());
    std::printf("  Throughput         : %.1f slots/sec | %.2f Mbps (coded LLR)\n", slots_per_sec, mbps);
    std::printf("  Latency (us)       : Min=%.2f | Mean=%.2f | P50=%.2f | P90=%.2f | P99=%.2f | P99.9=%.2f | Max=%.2f\n",
                min_us, mean_us, p50_us, p90_us, p99_us, p999_us, max_us);
    std::printf("  Tail jitter (us)   : %.2f (P99.9 - P50)\n", jitter_us);
    std::printf("  Deadline misses    : %zu (%.3f%%)\n", over_budget, miss_pct);

    if (!csv_path.empty()) {
        std::ifstream check(csv_path);
        bool write_header = !check.good() || check.peek() == std::ifstream::traits_type::eof();
        check.close();
        std::ofstream out(csv_path, std::ios::app);
        if (write_header) {
            out << "runtime,backend,profile,streams,slots,numerology,slots_per_sec,mbps,min_us,mean_us,p50_us,p90_us,p99_us,p999_us,max_us,jitter_us,deadline_miss_pct,drop_rate_pct\n";
        }
        out << "cpp," << backend_short << "," << profile << "," << num_streams << ","
            << samples_ns.size() << "," << numerology << ","
            << slots_per_sec << "," << mbps << ","
            << min_us << "," << mean_us << "," << p50_us << "," << p90_us << ","
            << p99_us << "," << p999_us << "," << max_us << "," << jitter_us << ","
            << miss_pct << ",0.0000\n";
    }
    return 0;
}
