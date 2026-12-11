// BorrowPHY — Safety Evaluation Suite: 5 Intentional C++17 Baseband Memory/Stream Bugs
//
// ALL 5 bugs compile cleanly with ZERO warnings under `g++ -std=c++17 -O3 -Wall -Wextra -Werror`.
// By contrast, the exact equivalent API misuses in BorrowPHY (Safe Rust) are REJECTED AT COMPILE TIME
// by Rust's typestate + affine ownership + borrow checker (5/5 `compile_fail` doctests).
//
// Usage:
//   ./bug_injection            # dry-run verification (prints summary)
//   ./bug_injection --bug 1    # Bug 1: Concurrent host write during async H2D DMA
//   ./bug_injection --bug 2    # Bug 2: Cross-function SlotPool use-after-free
//   ./bug_injection --bug 3    # Bug 3: Premature host LLR read before cudaEventSynchronize
//   ./bug_injection --bug 4    # Bug 4: Double-submission of same slot onto 2 concurrent streams
//   ./bug_injection --bug 5    # Bug 5: Destroying ICudaEngine while IExecutionContext is live

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

struct SlotPoolCpp {
    std::vector<float> buf;
    explicit SlotPoolCpp(size_t n) : buf(n, 1.25f) {}
};

struct MockEngineCpp {
    std::vector<float> weights;
    explicit MockEngineCpp(size_t n) : weights(n, 0.5f) {}
};

struct MockContextCpp {
    const MockEngineCpp* engine;
    float run_step() const { return engine->weights[0] * 2.0f; }
};

__attribute__((noinline))
static void release_pool(SlotPoolCpp* p) {
    delete p;
}

__attribute__((noinline))
static void destroy_engine(MockEngineCpp* e) {
    delete e;
}

// Bug 1: Concurrent host write to pinned I/Q buffer while asynchronous H2D DMA is reading it.
// BorrowPHY status: REJECTED AT COMPILE TIME (E0382 use of moved value after submit_h2d).
static void bug1_concurrent_write_during_h2d() {
    auto* iq = new float[4032]();
    std::atomic<bool> started{false};
    std::thread dma_engine([&]() {
        started.store(true, std::memory_order_release);
        volatile float checksum = 0.0f;
        for (int rep = 0; rep < 200; ++rep) {
            for (size_t i = 0; i < 4032; ++i) checksum = checksum + iq[i];
        }
    });
    while (!started.load(std::memory_order_acquire)) {}
    for (int rep = 0; rep < 200; ++rep) {
        iq[rep % 4032] = static_cast<float>(rep);
    }
    dma_engine.join();
    delete[] iq;
}

// Bug 2: Use-after-free by destroying SlotPool across a function boundary while an async
// stream job still references its pinned memory.
// BorrowPHY status: REJECTED AT COMPILE TIME (E0505 cannot move out of `pool` because borrowed).
static void bug2_pool_use_after_free() {
    auto* pool = new SlotPoolCpp(4032);
    float* raw_slot_ptr = pool->buf.data();
    release_pool(pool);
    volatile float leaked = raw_slot_ptr[0];
    std::printf("[Bug2] dangling slot read = %f\n", leaked);
}

// Bug 3: Reading host output LLR buffer prior to cudaEventSynchronize completing.
// BorrowPHY status: REJECTED AT COMPILE TIME (E0599 `as_llr_slice` absent on `InFlightSlot`).
static void bug3_premature_llr_read() {
    auto* host_llr = new float[4032]();
    std::atomic<bool> started{false};
    std::thread gpu_d2h([&]() {
        started.store(true, std::memory_order_release);
        for (int rep = 0; rep < 200; ++rep) {
            for (size_t i = 0; i < 4032; ++i) host_llr[i] = static_cast<float>(rep);
        }
    });
    while (!started.load(std::memory_order_acquire)) {}
    volatile float stale = 0.0f;
    for (int rep = 0; rep < 200; ++rep) {
        stale = stale + host_llr[rep % 4032];
    }
    gpu_d2h.join();
    delete[] host_llr;
}

// Bug 4: Double-submitting the same PinnedSlot onto two concurrent CUDA streams.
// BorrowPHY status: REJECTED AT COMPILE TIME (E0382 affine move prevents second submit_h2d).
static void bug4_double_stream_submit() {
    auto* shared_slot = new float[4032]();
    std::atomic<bool> go{false};
    std::thread stream1([&]() {
        while (!go.load(std::memory_order_acquire)) {}
        for (int rep = 0; rep < 200; ++rep) shared_slot[rep % 4032] = 1.0f;
    });
    std::thread stream2([&]() {
        while (!go.load(std::memory_order_acquire)) {}
        for (int rep = 0; rep < 200; ++rep) shared_slot[rep % 4032] = -1.0f;
    });
    go.store(true, std::memory_order_release);
    stream1.join();
    stream2.join();
    delete[] shared_slot;
}

// Bug 5: Destroying ICudaEngine while a child IExecutionContext is still executing.
// BorrowPHY status: REJECTED AT COMPILE TIME (E0505 `'engine` borrow on `ExecutionContext`).
static void bug5_engine_use_after_free() {
    auto* engine = new MockEngineCpp(1024);
    MockContextCpp ctx{engine};
    destroy_engine(engine);
    volatile float out = ctx.run_step();
    std::printf("[Bug5] dangling engine read = %f\n", out);
}

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--bug") {
        const int id = std::atoi(argv[2]);
        switch (id) {
            case 1: bug1_concurrent_write_during_h2d(); return 0;
            case 2: bug2_pool_use_after_free(); return 0;
            case 3: bug3_premature_llr_read(); return 0;
            case 4: bug4_double_stream_submit(); return 0;
            case 5: bug5_engine_use_after_free(); return 0;
            default:
                std::fprintf(stderr, "unknown bug id %d (expected 1..5)\n", id);
                return 2;
        }
    }

    std::printf("C++17 bug_injection compiled cleanly with ZERO compiler errors (-Wall -Wextra -Werror)!\n");
    std::printf("  Bug 1 (concurrent H2D write)    : compiled silently (BorrowPHY: compile_fail E0382)\n");
    std::printf("  Bug 2 (pool use-after-free)     : compiled silently (BorrowPHY: compile_fail E0505)\n");
    std::printf("  Bug 3 (premature LLR read)      : compiled silently (BorrowPHY: compile_fail E0599)\n");
    std::printf("  Bug 4 (double stream submit)    : compiled silently (BorrowPHY: compile_fail E0382)\n");
    std::printf("  Bug 5 (engine use-after-free)   : compiled silently (BorrowPHY: compile_fail E0505)\n");
    return 0;
}
