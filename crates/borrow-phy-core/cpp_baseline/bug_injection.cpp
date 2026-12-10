// BorrowPHY — Safety Evaluation Suite: Intentional C++ Baseband Memory/Stream Bugs
//
// All three bugs below COMPILE CLEANLY in C++17 (even with -Wall -Wextra -Werror!),
// whereas the exact equivalent patterns are REJECTED AT COMPILE TIME by BorrowPHY's
// Rust typestate & borrow-checker API (`zeph-iq` + `clasp-rx` compile_fail doctests).

#include <atomic>
#include <cstdio>
#include <thread>
#include <vector>

struct MockAsyncSlot {
    float* host_iq;
    float* host_llr;
    size_t len;
};

// Bug 1: Concurrent host write to pinned I/Q buffer while asynchronous H2D DMA is reading it.
// BorrowPHY status: REJECTED AT COMPILE TIME (E0382 use of moved value after submit_h2d).
void bug1_concurrent_write_during_h2d(bool trigger_race) {
    auto* iq = new float[4032]();
    std::thread dma_engine([iq]() {
        float checksum = 0.0f;
        for (size_t i = 0; i < 4032; ++i) checksum += iq[i];
        (void)checksum;
    });
    if (trigger_race) {
        // Silent data race with in-flight DMA reader!
        iq[0] = 999.0f;
    }
    dma_engine.join();
    delete[] iq;
}

struct SlotPoolCpp {
    std::vector<float> buf;
    explicit SlotPoolCpp(size_t n) : buf(n, 0.0f) {}
};

__attribute__((noinline))
static void release_pool(SlotPoolCpp* p) {
    delete p;
}

// Bug 2: Use-after-free by destroying the buffer pool across a function boundary while an
// async stream handle still references its memory.
// BorrowPHY status: REJECTED AT COMPILE TIME (E0505 cannot move out of `pool` because it is borrowed).
void bug2_pool_use_after_free(bool trigger_uaf) {
    auto* pool = new SlotPoolCpp(4032);
    float* raw_slot_ptr = pool->buf.data();
    if (trigger_uaf) {
        release_pool(pool);
        // Dangling pointer dereference: compiles silently even with -Wall -Wextra -Werror!
        std::printf("[Bug2] dangling read = %f\n", raw_slot_ptr[0]);
        return;
    }
    release_pool(pool);
}

// Bug 3: Reading output LLR buffer before CUDA event synchronization completes.
// BorrowPHY status: REJECTED AT COMPILE TIME (E0599 `as_llr_slice` does not exist on `InFlightSlot`).
void bug3_premature_llr_read() {
    std::vector<float> host_llr(4032, 0.0f);
    std::atomic<bool> d2h_done{false};
    std::thread gpu_d2h([&]() {
        for (size_t i = 0; i < host_llr.size(); ++i) host_llr[i] = 1.5f;
        d2h_done.store(true, std::memory_order_release);
    });
    // Compiles silently: host reads stale/partial LLR before synchronization!
    float stale_llr = host_llr[0];
    (void)stale_llr;
    gpu_d2h.join();
}

int main() {
    std::printf("C++17 bug_injection compiled cleanly with ZERO compiler errors!\n");
    std::printf("  Bug 1 (concurrent H2D write) : compiled silently (BorrowPHY: compile_fail)\n");
    std::printf("  Bug 2 (pool use-after-free)  : compiled silently (BorrowPHY: compile_fail)\n");
    std::printf("  Bug 3 (premature LLR read)   : compiled silently (BorrowPHY: compile_fail)\n");
    bug1_concurrent_write_during_h2d(false);
    bug2_pool_use_after_free(false);
    return 0;
}
