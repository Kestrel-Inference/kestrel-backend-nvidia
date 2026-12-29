/* Device-side MoE routing ring kernels for the optional
 * "qwen4.moe.ring" extension: publish the router's selection into one mapped
 * flight lane, wait on that lane's answer word (with a host-pulse liveness
 * check), and answer a step from the device after asynchronously uploaded slot
 * tables. Every kernel reads the launch step from the lane's SLOT_LAUNCH word,
 * which the host stores before launching, so a captured graph always carries
 * the current step without changing its parameters. */

#include "kernels.h"
#include "kestrel_qwen4_moe_ring_ext_v1.h"

#include <cuda_runtime.h>

namespace kestrel_nvidia {

namespace {

/* System-scope word ordering: mapped host memory is written by the host and
 * read by the device (and the other way round), each word by one side at a
 * time, so acquire loads and release stores at system scope are the protocol. */
__device__ __forceinline__ unsigned long long load_acquire_sys(
    const unsigned long long* ptr) {
    unsigned long long value = 0;
    asm volatile("ld.acquire.sys.u64 %0, [%1];"
                 : "=l"(value)
                 : "l"(ptr)
                 : "memory");
    return value;
}

__device__ __forceinline__ void store_release_sys(unsigned long long* ptr,
                                                  unsigned long long value) {
    asm volatile("st.release.sys.u64 [%0], %1;"
                 :
                 : "l"(ptr), "l"(value)
                 : "memory");
}

/* Host-pulse liveness bound: the heartbeat counter the host thread advances
 * every PULSE_MS. If the sampled pulse has not changed for this many samples
 * the host is gone or wedged. */
constexpr unsigned long long kPulseSpins = KESTREL_MOE_RING_PULSE_SPINS;

/* One thread per entry: copy the selected expert ids and probabilities into
 * the lane's mapped payload, clear the lane's violation word, then release
 * `step` into SLOT_REQUEST. The release store is the last write, so the host
 * answers only after every payload word is visible. */
__global__ void moe_ring_publish_kernel(
    const uint32_t* __restrict__ selected_idx,
    const float* __restrict__ selected_prob,
    int32_t* __restrict__ ids,
    float* __restrict__ prob,
    const unsigned long long* __restrict__ launch,
    unsigned long long* __restrict__ request,
    uint32_t* __restrict__ violated,
    uint32_t entries) {
    for (uint32_t i = threadIdx.x; i < entries; i += blockDim.x) {
        ids[i] = static_cast<int32_t>(selected_idx[i]);
        prob[i] = selected_prob[i];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned long long step = load_acquire_sys(launch);
        *violated = 0u;
        store_release_sys(request, step);
    }
}

/* Single-thread bounded wait on one flight lane. Reads the launch step from
 * SLOT_LAUNCH, returns when the lane is not asking for that step (request !=
 * step), when `answer` equals `step` or `step | ANSWER_FAILED`, or when the
 * host heartbeat stops moving for kPulseSpins samples. On expiry the kernel
 * records the step in SLOT_EXPIRED and returns without touching the answer:
 * the host re-runs the step from accepted state and the captured graph keeps
 * no state from the abandoned attempt. */
__global__ void moe_ring_wait_kernel(
    const unsigned long long* launch,
    const unsigned long long* request,
    const unsigned long long* answer,
    const volatile uint32_t* pulse,
    unsigned long long* expired,
    uint32_t* violated) {
    const unsigned long long step = load_acquire_sys(launch);
    const unsigned long long want_failed =
        step | KESTREL_MOE_RING_ANSWER_FAILED;
    uint32_t last_pulse = *pulse;
    unsigned long long unchanged = 0;
    for (;;) {
        if (load_acquire_sys(request) != step) {
            return;
        }
        const unsigned long long seen = load_acquire_sys(answer);
        if (seen == step || seen == want_failed) {
            __threadfence_system();
            return;
        }
        const uint32_t now = *pulse;
        if (now == last_pulse) {
            ++unchanged;
            if (unchanged >= kPulseSpins) {
                *expired = step;
                __threadfence_system();
                return;
            }
        } else {
            last_pulse = now;
            unchanged = 0;
        }
        __nanosleep(64);
    }
}

/* Device-side answer: ordered after earlier operations on the same stream
 * (the slot-table uploads). The release store makes both the word and those
 * uploads visible to the waiting kernel's acquire load. A failed step is
 * written as `step | ANSWER_FAILED`. */
__global__ void moe_ring_raise_kernel(unsigned long long* answer,
                                      const unsigned long long* launch,
                                      uint32_t failed) {
    const unsigned long long step = load_acquire_sys(launch);
    const unsigned long long value =
        failed != 0 ? (step | KESTREL_MOE_RING_ANSWER_FAILED) : step;
    store_release_sys(answer, value);
}

}  // namespace

KestrelStatus launch_moe_ring_publish(
    const uint32_t* selected_idx,
    const float* selected_prob,
    int32_t* ids,
    float* prob,
    const unsigned long long* launch,
    unsigned long long* request,
    uint32_t* violated,
    uint32_t entries,
    cudaStream_t stream) {
    if (entries == 0) {
        return KESTREL_OK;
    }
    if (selected_idx == nullptr || selected_prob == nullptr ||
        ids == nullptr || prob == nullptr || launch == nullptr ||
        request == nullptr || violated == nullptr) {
        return KESTREL_ERR_INTERNAL;
    }
    const unsigned threads = entries < 256u ? entries : 256u;
    moe_ring_publish_kernel<<<1, threads, 0, stream>>>(
        selected_idx, selected_prob, ids, prob, launch, request, violated,
        entries);
    return check_kernel_launch();
}

KestrelStatus launch_moe_ring_wait(const unsigned long long* launch,
                                   const unsigned long long* request,
                                   const unsigned long long* answer,
                                   const uint32_t* pulse,
                                   unsigned long long* expired,
                                   uint32_t* violated,
                                   cudaStream_t stream) {
    if (launch == nullptr || request == nullptr || answer == nullptr ||
        pulse == nullptr || expired == nullptr || violated == nullptr) {
        return KESTREL_ERR_INVALID_ARG;
    }
    moe_ring_wait_kernel<<<1, 1, 0, stream>>>(
        launch, request, answer, pulse, expired, violated);
    return check_kernel_launch();
}

KestrelStatus launch_moe_ring_raise(unsigned long long* answer,
                                    const unsigned long long* launch,
                                    uint32_t failed,
                                    cudaStream_t stream) {
    if (answer == nullptr || launch == nullptr) {
        return KESTREL_ERR_INVALID_ARG;
    }
    moe_ring_raise_kernel<<<1, 1, 0, stream>>>(answer, launch, failed);
    return check_kernel_launch();
}

}  // namespace kestrel_nvidia
