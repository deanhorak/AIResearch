// Standalone Phase-8 CUDA control-plane probe.
//
// This validates the event-selection kernel against its scalar CPU reference
// and measures the kernel with CUDA events.  It is deliberately not reported
// as the plan's G8 success: it is a control-plane microbenchmark, not a
// complete integrated language-model/SNNFrame speedup.

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {

struct Event {
    std::uint8_t kind;
    float score;
    std::uint8_t active;
};

__device__ __forceinline__ Event select_event(float utility, float uncertainty,
                                               float failure, float write,
                                               float threshold) {
    Event event{0, 0.0F, 0};
    if (failure > threshold) {
        event.kind = 2;
        event.score = failure;
        event.active = 1;
    } else if (write > threshold) {
        event.kind = 3;
        event.score = write;
        event.active = 1;
    } else if (uncertainty > threshold) {
        event.kind = 1;
        event.score = uncertainty;
        event.active = 1;
    } else if (utility > threshold) {
        event.kind = 0;
        event.score = utility;
        event.active = 1;
    }
    return event;
}

__global__ void select_events_kernel(const float* utility, const float* uncertainty,
                                     const float* failure, const float* write,
                                     Event* output, std::size_t count,
                                     float threshold) {
    const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) {
        output[index] = select_event(utility[index], uncertainty[index],
                                     failure[index], write[index], threshold);
    }
}

Event cpu_select_event(float utility, float uncertainty, float failure,
                       float write, float threshold) {
    Event event{0, 0.0F, 0};
    if (failure > threshold) {
        event.kind = 2;
        event.score = failure;
        event.active = 1;
    } else if (write > threshold) {
        event.kind = 3;
        event.score = write;
        event.active = 1;
    } else if (uncertainty > threshold) {
        event.kind = 1;
        event.score = uncertainty;
        event.active = 1;
    } else if (utility > threshold) {
        event.kind = 0;
        event.score = utility;
        event.active = 1;
    }
    return event;
}

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        std::cerr << operation << ": " << cudaGetErrorString(status) << '\n';
        std::exit(2);
    }
}

}  // namespace

int main() {
    constexpr std::size_t count = 1U << 20;
    constexpr int repeats = 200;
    constexpr float threshold = 0.72F;
    constexpr int block_size = 256;
    const std::size_t bytes = count * sizeof(float);
    std::vector<float> utility(count), uncertainty(count), failure(count), write(count);
    for (std::size_t i = 0; i < count; ++i) {
        const float x = static_cast<float>(i) * 0.001F;
        utility[i] = 0.5F + 0.5F * std::sin(x);
        uncertainty[i] = 0.5F + 0.5F * std::cos(x * 0.73F);
        failure[i] = 0.5F + 0.5F * std::sin(x * 1.31F + 0.4F);
        write[i] = 0.5F + 0.5F * std::cos(x * 1.77F + 0.9F);
    }

    std::vector<Event> cpu_output(count), cuda_output(count);
    for (std::size_t i = 0; i < count; ++i) {
        cpu_output[i] = cpu_select_event(utility[i], uncertainty[i], failure[i],
                                         write[i], threshold);
    }
    const auto cpu_begin = std::chrono::steady_clock::now();
    for (int repeat = 0; repeat < repeats; ++repeat) {
        for (std::size_t i = 0; i < count; ++i) {
            cpu_output[i] = cpu_select_event(utility[i], uncertainty[i], failure[i],
                                             write[i], threshold);
        }
    }
    const auto cpu_end = std::chrono::steady_clock::now();
    const double cpu_ms = std::chrono::duration<double, std::milli>(cpu_end - cpu_begin).count() /
                          static_cast<double>(repeats);

    float *d_utility = nullptr, *d_uncertainty = nullptr, *d_failure = nullptr, *d_write = nullptr;
    Event* d_output = nullptr;
    check_cuda(cudaMalloc(&d_utility, bytes), "cudaMalloc utility");
    check_cuda(cudaMalloc(&d_uncertainty, bytes), "cudaMalloc uncertainty");
    check_cuda(cudaMalloc(&d_failure, bytes), "cudaMalloc failure");
    check_cuda(cudaMalloc(&d_write, bytes), "cudaMalloc write");
    check_cuda(cudaMalloc(&d_output, count * sizeof(Event)), "cudaMalloc output");
    check_cuda(cudaMemcpy(d_utility, utility.data(), bytes, cudaMemcpyHostToDevice), "copy utility");
    check_cuda(cudaMemcpy(d_uncertainty, uncertainty.data(), bytes, cudaMemcpyHostToDevice), "copy uncertainty");
    check_cuda(cudaMemcpy(d_failure, failure.data(), bytes, cudaMemcpyHostToDevice), "copy failure");
    check_cuda(cudaMemcpy(d_write, write.data(), bytes, cudaMemcpyHostToDevice), "copy write");

    const int grid_size = static_cast<int>((count + block_size - 1) / block_size);
    for (int warmup = 0; warmup < 20; ++warmup) {
        select_events_kernel<<<grid_size, block_size>>>(d_utility, d_uncertainty, d_failure,
                                                        d_write, d_output, count, threshold);
    }
    check_cuda(cudaGetLastError(), "warmup kernel");
    check_cuda(cudaDeviceSynchronize(), "warmup synchronize");
    cudaEvent_t start, stop;
    check_cuda(cudaEventCreate(&start), "cudaEventCreate start");
    check_cuda(cudaEventCreate(&stop), "cudaEventCreate stop");
    check_cuda(cudaEventRecord(start), "cudaEventRecord start");
    for (int repeat = 0; repeat < repeats; ++repeat) {
        select_events_kernel<<<grid_size, block_size>>>(d_utility, d_uncertainty, d_failure,
                                                        d_write, d_output, count, threshold);
    }
    check_cuda(cudaEventRecord(stop), "cudaEventRecord stop");
    check_cuda(cudaEventSynchronize(stop), "cudaEventSynchronize stop");
    float elapsed_ms = 0.0F;
    check_cuda(cudaEventElapsedTime(&elapsed_ms, start, stop), "cudaEventElapsedTime");
    check_cuda(cudaMemcpy(cuda_output.data(), d_output, count * sizeof(Event),
                          cudaMemcpyDeviceToHost), "copy output");

    std::size_t mismatches = 0;
    std::size_t active_events = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const bool same = cpu_output[i].kind == cuda_output[i].kind &&
                          cpu_output[i].active == cuda_output[i].active &&
                          std::fabs(cpu_output[i].score - cuda_output[i].score) <= 1e-6F;
        mismatches += static_cast<std::size_t>(!same);
        active_events += cuda_output[i].active;
    }
    const double cuda_ms = static_cast<double>(elapsed_ms) / static_cast<double>(repeats);
    std::cout << "{\"events\":" << count
              << ",\"active_events\":" << active_events
              << ",\"repeats\":" << repeats
              << ",\"cpu_ms_per_pass\":" << cpu_ms
              << ",\"cuda_ms_per_pass\":" << cuda_ms
              << ",\"speedup\":" << cpu_ms / std::max(cuda_ms, 1e-12)
              << ",\"mismatches\":" << mismatches
              << ",\"numerical_match\":" << (mismatches == 0 ? "true" : "false")
              << ",\"profiler_timing\":true}\n";

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_utility);
    cudaFree(d_uncertainty);
    cudaFree(d_failure);
    cudaFree(d_write);
    cudaFree(d_output);
    return mismatches == 0 ? 0 : 1;
}
