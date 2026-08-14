#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>

#include <cstdint>
#include <vector>

namespace {

struct Event {
    std::uint8_t kind;
    std::uint8_t active;
    float score;
};

__device__ __forceinline__ Event select_event(
    float utility, float uncertainty, float failure, float write,
    float threshold) {
    Event event{0, 0, 0.0F};
    if (failure > threshold) {
        event.kind = 2;
        event.active = 1;
        event.score = failure;
    } else if (write > threshold) {
        event.kind = 3;
        event.active = 1;
        event.score = write;
    } else if (uncertainty > threshold) {
        event.kind = 1;
        event.active = 1;
        event.score = uncertainty;
    } else if (utility > threshold) {
        event.kind = 0;
        event.active = 1;
        event.score = utility;
    }
    return event;
}

__global__ void select_events_kernel(
    const float* utility, const float* uncertainty, const float* failure,
    const float* write, std::uint8_t* kind, std::uint8_t* active,
    float* score, std::size_t count, float threshold) {
    const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const Event event = select_event(utility[index], uncertainty[index],
                                     failure[index], write[index], threshold);
    kind[index] = event.kind;
    active[index] = event.active;
    score[index] = event.score;
}

}  // namespace

std::vector<torch::Tensor> select_events_cuda(
    const torch::Tensor& utility, const torch::Tensor& uncertainty,
    const torch::Tensor& failure, const torch::Tensor& write,
    double threshold) {
    const auto options_u8 = utility.options().dtype(torch::kUInt8);
    auto kind = torch::empty(utility.sizes(), options_u8);
    auto active = torch::empty(utility.sizes(), options_u8);
    auto score = torch::empty_like(utility);
    const auto count = static_cast<std::size_t>(utility.numel());
    constexpr int block_size = 256;
    const int grid_size = static_cast<int>((count + block_size - 1) / block_size);
    select_events_kernel<<<grid_size, block_size>>>(
        utility.data_ptr<float>(), uncertainty.data_ptr<float>(),
        failure.data_ptr<float>(), write.data_ptr<float>(),
        kind.data_ptr<std::uint8_t>(), active.data_ptr<std::uint8_t>(),
        score.data_ptr<float>(), count, static_cast<float>(threshold));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {kind, active, score};
}
