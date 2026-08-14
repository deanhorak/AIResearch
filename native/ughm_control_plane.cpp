#include <torch/extension.h>

#include <vector>

std::vector<torch::Tensor> select_events_cuda(
    const torch::Tensor& utility, const torch::Tensor& uncertainty,
    const torch::Tensor& failure, const torch::Tensor& write,
    double threshold);

std::vector<torch::Tensor> select_events(
    const torch::Tensor& utility, const torch::Tensor& uncertainty,
    const torch::Tensor& failure, const torch::Tensor& write,
    double threshold) {
    TORCH_CHECK(utility.is_cuda(), "utility must be a CUDA tensor");
    TORCH_CHECK(utility.scalar_type() == torch::kFloat32,
                "control signals must be float32");
    TORCH_CHECK(utility.sizes() == uncertainty.sizes() &&
                    utility.sizes() == failure.sizes() &&
                    utility.sizes() == write.sizes(),
                "control signals must have identical shapes");
    return select_events_cuda(utility, uncertainty, failure, write, threshold);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("select_events", &select_events,
               "Select utility control events on CUDA");
}
