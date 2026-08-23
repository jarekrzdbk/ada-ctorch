#include <ada-shadow-dataset.hpp>
#include <ada-shadow-dataloader.hpp>
#include <ada_c_error_code_helpers.h>
#include <tensors.h>

#include <torch/torch.h>

#include <cstddef>
#include <stdexcept>
#include <utility>

namespace {

class TensorPairDataset : public torch::data::datasets::Dataset<TensorPairDataset>
{
public:
    TensorPairDataset(torch::Tensor data, torch::Tensor targets)
        : data_(std::move(data)), targets_(std::move(targets)) {}

    torch::data::Example<> get(std::size_t index) override
    {
        return {data_[static_cast<int64_t>(index)],
                targets_[static_cast<int64_t>(index)]};
    }

    torch::optional<std::size_t> size() const override
    {
        return static_cast<std::size_t>(data_.size(0));
    }

private:
    torch::Tensor data_;
    torch::Tensor targets_;
};

auto make_stacked_dataset(torch::Tensor data, torch::Tensor targets)
{
    return TensorPairDataset(std::move(data), std::move(targets))
        .map(torch::data::transforms::Stack<>());
}

using StackedTensorDataset = decltype(make_stacked_dataset(
    std::declval<torch::Tensor>(), std::declval<torch::Tensor>()));

class AdaShadowTensorDataset final : public AdaShadowDataset
{
public:
    AdaShadowTensorDataset(torch::Tensor data, torch::Tensor targets)
        : dataset_(make_stacked_dataset(std::move(data), std::move(targets))) {}

    std::size_t size() const override
    {
        const auto result = dataset_.size();
        if (!result) {
            throw std::runtime_error("Tensor dataset has no defined size");
        }
        return *result;
    }

    AdaShadowDataLoader* new_ada_shadow_data_loader(
        const AdaDataLoaderOptions& options) override
    {
        switch (options.sampler_kind) {
        case ADA_DATALOADER_SEQUENTIAL: {
            auto loader = torch::data::make_data_loader<
                torch::data::samplers::SequentialSampler>(dataset_,
                                                           options.batch_size);
            return new AdaShadowDataLoaderImpl<decltype(loader)>(
                std::move(loader), options.sampler_kind);
        }
        case ADA_DATALOADER_RANDOM: {
            auto loader = torch::data::make_data_loader<
                torch::data::samplers::RandomSampler>(dataset_,
                                                       options.batch_size);
            return new AdaShadowDataLoaderImpl<decltype(loader)>(
                std::move(loader), options.sampler_kind);
        }
        default:
            throw std::invalid_argument("Unsupported tensor dataset sampler");
        }
    }

private:
    StackedTensorDataset dataset_;
};

} // namespace

extern "C" AdaShadowDataset*
new_ada_shadow_tensor_dataset(AdaShadowTensor* data,
                              AdaShadowTensor* targets,
                              ada_c_error_type* err)
{
    try {
        if (!data || !targets) {
            throw std::invalid_argument("Data and target tensors are required");
        }
        if (data->tensor.dim() < 1 || targets->tensor.dim() < 1) {
            throw std::invalid_argument("Data and targets need a sample dimension");
        }
        if (data->tensor.size(0) != targets->tensor.size(0)) {
            throw std::invalid_argument(
                "Data and target tensors have different sample counts");
        }
        return new AdaShadowTensorDataset(data->tensor, targets->tensor);
    }
    catch (...) {
        handle_exception(err, __FUNCTION__);
        return nullptr;
    }
}
