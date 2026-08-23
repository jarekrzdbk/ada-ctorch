#include <torch/torch.h>
#include <torch-nn-module.h>
#include <ada_c_error_code_helpers.h>
#include <tensors.h>

#include <cstdint>
#include <new>
#include <string>

struct AdaShadowConvTranspose2d : torch::nn::ConvTranspose2d {
    AdaShadowConvTranspose2d() : torch::nn::ConvTranspose2d(nullptr) {}

    explicit AdaShadowConvTranspose2d(torch::nn::ConvTranspose2dOptions options)
        : torch::nn::ConvTranspose2d(std::move(options)) {}
};

struct AdaShadowBatchNorm2d : torch::nn::BatchNorm2d {
    AdaShadowBatchNorm2d() : torch::nn::BatchNorm2d(nullptr) {}

    explicit AdaShadowBatchNorm2d(int64_t features)
        : torch::nn::BatchNorm2d(features) {}
};

extern "C" {

AdaShadowConvTranspose2d* new_ada_shadow_conv_transpose2d_empty()
{
    return new (std::nothrow) AdaShadowConvTranspose2d();
}

AdaShadowConvTranspose2d* new_ada_shadow_conv_transpose2d(
    int64_t in_channels, int64_t out_channels, int64_t kernel_size,
    int64_t stride, int64_t padding, int64_t output_padding, int8_t bias,
    ada_c_error_type* err)
{
    try {
        auto options = torch::nn::ConvTranspose2dOptions(
            in_channels, out_channels, kernel_size);
        options.stride(stride).padding(padding)
            .output_padding(output_padding).bias(bias != 0);
        return new AdaShadowConvTranspose2d(std::move(options));
    }
    catch (...) {
        handle_exception(err, __FUNCTION__);
        return nullptr;
    }
}

void delete_ada_shadow_conv_transpose2d(AdaShadowConvTranspose2d* layer)
{
    delete layer;
}

void call_conv_transpose2d_forward_method(AdaShadowTensor* result,
                                          AdaShadowConvTranspose2d* layer,
                                          AdaShadowTensor* input,
                                          ada_c_error_type* err)
{
    try {
        result->tensor = (*layer)->forward(input->tensor);
    }
    catch (...) {
        handle_exception(err, __FUNCTION__);
    }
}

void shadow_register_module_conv_transpose2d(AdaShadowModule* module,
                                             char* name,
                                             AdaShadowConvTranspose2d* layer)
{
    module->register_module(std::string(name), *layer);
}

AdaShadowBatchNorm2d* new_ada_shadow_batch_norm2d_empty()
{
    return new (std::nothrow) AdaShadowBatchNorm2d();
}

AdaShadowBatchNorm2d* new_ada_shadow_batch_norm2d(int64_t features,
                                                 ada_c_error_type* err)
{
    try {
        return new AdaShadowBatchNorm2d(features);
    }
    catch (...) {
        handle_exception(err, __FUNCTION__);
        return nullptr;
    }
}

void delete_ada_shadow_batch_norm2d(AdaShadowBatchNorm2d* layer)
{
    delete layer;
}

void call_batch_norm2d_forward_method(AdaShadowTensor* result,
                                      AdaShadowBatchNorm2d* layer,
                                      AdaShadowTensor* input,
                                      ada_c_error_type* err)
{
    try {
        result->tensor = (*layer)->forward(input->tensor);
    }
    catch (...) {
        handle_exception(err, __FUNCTION__);
    }
}

void shadow_register_module_batch_norm2d(AdaShadowModule* module,
                                         char* name,
                                         AdaShadowBatchNorm2d* layer)
{
    module->register_module(std::string(name), *layer);
}

} // extern "C"
