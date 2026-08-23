#include <torch/torch.h>
#include <torch-nn-module.h>
#include <ada_c_error_codes.h>
#include <cstdio>

struct AdaShadowConv1d;

extern "C" void
call_conv1d_forward_method(torch::Tensor ret,
                           struct AdaShadowConv1d *layer,
                           torch::Tensor x,
                           ada_c_error_type *err)
{
    try {
        auto *conv = reinterpret_cast<torch::nn::Conv1d *>(layer);
        ret = (*conv)->forward(x);
    }
    catch (const c10::Error& e) {
        char message[4096];
        std::snprintf(message, sizeof(message), "%s", e.what());
        ada_set_error_code(err, 13);
        ada_set_error_message(err, message);
    }
    catch (const std::exception& e) {
        char message[4096];
        std::snprintf(message, sizeof(message), "%s", e.what());
        ada_set_error_code(err, 13);
        ada_set_error_message(err, message);
    }
}
