#include <torch/torch.h>

#include <cassert>
#include <new>

extern "C" {

torch::optim::Adam* new_adam(std::vector<torch::Tensor>* parameters,
                             double learning_rate,
                             double beta1,
                             double beta2,
                             double weight_decay)
{
    auto options = torch::optim::AdamOptions(learning_rate);
    options.betas(std::make_tuple(beta1, beta2)).weight_decay(weight_decay);
    return new (std::nothrow) torch::optim::Adam(*parameters, options);
}

void delete_adam(torch::optim::Adam* adam)
{
    delete adam;
}

void adam_zero_grad(torch::optim::Adam* adam)
{
    assert(adam);
    adam->zero_grad();
}

void adam_step(torch::optim::Adam* adam)
{
    assert(adam);
    adam->step();
}

} // extern "C"
