// declares:
#include <torch-nn-module.h>

// uses:
#include <torch/torch.h>
#include <ada_c_error_code_helpers.h>

#include <iostream>

struct AdaModule;

// Defined on the Ada side:

extern "C"
torch::Tensor *call_ada_forward_method (AdaModule *m,
                                        torch::Tensor *x,
                                        torch::Tensor *result);

// virtual:
torch::Tensor AdaShadowModule::forward(torch::Tensor x) {
    torch::Tensor result;
    return *call_ada_forward_method (this->ada_module, &x, &result);
}

// Functions that Ada will call to create an AdaShadowModule object
// and to destroy them. Ada side will own all created objects and take
// care to manage their lifetime:

extern "C" {

    struct AdaShadowModule* new_AdaShadowModule (AdaModule *module)
    {
        // We will handle allocation failure on the Ada side, no need to
        // throw (raise) and exception here:
        using namespace std;
#ifdef ADA_CTORCH_DEBUG_PRINT
        cout << "Creating a new shadow Module object for Ada variable at "
             << module << endl;
#endif
        return new (std::nothrow) AdaShadowModule (module);
    }

    void delete_AdaShadowModule (struct AdaShadowModule* shadow_module)
    {
        using namespace std;
#ifdef ADA_CTORCH_DEBUG_PRINT
        cout << "Deleting the shadow Module object for Ada, object's address is "
             << shadow_module << endl;
#endif
        delete shadow_module;
    }

    uint8_t module_is_training (struct AdaShadowModule* shadow_module)
    {
        return shadow_module->is_training();
    }

    std::vector<torch::Tensor>*
    new_parameters(struct AdaShadowModule* shadow_module)
    {
        return new (std::nothrow)
            std::vector<torch::Tensor> (shadow_module->parameters());
    }

    void
    shadow_module_train (struct AdaShadowModule* shadow_module)
    {
        assert(shadow_module);
        shadow_module->train();
    }
    
    void
    shadow_module_eval (struct AdaShadowModule* shadow_module)
    {
        assert(shadow_module);
        shadow_module->eval();
    }

    void
    shadow_module_to_device (struct AdaShadowModule* shadow_module,
                             torch::Device *device)
    {
        assert(shadow_module);
        shadow_module->to(*device);
    }

    void
    shadow_module_save (struct AdaShadowModule* shadow_module,
                        const char *file_name,
                        ada_c_error_type *err)
    {
        try {
            assert(shadow_module);
            assert(file_name);
            torch::serialize::OutputArchive archive;
            shadow_module->save(archive);
            archive.save_to(file_name);
        }
        catch (...) {
            handle_exception(err, __FUNCTION__);
        }
    }

    void
    shadow_module_load (struct AdaShadowModule* shadow_module,
                        const char *file_name,
                        ada_c_error_type *err)
    {
        try {
            assert(shadow_module);
            assert(file_name);
            torch::serialize::InputArchive archive;
            archive.load_from(file_name);
            shadow_module->load(archive);
        }
        catch (...) {
            handle_exception(err, __FUNCTION__);
        }
    }
    
}; // extern "C"
