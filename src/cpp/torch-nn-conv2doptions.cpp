#include <torch/torch.h>

#include <iostream>

// There is no dedicated AdaShadowConv2dOptions object; we simply use
// torch::nn::Conv2dOptions for this and return pointers to these
// objects to the Ada side.

// Functions that Ada will call to create an AdaShadowConv2dOptions object
// and to destroy them. Ada side will own all created objects and
// manage their lifetime:

extern "C" {

torch::nn::Conv2dOptions* new_AdaShadowConv2dOptions (int64_t x,
                                                      int64_t y,
                                                      int64_t ks,
                                                      int64_t stride,
                                                      int64_t padding,
                                                      int64_t dilation,
                                                      int64_t groups,
                                                      int8_t bias)
{
    // We will handle allocation failure on the Ada side, no need to
    // throw (raise) and exception here:
    using namespace std;
#ifdef ADA_CTORCH_DEBUG_PRINT
    cout << "Creating a new shadow Conv2dOptions object for Ada variable" << endl;
#endif
    auto *options = new (std::nothrow) torch::nn::Conv2dOptions (x, y, ks);
    if (options) {
        options->stride(stride)
            .padding(padding)
            .dilation(dilation)
            .groups(groups)
            .bias(bias != 0);
    }
    return options;
}

void delete_AdaShadowConv2dOptions (torch::nn::Conv2dOptions* shadow_object)
{
    using namespace std;
#ifdef ADA_CTORCH_DEBUG_PRINT
    cout << "Deleting the shadow Conv2dOptions object for Ada, object's address is "
         << shadow_object << endl;
#endif
    delete shadow_object;
}

}; // extern "C"
