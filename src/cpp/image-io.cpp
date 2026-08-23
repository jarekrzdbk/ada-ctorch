#include <torch/torch.h>

#include <ada_c_error_code_helpers.h>
#include <tensors.h>

#include <jpeglib.h>
#include <png.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <csetjmp>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct GrayImage {
    int width = 0;
    int height = 0;
    std::vector<std::uint8_t> pixels;
};

GrayImage load_png(const char* file_name) {
    png_image image{};
    image.version = PNG_IMAGE_VERSION;
    if (!png_image_begin_read_from_file(&image, file_name)) {
        throw std::runtime_error("could not read PNG file: " +
                                 std::string(image.message));
    }

    image.format = PNG_FORMAT_RGBA;
    std::vector<png_byte> rgba(PNG_IMAGE_SIZE(image));
    if (!png_image_finish_read(&image, nullptr, rgba.data(), 0, nullptr)) {
        const std::string message = image.message;
        png_image_free(&image);
        throw std::runtime_error("could not decode PNG file: " + message);
    }

    GrayImage result;
    result.width = static_cast<int>(image.width);
    result.height = static_cast<int>(image.height);
    result.pixels.resize(static_cast<std::size_t>(result.width * result.height));

    for (std::size_t i = 0; i < result.pixels.size(); ++i) {
        const double red = rgba[4 * i];
        const double green = rgba[4 * i + 1];
        const double blue = rgba[4 * i + 2];
        const double alpha = rgba[4 * i + 3] / 255.0;
        const double luminance = 0.299 * red + 0.587 * green + 0.114 * blue;
        // Composite transparent pixels onto white before optional inversion.
        result.pixels[i] = static_cast<std::uint8_t>(std::lround(
            alpha * luminance + (1.0 - alpha) * 255.0));
    }

    png_image_free(&image);
    return result;
}

struct JpegErrorManager {
    jpeg_error_mgr base;
    std::jmp_buf jump_buffer;
    char message[JMSG_LENGTH_MAX]{};
};

void jpeg_error_exit(j_common_ptr common) {
    auto* error = reinterpret_cast<JpegErrorManager*>(common->err);
    (*common->err->format_message)(common, error->message);
    std::longjmp(error->jump_buffer, 1);
}

GrayImage load_jpeg(const char* file_name) {
    FILE* file = std::fopen(file_name, "rb");
    if (!file) {
        throw std::runtime_error("could not open JPEG file");
    }

    jpeg_decompress_struct decoder{};
    JpegErrorManager error{};
    decoder.err = jpeg_std_error(&error.base);
    error.base.error_exit = jpeg_error_exit;

    if (setjmp(error.jump_buffer)) {
        jpeg_destroy_decompress(&decoder);
        std::fclose(file);
        throw std::runtime_error("could not decode JPEG file: " +
                                 std::string(error.message));
    }

    jpeg_create_decompress(&decoder);
    jpeg_stdio_src(&decoder, file);
    jpeg_read_header(&decoder, TRUE);
    decoder.out_color_space = JCS_GRAYSCALE;
    jpeg_start_decompress(&decoder);

    GrayImage result;
    result.width = static_cast<int>(decoder.output_width);
    result.height = static_cast<int>(decoder.output_height);
    result.pixels.resize(static_cast<std::size_t>(result.width * result.height));

    while (decoder.output_scanline < decoder.output_height) {
        JSAMPROW row = result.pixels.data() +
            static_cast<std::size_t>(decoder.output_scanline) * result.width;
        jpeg_read_scanlines(&decoder, &row, 1);
    }

    jpeg_finish_decompress(&decoder);
    jpeg_destroy_decompress(&decoder);
    std::fclose(file);
    return result;
}

GrayImage load_image(const char* file_name) {
    std::ifstream stream(file_name, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("image file does not exist or cannot be opened");
    }

    std::array<unsigned char, 8> signature{};
    stream.read(reinterpret_cast<char*>(signature.data()), signature.size());
    if (stream.gcount() < 2) {
        throw std::runtime_error("image file is empty or truncated");
    }

    if (png_sig_cmp(signature.data(), 0, signature.size()) == 0) {
        return load_png(file_name);
    }
    if (signature[0] == 0xff && signature[1] == 0xd8) {
        return load_jpeg(file_name);
    }
    throw std::runtime_error("unsupported image format; expected PNG or JPEG");
}

float bilinear_sample(const GrayImage& image, double x, double y) {
    x = std::clamp(x, 0.0, static_cast<double>(image.width - 1));
    y = std::clamp(y, 0.0, static_cast<double>(image.height - 1));
    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const int x1 = std::min(x0 + 1, image.width - 1);
    const int y1 = std::min(y0 + 1, image.height - 1);
    const double dx = x - x0;
    const double dy = y - y0;
    const auto at = [&image](int px, int py) {
        return image.pixels[static_cast<std::size_t>(py * image.width + px)] /
               255.0;
    };
    return static_cast<float>(
        (1.0 - dx) * (1.0 - dy) * at(x0, y0) +
        dx * (1.0 - dy) * at(x1, y0) +
        (1.0 - dx) * dy * at(x0, y1) +
        dx * dy * at(x1, y1));
}

torch::Tensor make_mnist_tensor(GrayImage image, bool auto_invert,
                                double mean, double deviation) {
    if (image.width <= 0 || image.height <= 0 || image.pixels.empty()) {
        throw std::runtime_error("decoded image has no pixels");
    }
    if (deviation == 0.0) {
        throw std::invalid_argument("normalization deviation must not be zero");
    }

    double average = 0.0;
    for (const auto value : image.pixels) {
        average += value;
    }
    average /= image.pixels.size();
    const bool invert = auto_invert && average > 127.5;
    if (invert) {
        for (auto& value : image.pixels) {
            value = static_cast<std::uint8_t>(255 - value);
        }
    }

    int left = image.width;
    int right = -1;
    int top = image.height;
    int bottom = -1;
    constexpr std::uint8_t foreground_threshold = 20;
    for (int y = 0; y < image.height; ++y) {
        for (int x = 0; x < image.width; ++x) {
            if (image.pixels[static_cast<std::size_t>(y * image.width + x)] >
                foreground_threshold) {
                left = std::min(left, x);
                right = std::max(right, x);
                top = std::min(top, y);
                bottom = std::max(bottom, y);
            }
        }
    }
    if (right < left || bottom < top) {
        throw std::runtime_error("image contains no visible digit");
    }

    const int source_width = right - left + 1;
    const int source_height = bottom - top + 1;
    const double scale = std::min(20.0 / source_width, 20.0 / source_height);
    const int target_width = std::max(1, static_cast<int>(std::lround(source_width * scale)));
    const int target_height = std::max(1, static_cast<int>(std::lround(source_height * scale)));
    const int target_left = (28 - target_width) / 2;
    const int target_top = (28 - target_height) / 2;

    std::vector<float> canvas(28 * 28, 0.0F);
    for (int y = 0; y < target_height; ++y) {
        for (int x = 0; x < target_width; ++x) {
            const double source_x = left + (x + 0.5) / scale - 0.5;
            const double source_y = top + (y + 0.5) / scale - 0.5;
            canvas[static_cast<std::size_t>((target_top + y) * 28 + target_left + x)] =
                bilinear_sample(image, source_x, source_y);
        }
    }

    // Match MNIST's centering more closely by moving the intensity center of
    // mass to the middle of the 28x28 canvas.
    double mass = 0.0;
    double center_x = 0.0;
    double center_y = 0.0;
    for (int y = 0; y < 28; ++y) {
        for (int x = 0; x < 28; ++x) {
            const double value = canvas[static_cast<std::size_t>(y * 28 + x)];
            mass += value;
            center_x += x * value;
            center_y += y * value;
        }
    }
    if (mass > 0.0) {
        const int shift_x = static_cast<int>(std::lround(13.5 - center_x / mass));
        const int shift_y = static_cast<int>(std::lround(13.5 - center_y / mass));
        std::vector<float> shifted(28 * 28, 0.0F);
        for (int y = 0; y < 28; ++y) {
            for (int x = 0; x < 28; ++x) {
                const int destination_x = x + shift_x;
                const int destination_y = y + shift_y;
                if (destination_x >= 0 && destination_x < 28 &&
                    destination_y >= 0 && destination_y < 28) {
                    shifted[static_cast<std::size_t>(destination_y * 28 + destination_x)] =
                        canvas[static_cast<std::size_t>(y * 28 + x)];
                }
            }
        }
        canvas.swap(shifted);
    }

    auto tensor = torch::from_blob(canvas.data(), {1, 1, 28, 28}, torch::kFloat32)
                      .clone();
    return tensor.sub_(mean).div_(deviation);
}

torch::Tensor make_grayscale_28x28_tensor(GrayImage image, bool auto_invert,
                                          double mean, double deviation) {
    if (image.width <= 0 || image.height <= 0 || image.pixels.empty()) {
        throw std::runtime_error("decoded image has no pixels");
    }
    if (deviation == 0.0) {
        throw std::invalid_argument("normalization deviation must not be zero");
    }

    double average = 0.0;
    for (const auto value : image.pixels) {
        average += value;
    }
    average /= image.pixels.size();
    if (auto_invert && average > 127.5) {
        for (auto& value : image.pixels) {
            value = static_cast<std::uint8_t>(255 - value);
        }
    }

    std::vector<float> pixels(28 * 28);
    for (int y = 0; y < 28; ++y) {
        for (int x = 0; x < 28; ++x) {
            const double source_x =
                (x + 0.5) * static_cast<double>(image.width) / 28.0 - 0.5;
            const double source_y =
                (y + 0.5) * static_cast<double>(image.height) / 28.0 - 0.5;
            pixels[static_cast<std::size_t>(y * 28 + x)] =
                bilinear_sample(image, source_x, source_y);
        }
    }

    auto tensor = torch::from_blob(pixels.data(), {1, 1, 28, 28},
                                   torch::kFloat32).clone();
    return tensor.sub_(mean).div_(deviation);
}

} // namespace

extern "C" AdaShadowTensor*
new_mnist_tensor_from_image(const char* file_name,
                            std::uint8_t auto_invert,
                            double mean,
                            double deviation,
                            ada_c_error_type* err) {
    try {
        auto tensor = make_mnist_tensor(
            load_image(file_name), auto_invert != 0, mean, deviation);
        return new (std::nothrow) AdaShadowTensor(tensor);
    }
    catch (...) {
        handle_exception(err, __FUNCTION__);
        return nullptr;
    }
}

extern "C" AdaShadowTensor*
new_grayscale_28x28_tensor_from_image(const char* file_name,
                                      std::uint8_t auto_invert,
                                      double mean,
                                      double deviation,
                                      ada_c_error_type* err) {
    try {
        auto tensor = make_grayscale_28x28_tensor(
            load_image(file_name), auto_invert != 0, mean, deviation);
        return new (std::nothrow) AdaShadowTensor(tensor);
    }
    catch (...) {
        handle_exception(err, __FUNCTION__);
        return nullptr;
    }
}

extern "C" void
tensor_save_grayscale_grid(AdaShadowTensor* images,
                           const char* file_name,
                           std::int64_t columns,
                           std::int64_t padding,
                           ada_c_error_type* err) {
    try {
        if (!images) {
            throw std::invalid_argument("image tensor is null");
        }
        if (!file_name || file_name[0] == '\0') {
            throw std::invalid_argument("output PNG path is empty");
        }
        if (columns <= 0 || padding < 0) {
            throw std::invalid_argument(
                "columns must be positive and padding nonnegative");
        }

        auto batch = images->tensor.detach().to(torch::kCPU).to(torch::kFloat32)
                         .contiguous();
        if (batch.dim() != 4 || batch.size(1) != 1 || batch.size(0) <= 0) {
            throw std::invalid_argument(
                "expected image tensor shaped [batch, 1, height, width]");
        }

        batch = batch.clamp(-1.0, 1.0).add(1.0).mul(127.5).to(torch::kUInt8)
                    .contiguous();
        const std::int64_t count = batch.size(0);
        const std::int64_t height = batch.size(2);
        const std::int64_t width = batch.size(3);
        const std::int64_t used_columns = std::min(columns, count);
        const std::int64_t rows = (count + used_columns - 1) / used_columns;
        const std::int64_t grid_width =
            used_columns * width + (used_columns + 1) * padding;
        const std::int64_t grid_height =
            rows * height + (rows + 1) * padding;
        if (grid_width <= 0 || grid_height <= 0 ||
            grid_width > static_cast<std::int64_t>(UINT32_MAX) ||
            grid_height > static_cast<std::int64_t>(UINT32_MAX)) {
            throw std::invalid_argument("generated PNG dimensions are invalid");
        }

        std::vector<png_byte> grid(
            static_cast<std::size_t>(grid_width * grid_height), 0);
        const auto* source = batch.data_ptr<std::uint8_t>();
        for (std::int64_t index = 0; index < count; ++index) {
            const std::int64_t grid_row = index / used_columns;
            const std::int64_t grid_column = index % used_columns;
            const std::int64_t destination_y =
                padding + grid_row * (height + padding);
            const std::int64_t destination_x =
                padding + grid_column * (width + padding);
            const auto* source_image = source + index * height * width;
            for (std::int64_t y = 0; y < height; ++y) {
                auto* destination = grid.data() +
                    (destination_y + y) * grid_width + destination_x;
                std::copy_n(source_image + y * width, width, destination);
            }
        }

        png_image output{};
        output.version = PNG_IMAGE_VERSION;
        output.width = static_cast<png_uint_32>(grid_width);
        output.height = static_cast<png_uint_32>(grid_height);
        output.format = PNG_FORMAT_GRAY;
        if (!png_image_write_to_file(
                &output, file_name, 0, grid.data(), 0, nullptr)) {
            const std::string message = output.message;
            png_image_free(&output);
            throw std::runtime_error("could not write PNG file: " + message);
        }
        png_image_free(&output);
    }
    catch (...) {
        handle_exception(err, __FUNCTION__);
    }
}
