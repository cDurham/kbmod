/* Helper functions for testing functions in the .cu files from Python. */

#include <algorithm>
#include <cmath>

#include "image_utils_cpp.h"
#include "kernel_helpers.h"
#include "pydocs/image_utils_cpp_docs.h"

namespace search {

// -------------------------------------------------------
// --- Convolution Functions -----------------------------
// -------------------------------------------------------

#ifdef HAVE_CUDA
// Performs convolution between an image represented as an array of floats
// and a PSF on a GPU device.
extern "C" void deviceConvolve(float* source_img, float* result_img, int width, int height, float* psf_kernel,
                               int psf_radius);
#endif

// Splits a square, non-negative PSF into column and row factors (psf = col_k * row_k^T)
// if it is separable to within float precision, as a Gaussian is.
static bool split_separable_psf(Image& psf, std::vector<float>& col_k, std::vector<float>& row_k) {
    const int num_rows = psf.rows();
    const int num_cols = psf.cols();
    if ((num_rows != num_cols) || (num_rows % 2 == 0)) return false;

    // Use the row and column through the largest value as the factors.
    int max_r = 0;
    int max_c = 0;
    float max_val = 0.0;
    for (int r = 0; r < num_rows; ++r) {
        for (int c = 0; c < num_cols; ++c) {
            if (!(psf(r, c) >= 0.0)) return false;
            if (psf(r, c) > max_val) {
                max_val = psf(r, c);
                max_r = r;
                max_c = c;
            }
        }
    }
    if (max_val <= 0.0) return false;

    col_k.resize(num_rows);
    row_k.resize(num_cols);
    for (int r = 0; r < num_rows; ++r) col_k[r] = psf(r, max_c);
    for (int c = 0; c < num_cols; ++c) row_k[c] = psf(max_r, c) / max_val;

    const float tolerance = 1e-6 * max_val;
    for (int r = 0; r < num_rows; ++r) {
        for (int c = 0; c < num_cols; ++c) {
            if (std::fabs(col_k[r] * row_k[c] - psf(r, c)) > tolerance) return false;
        }
    }
    return true;
}

// Masked convolution with a separable PSF as two 1-D passes, each run over both the valid
// pixel values and the valid pixel weights (normalized convolution, Knutsson & Westin 1993,
// doi:10.1109/CVPR.1993.341081). This matches the 2-D loop in convolve_image_cpu up to float
// rounding, at 4 * (2 * radius + 1) multiply-adds per pixel instead of (2 * radius + 1)^2
// checked taps.
static Image convolve_separable_cpu(Image& img, const std::vector<float>& col_k,
                                    const std::vector<float>& row_k, float psf_total) {
    const int height = img.rows();
    const int width = img.cols();
    const int num_taps = row_k.size();
    const int rad = (num_taps - 1) / 2;

    // Horizontal pass over zero-padded rows, so the inner loops have no bounds checks.
    Image val_h = Image::Zero(height, width);
    Image wgt_h = Image::Zero(height, width);
    std::vector<float> val_row(width + 2 * rad, 0.0);
    std::vector<float> wgt_row(width + 2 * rad, 0.0);
    for (int y = 0; y < height; ++y) {
        const float* in = img.data() + static_cast<uint64_t>(y) * width;
        for (int x = 0; x < width; ++x) {
            const bool valid = pixel_value_valid(in[x]);
            val_row[x + rad] = valid ? in[x] : 0.0f;
            wgt_row[x + rad] = valid ? 1.0f : 0.0f;
        }

        float* __restrict val_out = val_h.data() + static_cast<uint64_t>(y) * width;
        float* __restrict wgt_out = wgt_h.data() + static_cast<uint64_t>(y) * width;
        for (int i = 0; i < num_taps; ++i) {
            const float k = row_k[i];
            const float* __restrict val_in = val_row.data() + i;
            const float* __restrict wgt_in = wgt_row.data() + i;
            for (int x = 0; x < width; ++x) {
                val_out[x] += k * val_in[x];
                wgt_out[x] += k * wgt_in[x];
            }
        }
    }

    // Vertical pass, one output row at a time, then normalize by the valid weight.
    Image result = Image::Zero(height, width);
    std::vector<float> val_sum(width);
    std::vector<float> wgt_sum(width);
    for (int y = 0; y < height; ++y) {
        std::fill(val_sum.begin(), val_sum.end(), 0.0f);
        std::fill(wgt_sum.begin(), wgt_sum.end(), 0.0f);
        float* __restrict val_acc = val_sum.data();
        float* __restrict wgt_acc = wgt_sum.data();

        const int j_min = std::max(-rad, -y);
        const int j_max = std::min(rad, height - 1 - y);
        for (int j = j_min; j <= j_max; ++j) {
            const float k = col_k[j + rad];
            const float* __restrict val_in = val_h.data() + static_cast<uint64_t>(y + j) * width;
            const float* __restrict wgt_in = wgt_h.data() + static_cast<uint64_t>(y + j) * width;
            for (int x = 0; x < width; ++x) {
                val_acc[x] += k * val_in[x];
                wgt_acc[x] += k * wgt_in[x];
            }
        }

        // Pixels with invalid data (e.g. NO_DATA or NaN) do not change.
        const float* in = img.data() + static_cast<uint64_t>(y) * width;
        float* out = result.data() + static_cast<uint64_t>(y) * width;
        for (int x = 0; x < width; ++x) {
            if (!pixel_value_valid(in[x])) {
                out[x] = in[x];
            } else if (wgt_acc[x] == 0.0) {
                out[x] = NO_DATA;
            } else {
                out[x] = (val_acc[x] * psf_total) / wgt_acc[x];
            }
        }
    }
    return result;
}

Image convolve_image_cpu(Image& img, Image& psf) {
    const uint64_t img_height = img.rows();
    const uint64_t img_width = img.cols();

    const int psf_num_rows = psf.rows();
    const int psf_num_cols = psf.cols();
    const int psf_rad = (int)((psf_num_rows - 1) / 2);

    // Compute the sum of the PSF.
    float psf_total = 0.0;
    for (int r = 0; r < psf_num_rows; ++r) {
        for (int c = 0; c < psf_num_cols; ++c) {
            psf_total += psf(r, c);
        }
    }

    std::vector<float> col_k;
    std::vector<float> row_k;
    if (split_separable_psf(psf, col_k, row_k)) {
        return convolve_separable_cpu(img, col_k, row_k, psf_total);
    }

    Image result = Image::Zero(img_height, img_width);

    // Do the convolution using nested loops.
    for (int y = 0; y < img_height; ++y) {
        for (int x = 0; x < img_width; ++x) {
            // Pixels with invalid data (e.g. NO_DATA or NaN) do not change.
            if (!pixel_value_valid(img(y, x))) {
                result(y, x) = img(y, x);
                continue;
            }

            float sum = 0.0;
            float psf_portion = 0.0;
            for (int j = -psf_rad; j <= psf_rad; j++) {
                for (int i = -psf_rad; i <= psf_rad; i++) {
                    if ((x + i >= 0) && (x + i < img_width) && (y + j >= 0) && (y + j < img_height)) {
                        float current_pixel = img(y + j, x + i);
                        if (pixel_value_valid(current_pixel)) {
                            float current_psf = psf(j + psf_rad, i + psf_rad);
                            psf_portion += current_psf;
                            sum += current_pixel * current_psf;
                        }
                    }
                }  // for i
            }      // for j
            if (psf_portion == 0) {
                result(y, x) = NO_DATA;
            } else {
                result(y, x) = (sum * psf_total) / psf_portion;
            }
        }  // for x
    }      // for y
    return result;
}

Image convolve_image_gpu(Image& img, Image& psf) {
    if (!has_gpu()) {
        throw std::runtime_error("Unable to perform convolve_image_gpu() without GPU.");
    }

    const uint64_t img_height = img.rows();
    const uint64_t img_width = img.cols();
    Image result = Image::Zero(img_height, img_width);

    // Extract the PSF kernel into a flat array. There is probably a better
    // way to do this via the Eigen library.
    int num_rows = psf.rows();
    int num_cols = psf.cols();
    int radius = (num_rows - 1) / 2;

    std::vector<float> psf_vals(num_rows * num_cols);
    int idx = 0;
    for (int r = 0; r < num_rows; ++r) {
        for (int c = 0; c < num_cols; ++c) {
            psf_vals[idx] = psf(r, c);
            ++idx;
        }
    }

    // We need to guard this will a flag during compilation since
    // it calls CUDA compiled code.
#ifdef HAVE_CUDA
    deviceConvolve(img.data(), result.data(), img_width, img_height, psf_vals.data(), radius);
#endif

    return result;
}

Image convolve_image(Image& image, Image& psf, bool allow_gpu) {
    if (allow_gpu && has_gpu()) {
        return convolve_image_gpu(image, psf);
    }
    return convolve_image_cpu(image, psf);
}

Image square_psf_values(Image& given_psf) {
    // Make a copy of the PSF.
    Image psf_sq = given_psf;

    for (int r = 0; r < given_psf.rows(); ++r) {
        for (int c = 0; c < given_psf.cols(); ++c) {
            psf_sq(r, c) = given_psf(r, c) * given_psf(r, c);
        }
    }
    return psf_sq;
}

// -------------------------------------------------------
// --- Functions for Psi and Phi Generation --------------
// -------------------------------------------------------

Image generate_psi(Image& sci, Image& var, Image& psf, bool allow_gpu) {
    const uint64_t height = sci.rows();
    const uint64_t width = sci.cols();
    const uint64_t num_pixels = height * width;
    if ((height != var.rows()) || (width != var.cols())) {
        throw std::runtime_error("Science and Variance images must be the same dimensions.  Sci = (" +
                                 std::to_string(sci.rows()) + "," + std::to_string(sci.cols()) + "), Var = (" +
                                 std::to_string(var.rows()) + "," + std::to_string(var.cols()) + ").");
    }

    Image result = Image::Zero(height, width);
    float* result_arr = result.data();
    float* sci_array = sci.data();
    float* var_array = var.data();

    // Set each of the result pixels.
    for (uint64_t p = 0; p < num_pixels; ++p) {
        float var_pix = var_array[p];
        if (std::isfinite(var_pix) && var_pix != 0.0 && std::isfinite(sci_array[p])) {
            result_arr[p] = sci_array[p] / var_pix;
        } else {
            result_arr[p] = NO_DATA;
        }
    }

    // Convolve with the PSF.
    return convolve_image(result, psf, allow_gpu);
}

Image generate_phi(Image& var, Image& psf, bool allow_gpu) {
    const uint64_t height = var.rows();
    const uint64_t width = var.cols();
    const uint64_t num_pixels = height * width;

    Image result = Image::Zero(height, width);
    float* result_arr = result.data();
    float* var_array = var.data();

    // Set each of the result pixels.
    for (uint64_t p = 0; p < num_pixels; ++p) {
        float var_pix = var_array[p];
        if (std::isfinite(var_pix) && var_pix != 0.0) {
            result_arr[p] = 1.0 / var_pix;
        } else {
            result_arr[p] = NO_DATA;
        }
    }

    // Convolve with the PSF squared.
    Image psfsq = square_psf_values(psf);  // Copy
    return convolve_image(result, psfsq, allow_gpu);
}

#ifdef Py_PYTHON_H
static void image_utils_cpp(py::module& m) {
    m.def("convolve_image_cpu", &search::convolve_image_cpu, py::arg("image").noconvert(true),
          py::arg("psf").noconvert(true), pydocs::DOC_image_utils_cpp_convolve_cpu);
    m.def("convolve_image_gpu", &search::convolve_image_gpu, py::arg("image").noconvert(true),
          py::arg("psf").noconvert(true), pydocs::DOC_image_utils_cpp_convolve_gpu);
    m.def("convolve_image", &search::convolve_image, py::arg("image").noconvert(true),
          py::arg("psf").noconvert(true), py::arg("allow_gpu") = true,
          pydocs::DOC_image_utils_cpp_convolve);
    m.def("square_psf_values", &search::square_psf_values, py::arg("given_psf").noconvert(true),
          pydocs::DOC_image_utils_square_psf_values);
    m.def("generate_psi", &search::generate_psi, py::arg("sci").noconvert(true),
          py::arg("var").noconvert(true), py::arg("psf").noconvert(true),
          py::arg("allow_gpu") = true, pydocs::DOC_image_utils_generate_psi);
    m.def("generate_phi", &search::generate_phi, py::arg("var").noconvert(true),
          py::arg("psf").noconvert(true), py::arg("allow_gpu") = true,
          pydocs::DOC_image_utils_generate_phi);
}
#endif /* Py_PYTHON_H */

} /* namespace search */
