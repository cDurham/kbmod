/*
 * kernel_common.h
 *
 * Definitions shared by the kernel (.cu) files: the choice of GPU runtime and the
 * device functions that are used by more than one file.
 *
 * The kernels are written against the CUDA runtime API. When they are built with HIP
 * (for AMD GPUs) the CUDA names they use are mapped onto the HIP functions with the
 * same signatures, so both backends share a single copy of the kernel code.
 *
 * This file should only be included from the kernel files, because it brings in the
 * GPU runtime headers.
 */

#ifndef KERNEL_COMMON_H_
#define KERNEL_COMMON_H_

#include <cmath>

// The CUDA compiler includes its own runtime headers.
#ifdef HAVE_HIP

#include <hip/hip_runtime.h>

#define cudaError_t hipError_t
#define cudaSuccess hipSuccess

#define cudaGetDevice hipGetDevice
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaGetLastError hipGetLastError
#define cudaDeviceSynchronize hipDeviceSynchronize

#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaMemGetInfo hipMemGetInfo
#define cudaMemcpy hipMemcpy
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost

#endif /* HAVE_HIP */

namespace search {

// Defined inline so that each kernel file carries its own copy of the device code.
// HIP links the device code of each file separately.
__host__ __device__ inline bool device_pixel_valid(float value) { return isfinite(value); }

} /* namespace search */

#endif /* KERNEL_COMMON_H_ */
