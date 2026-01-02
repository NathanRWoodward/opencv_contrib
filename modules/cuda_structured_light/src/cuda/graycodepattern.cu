/*M///////////////////////////////////////////////////////////////////////////////////////
//
//  IMPORTANT: READ BEFORE DOWNLOADING, COPYING, INSTALLING OR USING.
//
//  By downloading, copying, installing or using the software you agree to this license.
//  If you do not agree to this license, do not download, install,
//  copy or use the software.
//
//
//                           License Agreement
//                For Open Source Computer Vision Library
//
// Copyright (C) 2000-2008, Intel Corporation, all rights reserved.
// Copyright (C) 2009, Willow Garage Inc., all rights reserved.
// Third party copyrights are property of their respective owners.
//
// Redistribution and use in source and binary forms, with or without modification,
// are permitted provided that the following conditions are met:
//
//   * Redistribution's of source code must retain the above copyright notice,
//     this list of conditions and the following disclaimer.
//
//   * Redistribution's in binary form must reproduce the above copyright notice,
//     this list of conditions and the following disclaimer in the documentation
//     and/or other materials provided with the distribution.
//
//   * The name of the copyright holders may not be used to endorse or promote products
//     derived from this software without specific prior written permission.
//
// This software is provided by the copyright holders and contributors "as is" and
// any express or implied warranties, including, but not limited to, the implied
// warranties of merchantability and fitness for a particular purpose are disclaimed.
// In no event shall the Intel Corporation or contributors be liable for any direct,
// indirect, incidental, special, exemplary, or consequential damages
// (including, but not limited to, procurement of substitute goods or services;
// loss of use, data, or profits; or business interruption) however caused
// and on any theory of liability, whether in contract, strict liability,
// or tort (including negligence or otherwise) arising in any way out of
// the use of this software, even if advised of the possibility of such damage.
//
//M*/

#if !defined CUDA_DISABLER

#    include "opencv2/core/cuda/common.hpp"
#    include "opencv2/core/cuda/transform.hpp"
#    include "opencv2/core/cuda/functional.hpp"
#    include "opencv2/core/cuda/reduce.hpp"
#    include "opencv2/cudev.hpp"
#    include "opencv2/cudev/util/atomic.hpp"
#    include <cuda_runtime.h>
#    include <cooperative_groups.h>
namespace cv { namespace cuda { namespace structured_light {
typedef struct
{
    size_t blackThreshold;
    size_t whiteThreshold;

    size_t numOfColImgs;
    size_t numOfRowImgs;

    size_t numPatterns;

    int2 camSize;
    int2 projSize;
} CudaParams;
}}}  // namespace cv::cuda::structured_light
namespace cv { namespace cuda { namespace device {


__constant__ cv::cuda::structured_light::CudaParams params;

__global__ void
    computerShadowMask(const PtrStepSzb black, const PtrStepSzb white, PtrStepSzb shadow)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < black.cols && y < black.rows)
    {
        uchar b = black(y, x);
        uchar w = white(y, x);
        shadow(y, x) = (abs(w - b) > params.blackThreshold) ? 255 : 0;
    }
}

void computerShadowMask_gpu(const PtrStepSzb black,
                            const PtrStepSzb white,
                            PtrStepSzb shadow,
                            const size_t blackThreshold,
                            const size_t whiteThreshold,
                            cudaStream_t stream)
{
    // cudaSafeCall(
    //     cudaMemcpyToSymbol(::cv::cuda::device::blackThreshold, &blackThreshold, sizeof(size_t)));

    // cudaSafeCall(
    //     cudaMemcpyToSymbol(::cv::cuda::device::whiteThreshold, &whiteThreshold, sizeof(size_t)));

    dim3 block(16, 16);
    dim3 grid(divUp(black.cols, block.x), divUp(black.rows, block.y));
    computerShadowMask<<<grid, block, 0, stream>>>(black, white, shadow);
    cudaSafeCall(cudaGetLastError());
}

__device__ int graycode_to_decimal(int graycode)
{
    int decimal = 0;
    for (; graycode; graycode = graycode >> 1)
    {
        decimal ^= graycode;
    }
    return decimal;
}


__global__ void decode_cam(const PtrStepSzb black,
                           const PtrStepSzb white,
                           cv::cuda::PtrStepSz<uchar>* patterns,
                           cv::cuda::PtrStepSz<int2> proj_cord)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Check for image bounds
    if (x >= black.cols || y >= black.rows)
    {
        return;
    }
    if (x < proj_cord.cols && y < proj_cord.rows)
    {
        ;
    }
    else
    {
        return;
    }
    // Initialize projector coordinates to invalid value
    proj_cord(y, x) = make_int2(-1, -1);


    uchar b = black(y, x);
    uchar w = white(y, x);

    // Check if the pixel is in shadow region
    if (abs(w - b) <= params.blackThreshold)
    {
        return;
    }

    // Locate the corresponding projector pixel for this camera pixel
    int colCode = 0;
    int rowCode = 0;

    // Process column images
    for (size_t i = 0; i < params.numOfColImgs; ++i)
    {
        uchar lightVal = patterns[i * 2](y, x);
        uchar darkVal = patterns[i * 2 + 1](y, x);

        // Check for sufficent contrast between light and dark pattern
        if (abs(lightVal - darkVal) < params.whiteThreshold)
        {
            return;
        }

        // Determine if this bit is a 0 or 1
        if (lightVal > darkVal)
        {
            // Bit is a 1
            colCode |= (1 << (params.numOfColImgs - i - 1));
        }
        else
        {
            // Bit is a 0
            // Do nothing since the bit is already initialized to 0
        }
    }


    // Process row images
    for (size_t i = 0; i < params.numOfRowImgs; ++i)
    {
        uchar lightVal = patterns[i * 2 + params.numOfColImgs * 2](y, x);
        uchar darkVal = patterns[i * 2 + params.numOfColImgs * 2 + 1](y, x);

        // Check for sufficent contrast between light and dark pattern
        if (abs(lightVal - darkVal) < params.whiteThreshold)
        {
            return;
        }
        // Determine if this bit is a 0 or 1
        if (lightVal > darkVal)
        {
            // Bit is a 1
            rowCode |= (1 << (params.numOfRowImgs - i - 1));
        }
        else
        {
            // Bit is a 0
            // Do nothing since the bit is already initialized to 0
        }
    }


    // Decode the greycode to decimal proejctor pixel coordinates
    int projX = graycode_to_decimal(colCode);
    int projY = graycode_to_decimal(rowCode);
    // if (projX < 0 || projX >= 240 || projY < 0 || projY >= 150)
    //{
    //     return;
    // }
    //  proj_cord(y, x).x = projX;
    //  proj_cord(y, x).y = projY;
    proj_cord(y, x) = make_int2(projX, projY);
    return;
}

void decode_cam_gpu(const PtrStepSzb black,
                    const PtrStepSzb white,
                    const std::vector<Mat>& patterns,
                    cv::cuda::GpuMat& proj_cord,
                    const size_t blackThreshold,
                    const size_t whiteThreshold,
                    const size_t numOfColImgs,
                    const size_t numOfRowImgs,
                    cv::cuda::Stream& stream)
{
    // cudaSafeCall(
    //     cudaMemcpyToSymbol(::cv::cuda::device::blackThreshold, &blackThreshold, sizeof(size_t)));
    // cudaSafeCall(
    //     cudaMemcpyToSymbol(::cv::cuda::device::whiteThreshold, &whiteThreshold, sizeof(size_t)));
    // cudaSafeCall(
    //     cudaMemcpyToSymbol(::cv::cuda::device::numOfColImgs, &numOfColImgs, sizeof(size_t)));
    // cudaSafeCall(
    //     cudaMemcpyToSymbol(::cv::cuda::device::numOfRowImgs, &numOfRowImgs, sizeof(size_t)));

    // cudaStream_t s = cv::cuda::StreamAccessor::getStream(stream);


    // int n = static_cast<int>(patterns.size());
    // std::vector<cv::cuda::GpuMat> device_mats(n);
    // for (int i = 0; i < n; ++i)
    //{
    //     device_mats[i].upload(patterns[i], stream);
    // }

    // std::vector<cv::cuda::PtrStepSz<uchar>> h_headers(n);
    // for (int i = 0; i < n; ++i)
    //{
    //     h_headers[i] = device_mats[i];  // Automatic conversion
    // }

    // cv::cuda::PtrStepSz<uchar>* d_headers;
    // cudaMallocAsync(&d_headers, n * sizeof(cv::cuda::PtrStepSz<uchar>), s);
    // cudaMemcpyAsync(d_headers,
    //                 h_headers.data(),
    //                 n * sizeof(cv::cuda::PtrStepSz<uchar>),
    //                 cudaMemcpyHostToDevice,
    //                 s);


    // dim3 block(32, 8);
    // dim3 grid(divUp(black.cols, block.x), divUp(black.rows, block.y));
    //// decode_cam<<<grid, block, 0, s>>>(black, white, d_headers, proj_cord);
    // decode_cam<<<grid, block, 0, s>>>(black, white, d_headers, proj_cord);


    //// stream.waitForCompletion();
    // cudaSafeCall(cudaGetLastError());

    // cudaFreeAsync(d_headers, s);

    //  cudaDeviceSynchronize();
}

__device__ int3 GetNdx()
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;
    return make_int3(x, y, z);
}

__global__ void decode(cv::cuda::PtrStepSz<uchar>* images,
                       unsigned long long int* sums,
                       unsigned long long int* counts,
                       long* cam0_projNdx,
                       cv::cuda::PtrStepSz<float1> disparity)
{
    int3 ndx = GetNdx();

    int camNdx = ndx.z;
    int camOffset = camNdx * (2 + params.numPatterns);
    long globalCamPixelNdx = ndx.x + ndx.y * params.camSize.x;

    int blackNdx = camOffset + 0;
    int whiteNdx = camOffset + 1;
    int patternStartNdx = camOffset + 2;

    bool projectorCoordsValid = false;
    int2 camMatchedProjPixel = make_int2(-1, -1);


    int nProjectorPixels = params.projSize.x * params.projSize.y;
    int projPixelNdx = -1;

    // ==== Determine if we are within camera image bounds ====
    if (ndx.x < params.camSize.x && ndx.y < params.camSize.y && ndx.z < 2)
    {
        if (camNdx == 0)
        {
            cam0_projNdx[globalCamPixelNdx] = -1;
        }

        // Get black and white image values
        uchar blackValue = images[blackNdx](ndx.y, ndx.x);
        uchar whiteValue = images[whiteNdx](ndx.y, ndx.x);

        // Verify that the pixel is not in shadow region
        if (abs(whiteValue - blackValue) > params.blackThreshold)
        {
            // ==== Decode matching projector coordinates from pattern images ====
            projectorCoordsValid = true;

            int colCode = 0;
            int rowCode = 0;

            // Process column image graycode patterns
            for (size_t i = 0; i < params.numOfColImgs; ++i)
            {
                uchar lightVal = images[patternStartNdx + i * 2](ndx.y, ndx.x);
                uchar darkVal = images[patternStartNdx + i * 2 + 1](ndx.y, ndx.x);

                // Check for sufficent contrast between light and dark pattern
                if (abs(lightVal - darkVal) < params.whiteThreshold)
                {
                    projectorCoordsValid = false;
                }

                // Determine if this bit is a 0 or 1
                if (lightVal > darkVal)
                {
                    // Bit is a 1
                    colCode |= (1 << (params.numOfColImgs - i - 1));
                }
            }

            // Process row image graycode patterns
            for (size_t i = 0; i < params.numOfRowImgs; ++i)
            {
                uchar lightVal =
                    images[patternStartNdx + i * 2 + params.numOfColImgs * 2](ndx.y, ndx.x);
                uchar darkVal =
                    images[patternStartNdx + i * 2 + params.numOfColImgs * 2 + 1](ndx.y, ndx.x);

                // Check for sufficent contrast between light and dark pattern
                if (abs(lightVal - darkVal) < params.whiteThreshold)
                {
                    projectorCoordsValid = false;
                }
                // Determine if this bit is a 0 or 1
                if (lightVal > darkVal)
                {
                    // Bit is a 1
                    rowCode |= (1 << (params.numOfRowImgs - i - 1));
                }
            }

            // Decode the greycode to decimal proejctor pixel coordinates
            if (projectorCoordsValid)
            {
                colCode = graycode_to_decimal(colCode);
                rowCode = graycode_to_decimal(rowCode);
                camMatchedProjPixel = make_int2(colCode, rowCode);

                // Verify that decoded projector pixel is within projector bounds
                if (camMatchedProjPixel.x < 0 || camMatchedProjPixel.x >= params.projSize.x ||
                    camMatchedProjPixel.y < 0 || camMatchedProjPixel.y >= params.projSize.y)
                {
                    projectorCoordsValid = false;
                }
                else
                {
                    // Accumulate sum and count for this projector pixel
                    // Be sure to target the correct camera's sum and count registers
                    projPixelNdx = camMatchedProjPixel.x;
                    projPixelNdx += camMatchedProjPixel.y * params.projSize.x;
                    projPixelNdx += camNdx * nProjectorPixels;

                    if (camNdx == 0)
                    {
                        // Store the mapping from camera pixel to projector pixel for camera 0 for
                        // use in the next kernel pass

                        cam0_projNdx[globalCamPixelNdx] = projPixelNdx;
                    }

                    // cv::cudev::atomicAdd(&counts[projPixelNdx], 1);
                    atomicAdd(&sums[projPixelNdx], ndx.x);
                    atomicAdd(&counts[projPixelNdx], 1);
                }
            }
        }
    }
}
__global__ void disparity_kernel(cv::cuda::PtrStepSz<uchar>* images,
                                 unsigned long long int* sums,
                                 unsigned long long int* counts,
                                 long* cam0_projNdx,
                                 cv::cuda::PtrStepSz<float1> disparity)
{
    int3 ndx = GetNdx();
    int nProjectorPixels = params.projSize.x * params.projSize.y;

    if (ndx.x < params.camSize.x && ndx.y < params.camSize.y && ndx.z == 0)
    {
        long globalCamPixelNdx = ndx.x + ndx.y * params.camSize.x;
        long projPixelNdx = cam0_projNdx[globalCamPixelNdx];
        if (projPixelNdx >= 0)
        {
            if (counts[projPixelNdx] == 0 || counts[projPixelNdx + nProjectorPixels] == 0)
            {
                // No valid matches for one or both cameras
                return;
            }
            float mean_cam_0 = static_cast<double>(sums[projPixelNdx]) / counts[projPixelNdx];
            projPixelNdx += nProjectorPixels;
            float mean_cam_1 = static_cast<double>(sums[projPixelNdx]) / counts[projPixelNdx];

            float disp = mean_cam_1 - mean_cam_0;
            disparity(ndx.y, ndx.x).x = disp;
        }
    }
}

void decode_gpu(const cv::cuda::structured_light::CudaParams& cudaParams,
                const std::vector<Mat>& blackImages,
                const std::vector<Mat>& whiteImages,
                const std::vector<std::vector<Mat>>& patterns,
                cv::cuda::GpuMat& disparity,
                cv::cuda::Stream& stream)
{
    cudaStream_t s = cv::cuda::StreamAccessor::getStream(stream);

    // Upload params
    cudaSafeCall(cudaMemcpyToSymbolAsync(
        ::cv::cuda::device::params,
        &cudaParams,
        sizeof(cv::cuda::structured_light::CudaParams),
        0,
        cudaMemcpyHostToDevice,
        s));

    // Upload images to GPU
    // Order = black0, white0, pattern0_0, pattern0_1, ..., black1, white1, pattern1_0,
    int nCams = 2;
    int nPatterns = cudaParams.numPatterns;
    int nImagesPerCam = 2 + nPatterns;  // black, white, patterns
    int nTotalImages = nCams * nImagesPerCam;
    std::vector<cv::cuda::GpuMat> gpu_images(nTotalImages);
    for (int i = 0; i < nCams; ++i)
    {
        gpu_images[i * nImagesPerCam + 0].upload(blackImages[i], stream);  // black
        gpu_images[i * nImagesPerCam + 1].upload(whiteImages[i], stream);  // white
        for (int j = 0; j < nPatterns; ++j)
        {
            gpu_images[i * nImagesPerCam + 2 + j].upload(patterns[i][j], stream);  // patterns
        }
    }
    // Create pointers to device images on host
    std::vector<cv::cuda::PtrStepSz<uchar>> cpu_images_ptrs(nTotalImages);
    for (int i = 0; i < nTotalImages; ++i)
    {
        cpu_images_ptrs[i] = gpu_images[i];
    }

    // Allocate pointers to device images on device
    cv::cuda::PtrStepSz<uchar>* gpu_images_ptrs;
    cudaMallocAsync(&gpu_images_ptrs, nTotalImages * sizeof(cv::cuda::PtrStepSz<uchar>), s);
    // Copy pointers to device images to device
    cudaMemcpyAsync(gpu_images_ptrs,
                    cpu_images_ptrs.data(),
                    nTotalImages * sizeof(cv::cuda::PtrStepSz<uchar>),
                    cudaMemcpyHostToDevice,
                    s);

    // Allocate pointers for the sum and count registers
    int nRegisters = 2 * cudaParams.projSize.x * cudaParams.projSize.y;
    unsigned long long int* gpu_sums;
    unsigned long long int* gpu_counts;
    // Also allocate projector coordinate map for camera 0
    long* cam0_projNdx;
    cudaMallocAsync(&gpu_sums, nRegisters * sizeof(unsigned long long int), s);
    cudaMallocAsync(&gpu_counts, nRegisters * sizeof(unsigned long long int), s);
    cudaMallocAsync(&cam0_projNdx, cudaParams.camSize.x * cudaParams.camSize.y * sizeof(long), s);

    // Initialize registers
    cudaSafeCall(cudaMemsetAsync(gpu_sums, 0, nRegisters * sizeof(unsigned long long int), s));
    cudaSafeCall(cudaMemsetAsync(gpu_counts, 0, nRegisters * sizeof(unsigned long long int), s));
    cudaSafeCall(cudaMemsetAsync(cam0_projNdx,
                                 -1,
                                 cudaParams.camSize.x * cudaParams.camSize.y * sizeof(long),
                                 s));

    dim3 block(32, 8, 1);

    dim3 indexes(max(cudaParams.camSize.x, cudaParams.projSize.x),
                 max(cudaParams.camSize.y, cudaParams.projSize.y),
                 nCams);

    dim3 grid(divUp(indexes.x, block.x), divUp(indexes.y, block.y), divUp(indexes.z, block.z));
    // decode_cam<<<grid, block, 0, s>>>(black, white, d_headers, proj_cord);

    decode<<<grid, block, 0, s>>>(gpu_images_ptrs, gpu_sums, gpu_counts, cam0_projNdx, disparity);

    disparity_kernel<<<grid, block, 0, s>>>(
        gpu_images_ptrs,
        gpu_sums,
        gpu_counts,
        cam0_projNdx,
        disparity);

    cudaSafeCall(cudaGetLastError());

    // Free device pointers
    cudaFreeAsync(gpu_images_ptrs, s);
    cudaFreeAsync(gpu_sums, s);
    cudaFreeAsync(gpu_counts, s);
    cudaFreeAsync(cam0_projNdx, s);
}

}}}  // namespace cv::cuda::device

#endif  // CUDA_DISABLER
