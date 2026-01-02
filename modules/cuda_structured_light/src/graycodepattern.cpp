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
// Copyright (C) 2015, OpenCV Foundation, all rights reserved.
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
// M*/

#include <chrono>

#include "precomp.hpp"
#include <iostream>


using namespace cv;
using namespace cv::cuda;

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
// namespace cv::cuda::structured_light
namespace cv { namespace cuda { namespace device {

void computerShadowMask_gpu(const PtrStepSzb black,
                            const PtrStepSzb white,
                            PtrStepSzb shadow,
                            const size_t blackThreshold,
                            const size_t whiteThreshold,
                            cudaStream_t stream);

void decode_cam_gpu(const PtrStepSzb black,
                    const PtrStepSzb white,
                    const std::vector<Mat>& patterns,
                    cv::cuda::GpuMat& proj_cord,
                    const size_t blackThreshold,
                    const size_t whiteThreshold,
                    const size_t numOfColImgs,
                    const size_t numOfRowImgs,
                    cv::cuda::Stream& stream);

void decode_gpu(const cv::cuda::structured_light::CudaParams& cudaParams,
                const std::vector<Mat>& blackImages,
                const std::vector<Mat>& whiteImages,
                const std::vector<std::vector<Mat>>& patterns,
                cv::cuda::GpuMat& disparity,
                cv::cuda::Stream& stream);
}}}  // namespace cv::cuda::device

// namespace cv

namespace cv { namespace cuda {

class CV_EXPORTS_W GrayCodePattern_Impl CV_FINAL : public GrayCodePattern
{
public:
    // Constructor
    explicit GrayCodePattern_Impl(const cv::structured_light::GrayCodePattern::Params& parameters =
                                      cv::structured_light::GrayCodePattern::Params());

    void computeShadowMasks(InputArrayOfArrays blackImages,
                            InputArrayOfArrays whiteImages,
                            OutputArrayOfArrays shadowMasks) const;

    void setBlackThreshold(size_t value) CV_OVERRIDE
    {
        blackThreshold = value;
    }

    void setWhiteThreshold(size_t value) CV_OVERRIDE
    {
        whiteThreshold = value;
    }
    bool decode(const std::vector<std::vector<Mat>>& patternImages,
                OutputArray disparityMap,
                InputArrayOfArrays blackImages = noArray(),
                InputArrayOfArrays whiteImages = noArray()) const;

private:
    // Parameters
    cv::structured_light::GrayCodePattern::Params params;

    // The number of images of the pattern
    size_t numOfPatternImages;

    // The number of row images of the pattern
    size_t numOfRowImgs;

    // The number of column images of the pattern
    size_t numOfColImgs;

    // Number between 0-255 that represents the minimum brightness difference
    // between the fully illuminated (white) and the non - illuminated images (black)
    size_t blackThreshold;

    // Number between 0-255 that represents the minimum brightness difference
    // between the gray-code pattern and its inverse images
    size_t whiteThreshold;
};

GrayCodePattern_Impl::GrayCodePattern_Impl(
    const cv::structured_light::GrayCodePattern::Params& parameters) : params(parameters)
{
    blackThreshold = 40;  // 3D_underworld default value
    whiteThreshold = 5;  // 3D_underworld default value

    numOfColImgs = (size_t)ceil(log(double(params.width)) / log(2.0));
    numOfRowImgs = (size_t)ceil(log(double(params.height)) / log(2.0));
    numOfPatternImages = 2 * numOfColImgs + 2 * numOfRowImgs;
}

// Computes the shadows occlusion where we cannot reconstruct the model
void GrayCodePattern_Impl::computeShadowMasks(InputArrayOfArrays blackImages,
                                              InputArrayOfArrays whiteImages,
                                              OutputArrayOfArrays shadowMasks) const
{
    std::vector<Mat>& whiteImages_ = *(std::vector<Mat>*)whiteImages.getObj();
    std::vector<Mat>& blackImages_ = *(std::vector<Mat>*)blackImages.getObj();
    std::vector<Mat>& shadowMasks_ = *(std::vector<Mat>*)shadowMasks.getObj();

    shadowMasks_.resize(whiteImages_.size());

    int cam_width = whiteImages_[0].cols;
    int cam_height = whiteImages_[0].rows;

    // TODO: parallelize for
    for (int k = 0; k < (int)shadowMasks_.size(); k++)
    {
        shadowMasks_[k] = Mat(cam_height, cam_width, CV_8U);
        GpuMat gpu_black(cam_height, cam_width, CV_8U);
        GpuMat gpu_white(cam_height, cam_width, CV_8U);

        gpu_black.upload(blackImages_[k]);
        gpu_white.upload(whiteImages_[k]);

        GpuMat gpu_shadow(cam_height, cam_width, CV_8U);
        device::computerShadowMask_gpu(
            gpu_black,
            gpu_white,
            gpu_shadow,
            blackThreshold,
            whiteThreshold,
            0);
        gpu_shadow.download(shadowMasks_[k]);

        /*for (int i = 0; i < cam_width; i++) {
            for (int j = 0; j < cam_height; j++) {
                double white = whiteImages_[k].at<uchar>(Point(i, j));
                double black = blackImages_[k].at<uchar>(Point(i, j));

                if (abs(white - black) > blackThreshold) {
                    shadowMasks_[k].at<uchar>(Point(i, j)) = (uchar)1;
                } else {
                    shadowMasks_[k].at<uchar>(Point(i, j)) = (uchar)0;
                }
            }
        }*/
    }
}


bool GrayCodePattern_Impl::decode(const std::vector<std::vector<Mat>>& patternImages,
                                  OutputArray disparityMap,
                                  InputArrayOfArrays blackImages,
                                  InputArrayOfArrays whiteImages) const
{
    std::vector<Mat>& whiteImages_ = *(std::vector<Mat>*)whiteImages.getObj();
    std::vector<Mat>& blackImages_ = *(std::vector<Mat>*)blackImages.getObj();
    const std::vector<std::vector<Mat>>& acquired_patterns = patternImages;

    cv::cuda::structured_light::CudaParams cudaParams;
    cudaParams.blackThreshold = blackThreshold;
    cudaParams.whiteThreshold = whiteThreshold;
    cudaParams.numOfColImgs = numOfColImgs;
    cudaParams.numOfRowImgs = numOfRowImgs;
    cudaParams.camSize = make_int2(acquired_patterns[0][0].cols, acquired_patterns[0][0].rows);
    cudaParams.projSize = make_int2(params.width, params.height);
    cudaParams.numPatterns = numOfPatternImages;

    Mat& disparityMap_ = *(Mat*)disparityMap.getObj();
    disparityMap_ = Mat(cudaParams.camSize.y, cudaParams.camSize.x, CV_32F, float(0));
    GpuMat gpu_disparityMap(cudaParams.camSize.y, cudaParams.camSize.x, CV_32F);

    cv::cuda::Stream streamA;
    device::decode_gpu(
        cudaParams,
        blackImages_,
        whiteImages_,
        acquired_patterns,
        gpu_disparityMap,
        streamA);
    gpu_disparityMap.download(disparityMap_);
    return true;

    // auto start = std::chrono::high_resolution_clock::now();


    // auto shadowEnd = std::chrono::high_resolution_clock::now();

    // int cam_width = acquired_patterns[0][0].cols;
    // int cam_height = acquired_patterns[0][0].rows;

    // Point projPixel;

    //// Storage for the pixels of the two cams that correspond to the same pixel of the projector
    // std::vector<std::vector<std::vector<Point>>> camsPixels;
    // camsPixels.resize(acquired_patterns.size());

    // if (streamA)
    //{
    //     std::cout << "Using CUDA stream for GrayCodePattern decode" << std::endl;
    // }
    //// TODO: parallelize for (k and j)
    // GpuMat gpu_black(cam_height, cam_width, CV_8U);
    // GpuMat gpu_white(cam_height, cam_width, CV_8U);
    ////  std::vector<cv::cuda::GpuMat> gpu_patterns(acquired_pattern[0].size());
    // GpuMat gpu_proj_cords(cam_height, cam_width, CV_32SC2, cv::Scalar(-1, -1));

    // for (size_t k = 0; k < acquired_patterns.size(); k++)
    //{
    //     camsPixels[k].resize(params.height * params.width);


    //    gpu_black.upload(blackImages_[k], streamA);
    //    gpu_white.upload(whiteImages_[k], streamA);


    //    // for (size_t j = 0; j < acquired_pattern[k].size(); j++)
    //    //{
    //    //     gpu_patterns[j].upload(acquired_pattern[k][j]);
    //    // }


    //    device::decode_cam_gpu(
    //        gpu_black,
    //        gpu_white,
    //        acquired_patterns[k],
    //        gpu_proj_cords,
    //        blackThreshold,
    //        whiteThreshold,
    //        numOfColImgs,
    //        numOfRowImgs,
    //        streamA);

    //    //   streamA.waitForCompletion();


    //    Mat proj_cords_host;
    //    gpu_proj_cords.download(proj_cords_host);

    //    for (int i = 0; i < cam_width; i++)
    //    {
    //        for (int j = 0; j < cam_height; j++)
    //        {
    //            auto val = proj_cords_host.at<cv::Vec2i>(j, i);
    //            projPixel = Point(val[0], val[1]);
    //            if (projPixel.x < 0 || projPixel.x >= cam_width || projPixel.y < 0 ||
    //                projPixel.y >= cam_height)
    //            {
    //                continue;
    //            }


    //            camsPixels[k][projPixel.x * params.height + projPixel.y].push_back(Point(i, j));
    //        }
    //    }

    //// Release GPU memory
    // gpu_black.release();
    // gpu_white.release();
    // for (size_t j = 0; j < acquired_pattern[k].size(); j++)
    //{
    //     gpu_patterns[j].release();
    // }
    // proj_cords.release();

    // proj_cords_host.release();


    // Allow reuse of gpu_black
    //}
    //
    // auto camsPixelsEnd = std::chrono::high_resolution_clock::now();
    //
    // std::vector<Point> cam1Pixs, cam2Pixs;
    //
    // Mat& disparityMap_ = *(Mat*)disparityMap.getObj();
    // disparityMap_ = Mat(cam_height, cam_width, CV_64F, double(0));
    //
    // for (int i = 0; i < params.width; i++)
    //{
    //    for (int j = 0; j < params.height; j++)
    //    {
    //        cam1Pixs = camsPixels[0][i * params.height + j];
    //        cam2Pixs = camsPixels[1][i * params.height + j];
    //
    //        if (cam1Pixs.size() == 0 || cam2Pixs.size() == 0)
    //            continue;
    //
    //        Point p1;
    //        Point p2;
    //
    //        double sump1x = 0;
    //        double sump2x = 0;
    //
    //        for (int c1 = 0; c1 < (int)cam1Pixs.size(); c1++)
    //        {
    //            p1 = cam1Pixs[c1];
    //            sump1x += p1.x;
    //        }
    //        for (int c2 = 0; c2 < (int)cam2Pixs.size(); c2++)
    //        {
    //            p2 = cam2Pixs[c2];
    //            sump2x += p2.x;
    //        }
    //
    //        sump2x /= cam2Pixs.size();
    //        sump1x /= cam1Pixs.size();
    //        for (int c1 = 0; c1 < (int)cam1Pixs.size(); c1++)
    //        {
    //            p1 = cam1Pixs[c1];
    //            disparityMap_.at<double>(p1.y, p1.x) = (double)(sump2x - sump1x);
    //        }
    //
    //        sump2x = 0;
    //        sump1x = 0;
    //    }
    //}
    // auto disparityEnd = std::chrono::high_resolution_clock::now();
    //
    // std::cout
    //    << "Shadow masks time: "
    //    << std::chrono::duration_cast<std::chrono::milliseconds>(shadowEnd - start).count() << "
    //    ms"
    //    << std::endl
    //    << "Cams pixels time: "
    //    << std::chrono::duration_cast<std::chrono::milliseconds>(camsPixelsEnd -
    //    shadowEnd).count()
    //    << " ms" << std::endl
    //    << "Disparity map time: "
    //    << std::chrono::duration_cast<std::chrono::milliseconds>(disparityEnd -
    //    camsPixelsEnd).count()
    //    << " ms" << std::endl
    //    << "Total time: "
    //    << std::chrono::duration_cast<std::chrono::milliseconds>(disparityEnd - start).count() <<
    //    " ms"
    //    << std::endl;
    //
    // return true;
}

Ptr<GrayCodePattern>
    GrayCodePattern::create(const cv::structured_light::GrayCodePattern::Params& parameters)
{
    return makePtr<GrayCodePattern_Impl>(parameters);
}
}}  // namespace cv::cuda
