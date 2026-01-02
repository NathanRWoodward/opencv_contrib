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
 //M*/

#ifndef __OPENCV_CUDA_GRAY_CODE_PATTERN_HPP__
#define __OPENCV_CUDA_GRAY_CODE_PATTERN_HPP__

// We include the CPU version of the GrayCodePattern to reuse its Params structure for convenience.
#include "opencv2/structured_light/graycodepattern.hpp"

namespace cv { namespace cuda {
class CV_EXPORTS_W GrayCodePattern
{
public:
    static Ptr<GrayCodePattern>
        create(const cv::structured_light::GrayCodePattern::Params& parameters =
                   cv::structured_light::GrayCodePattern::Params());

    CV_WRAP
    virtual void setWhiteThreshold(size_t value) = 0;

    /** @brief Sets the value for black threshold, needed for decoding (shadowsmasks computation).
     *
     *  Black threshold is a number between 0-255 that represents the minimum brightness difference
     * required for valid pixels, between the fully illuminated (white) and the not illuminated
     * images (black); used in computeShadowMasks method.
     *
     *  @param value The desired black threshold value.
     *
     */
    CV_WRAP
    virtual void setBlackThreshold(size_t value) = 0;

    // CV_WRAP
    virtual void computeShadowMasks(InputArrayOfArrays blackImages,
                                    InputArrayOfArrays whiteImages,
                                    OutputArrayOfArrays shadowMasks) const = 0;


    virtual bool decode(const std::vector<std::vector<Mat>>& patternImages,
                        OutputArray disparityMap,
                        InputArrayOfArrays blackImages = noArray(),
                        InputArrayOfArrays whiteImages = noArray()) const = 0;
};
}}  // namespace cv::cuda
#endif /* __OPENCV_CUDA_GRAY_CODE_PATTERN_HPP__ */
