#ifndef _GET_LUT_RES_H_
#define _GET_LUT_RES_H_

#include "dtype.h"

namespace lut_500_acc{

    FP32_ARRAY lut_fp32(FP32_ARRAY arr, DICT lut, std::vector<int> y, std::vector<int> g, std::vector<int> b);
    FP32_ARRAY fp32_to_bf16(FP32_ARRAY arr);
    FP32_ARRAY fp32_to_tf32(FP32_ARRAY arr);

}


#endif