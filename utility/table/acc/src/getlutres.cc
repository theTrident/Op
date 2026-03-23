#include "dtype.h"
#include "getlutres.h"
#include <omp.h>
#include <map>
#include <unordered_set>
#include <vector>
#include <cstdint>
#include <iostream>
#include <iomanip>

namespace lut_500_acc
{

std::map<fp32, std::vector<fp32>> dict_to_map(py::dict dict) {
    std::map<fp32, std::vector<fp32>> result;
    for (auto item : dict) {
        fp32 key = py::cast<fp32>(item.first);
        py::list values = py::cast<py::list>(item.second);
        std::vector<fp32> value_vector;
        for (auto value : values) {
            value_vector.push_back(py::cast<fp32>(value));
        }
        result[key] = value_vector;
    }
    return result;
}


FP32_ARRAY lut_fp32(FP32_ARRAY arr, DICT lut, std::vector<int> y, std::vector<int> g, std::vector<int> b)
{
    // lut_map  -> lut
    // arr_in   -> fp32     -> in
    // arr_out  -> fp32     -> out
    // arr_tmp  -> u32      -> tmp == for exp
    std::map<fp32, std::vector<fp32>> lut_map;
    lut_map = dict_to_map(lut);

    BUFFER_INFO buf_in = arr.request();
    fp32 *arr_in = (fp32 *)buf_in.ptr;
    size_t len = buf_in.size;
    auto out = FP32_ARRAY(buf_in.shape);
    fp32 *arr_out = (fp32 *)out.request().ptr;

    auto tmp = U32_ARRAY(buf_in.shape);
    u32 *arr_tmp = (u32 *)out.request().ptr;

    #pragma omp parallel for
    for(int i=0;i<len;++i){
        arr_tmp[i] = *(u32*)&arr_in[i];
    }

    // // [-1  0  1  2] -> 1 2 5   Yellow
    // std::unordered_set<u32> y_exp = {0x3F000000, 0x3F800000, 0x40000000, 0x40800000};
    // // [-5 -4 -3 -2] -> 1 2 2   Green
    // std::unordered_set<u32> g_exp = {0x3D000000, 0x3D800000, 0x3E000000, 0x3E800000};
    // // [-6  3] -> else -> 1 1   Blue
    // std::unordered_set<u32> b_exp = {0xBC800000, 0xC1000000};

    std::unordered_set<u32> y_exp;
    std::unordered_set<u32> g_exp;
    std::vector<u32> b_exp;
    for(int i=0;i<y.size();i++){
        y[i] += 127;
        y[i] = y[i] << 23;
        y_exp.emplace(y[i]);
    }
    for(int i=0;i<g.size();i++){
        g[i] += 127;
        g[i] = g[i] << 23;
        g_exp.emplace(g[i]);
    }
    for(int i=0;i<b.size();i++){
        b[i] += 127;
        b[i] = b[i] << 23;
        b_exp.push_back(b[i]);
    }

    const u32 mask_y_exp = 0xFFFC0000;    // 0b11111111111111000000000000000000
    const u32 mask_g_exp = 0xFFE00000;    // 0b11111111111000000000000000000000
    const u32 mask_b_exp = 0xFF800000;    // 0b11111111100000000000000000000000

    const u32 mask_exp = 0x7F800000;      // 0b01111111100000000000000000000000
    u32 exp = 0;
    u32 idx = 0;
    fp32 val = 0;
    
    #pragma omp parallel for private (exp, idx, val)
    for(int i=0; i<len; ++i){
        exp = arr_tmp[i];
        idx = arr_tmp[i];
        exp = exp & mask_exp;

        if(g_exp.find(exp)!=g_exp.end()){
            idx = idx & mask_g_exp;
        }
        else if(y_exp.find(exp)!=y_exp.end()){
            idx = idx & mask_y_exp;
        }
        else{
            if(exp >= b_exp[1]){
                idx = idx & 0x80000000 | b_exp[1];
            }else{
                idx = idx & 0x80000000 | b_exp[0];
            }
        }
        val = *(fp32*)&idx;
        arr_out[i] = arr_in[i] * lut_map[val][0] + lut_map[val][1];
    }
    return out;
}


FP32_ARRAY fp32_to_bf16(FP32_ARRAY arr)
{
    BUFFER_INFO buf_in = arr.request();
    fp32 *arr_in = (fp32 *)buf_in.ptr;
    size_t len = buf_in.size;
    
    auto out = FP32_ARRAY(buf_in.shape);
    fp32 *arr_out = (fp32 *)out.request().ptr;

    auto tmp = U32_ARRAY(buf_in.shape);
    u32 *arr_tmp = (u32 *)tmp.request().ptr;
    
    #pragma omp parallel for
    for(int i=0;i<len;++i){
        arr_tmp[i] = *(u32*)&arr_in[i];
    }

    const u32 mask_bf16 = 0xFFFF0000;
    const u32 mask_round = 0x00008000;

    #pragma omp parallel for
    for(int i=0; i<len; ++i){
        arr_tmp[i] += mask_round;
        arr_tmp[i] = arr_tmp[i] & mask_bf16;
        arr_out[i] = *(fp32*)&arr_tmp[i];
    }
    return out;
}


FP32_ARRAY fp32_to_tf32(FP32_ARRAY arr)
{
    BUFFER_INFO buf_in = arr.request();
    fp32 *arr_in = (fp32 *)buf_in.ptr;
    size_t len = buf_in.size;
    
    auto out = FP32_ARRAY(buf_in.shape);
    fp32 *arr_out = (fp32 *)out.request().ptr;

    auto tmp = U32_ARRAY(buf_in.shape);
    u32 *arr_tmp = (u32 *)tmp.request().ptr;
    
    #pragma omp parallel for
    for(int i=0;i<len;++i){
        arr_tmp[i] = *(u32*)&arr_in[i];
    }

    const u32 mask_tf32 = 0xFFFFE000;
    const u32 mask_round = 0x00001000;

    #pragma omp parallel for
    for(int i=0; i<len; ++i){
        arr_tmp[i] += mask_round;
        arr_tmp[i] = arr_tmp[i] & mask_tf32;
        arr_out[i] = *(fp32*)&arr_tmp[i];
    }
    return out;
}
}
