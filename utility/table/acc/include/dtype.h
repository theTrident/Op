#ifndef _FP32_DTYPE_H_
#define _FP32_DTYPE_H_
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

typedef uint32_t     u32;
typedef uint16_t     u16;
typedef uint8_t      u8;
typedef int32_t      i32;
typedef int16_t      i16;
typedef int8_t       i8;
typedef float        fp32;
typedef bool         flag;

namespace py = pybind11;

#define FP32_ARRAY      py::array_t<fp32>
#define BF16_ARRAY      py::array_t<u16>
#define U32_ARRAY       py::array_t<u32>
#define U16_ARRAY       py::array_t<u16>
#define I32_ARRAY       py::array_t<i32>
#define BUFFER_INFO     py::buffer_info
#define ARRY_SHAPE      std::vector<ssize_t>
#define I32_LIST        std::vector<i32>
#define U32_LIST        std::vector<u32>

#define DICT            py::dict 

template <typename T1, typename T2>
inline T2 view_as(T1 in_val){
    assert(sizeof(T1) == sizeof(T2));
    return *reinterpret_cast<T2*>(&in_val);
}

#endif
