#include <pybind11/pybind11.h>
#include "dtype.h"
#include "getlutres.h"

PYBIND11_MODULE(lut_500_acc, m) {
    m.doc() = "Accelerate Library";
    m.def("lut_fp32", &lut_500_acc::lut_fp32, "get_lut_res_fp32");
    m.def("fp32_to_bf16", &lut_500_acc::fp32_to_bf16, "change_dtype_from_fp32_to_bf16");
    m.def("fp32_to_tf32", &lut_500_acc::fp32_to_tf32, "change_dtype_from_fp32_to_tf32");
}
