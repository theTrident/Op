from enum import Enum
from AGOPS.operator_compiler.task.common import KernelPool, RemapCellProxy
from AGOPS.utility.data import gen_shape


class TilingStatus(Enum):
    NORMAL = 0
    REMAIN = 1


def _use_single_core_fallback(tensor_info, attrs: dict = None) -> bool:
    if bool(getattr(tensor_info, "single_core_fallback", False)):
        return True
    if attrs is not None and bool(attrs.get("single_core_fallback", False)):
        return True
    return False


class KernelProxy(object):

    def __init__(self) -> None:
        self.kernel_pool = KernelPool()
        self.remap_cell_proxy = RemapCellProxy()

    def asset_barrier(self, kn, set_barriers, wait_barriers):
        kn.set_sbarrier(set_barriers)
        kn.set_wbarrier(wait_barriers)

    def load(self, kernel_tensors, tensor_info, tiling_statuses, attrs: dict = {}):
        single_core_fallback = _use_single_core_fallback(tensor_info, attrs)
        if tiling_statuses[0] == TilingStatus.NORMAL:
            var_unit = tensor_info.tiling_unit
        else:
            var_unit = tensor_info.remain_unit
        tiling_i_shape = gen_shape(kernel_tensors[0].shape, [tensor_info.tiling_axis], [var_unit])
        tiling_o_shape = gen_shape(kernel_tensors[1].shape, [tensor_info.tiling_axis], [var_unit])
        kernel_tensors[0].shape = tiling_i_shape
        kernel_tensors[1].shape = tiling_o_shape
        src_strides, dst_strides = self.remap_cell_proxy.gen_tcmtol2_strides(tensor_info, kernel_tensors)
        kernel_tensors[0] = kernel_tensors[0].clone(shape=tiling_i_shape, strides=src_strides)
        kernel_tensors[1] = kernel_tensors[1].clone(shape=tiling_o_shape, strides=dst_strides)
        cores = 1 if single_core_fallback else None
        if cores is None:
            return self.kernel_pool.gen_base_kernel('RDMA', [kernel_tensors[0], kernel_tensors[1]], attrs=attrs)
        return self.kernel_pool.gen_base_kernel('RDMA', [kernel_tensors[0], kernel_tensors[1]], cores=cores, attrs=attrs)

    def store(self, kernel_tensors, tensor_info, tiling_statuses, attrs: dict = {}):
        single_core_fallback = _use_single_core_fallback(tensor_info, attrs)
        if tiling_statuses[0] == TilingStatus.NORMAL:
            var_unit = tensor_info.tiling_unit
        else:
            var_unit = tensor_info.remain_unit
        tiling_i_shape = gen_shape(kernel_tensors[0].shape, [tensor_info.tiling_axis], [var_unit])
        tiling_o_shape = gen_shape(kernel_tensors[1].shape, [tensor_info.tiling_axis], [var_unit])
        kernel_tensors[0].shape = tiling_i_shape
        kernel_tensors[1].shape = tiling_o_shape
        src_strides, dst_strides = self.remap_cell_proxy.gen_l2totcm_strides(tensor_info, kernel_tensors)
        kernel_tensors[0] = kernel_tensors[0].clone(shape=tiling_i_shape, strides=src_strides)
        kernel_tensors[1] = kernel_tensors[1].clone(shape=tiling_o_shape, strides=dst_strides)
        cores = 1 if single_core_fallback else None
        if cores is None:
            return self.kernel_pool.gen_base_kernel('WDMA', [kernel_tensors[0], kernel_tensors[1]], attrs=attrs)
        return self.kernel_pool.gen_base_kernel('WDMA', [kernel_tensors[0], kernel_tensors[1]], cores=cores, attrs=attrs)

    def noc(self, kernel_tensors, tensor_info, tiling_statuses, attrs: dict = {}):
        return self.kernel_pool.gen_base_kernel('WDMA', [kernel_tensors[0], kernel_tensors[1]], attrs=attrs)

    '''gemm do not allow double dynamic'''

    def gemm(self, kernel_tensors, tensor_info, tiling_statuses, attrs: dict = {}):
        if tiling_statuses[0] == TilingStatus.NORMAL:
            var_unit = tensor_info.tiling_unit
        else:
            var_unit = tensor_info.remain_unit
        tiling_i_shape = gen_shape(kernel_tensors[0].shape, [tensor_info.tiling_axis], [var_unit])
        tiling_o_shape = gen_shape(kernel_tensors[-1].shape, [tensor_info.tiling_axis], [var_unit])
        kernel_tensors[0].shape = tiling_i_shape
        kernel_tensors[-1].shape = tiling_o_shape
        return self.kernel_pool.gen_base_kernel('Gemm', kernel_tensors, attrs=attrs)

    def reduce(self, kernel_tensors, tensor_info, tiling_statuses, attrs: dict = {}):
        if tiling_statuses[0] == TilingStatus.NORMAL:
            var_unit = tensor_info.tiling_unit
        else:
            var_unit = tensor_info.remain_unit
        tiling_i_shape = gen_shape(kernel_tensors[0].shape, [tensor_info.tiling_axis], [var_unit])
        tiling_o_shape = gen_shape(kernel_tensors[-1].shape, [tensor_info.tiling_axis], [var_unit])
        kernel_tensors[0].shape = tiling_i_shape
        kernel_tensors[-1].shape = tiling_o_shape
        if attrs['reduce'] == 'sum':
            name = 'ReduceSum'

        return self.kernel_pool.gen_base_kernel(name, kernel_tensors, attrs=attrs)

    def div_muls(self, kernel_tensors, tensor_info, tiling_statuses, attrs: dict = {}):
        if tiling_statuses[0] == TilingStatus.NORMAL:
            var_unit = tensor_info.tiling_unit
        else:
            var_unit = tensor_info.remain_unit
        tiling_i_shape = gen_shape(kernel_tensors[0].shape, [tensor_info.tiling_axis], [var_unit])
        tiling_o_shape = gen_shape(kernel_tensors[-1].shape, [tensor_info.tiling_axis], [var_unit])
        kernel_tensors[0].shape = tiling_i_shape
        kernel_tensors[-1].shape = tiling_o_shape
        return self.kernel_pool.gen_base_kernel('DivMuls', kernel_tensors, attrs=attrs)

    def vvv(self, kernel_tensors, tensor_info, tiling_statuses, attrs: dict = {}):
        single_core_fallback = _use_single_core_fallback(tensor_info, attrs)
        if tiling_statuses[0] == TilingStatus.NORMAL:
            var_unit = tensor_info.tiling_unit
        else:
            var_unit = tensor_info.remain_unit

        tiling_i_shape_0 = gen_shape(kernel_tensors[0].shape, [tensor_info.tiling_axis], [var_unit])
        if "broadcast" in attrs and len(kernel_tensors[1].shape) ==3:
            tiling_i_shape_1 = gen_shape(kernel_tensors[1].shape, [tensor_info.tiling_axis], [1])
        else:
            tiling_i_shape_1 = gen_shape(kernel_tensors[1].shape, [tensor_info.tiling_axis], [var_unit])
        tiling_o_shape = gen_shape(kernel_tensors[-1].shape, [tensor_info.tiling_axis], [var_unit])
        kernel_tensors[0].shape = tiling_i_shape_0
        kernel_tensors[1].shape = tiling_i_shape_1
        kernel_tensors[-1].shape = tiling_o_shape
        cores = 1 if single_core_fallback else None
        if cores is None:
            return self.kernel_pool.gen_base_kernel('VVV', kernel_tensors, attrs=attrs)
        return self.kernel_pool.gen_base_kernel('VVV', kernel_tensors, cores=cores, attrs=attrs)

    def vsv(self, kernel_tensors, tensor_info, tiling_statuses, attrs: dict = {}):
        if tiling_statuses[0] == TilingStatus.NORMAL:
            var_unit = tensor_info.tiling_unit
        else:
            var_unit = tensor_info.remain_unit
        tiling_i_shape = gen_shape(kernel_tensors[0].shape, [tensor_info.tiling_axis], [var_unit])
        tiling_o_shape = gen_shape(kernel_tensors[-1].shape, [tensor_info.tiling_axis], [var_unit])
        kernel_tensors[0].shape = tiling_i_shape
        kernel_tensors[-1].shape = tiling_o_shape
        return self.kernel_pool.gen_base_kernel('VSV', kernel_tensors, attrs=attrs)
