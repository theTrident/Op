from AGOPS.operator_compiler.task.common import DataOperation, LayoutKind, TensorInfo
from AGOPS.utility import L2, EngineName, AddrGenerator, TensorGenerator, map_of_bytes_width
from AGOPS.utility.data.shape_norm import is_dynamic_shape
from AGOPS.utility.task import ExprProxy
import numpy as np


class RemapCell(object):

    def __init__(self, m_operator_units: int = 16, channel_opeator_units: int = 16) -> None:
        self.core_size = L2.L2_GROUP_SIZE * L2.L2_GROUP_NUM // L2.DMA_UNITS
        self.m_base_unit = m_operator_units
        self.c_base_unit = channel_opeator_units

    def tcm_feature_load(self, shape, original_m, ele_bytes=2, operator_units=L2.DMA_UNITS):
        assert len(shape) == 3, 'wrong shape'
        hk, m, lk = shape
        len1 = hk
        str1 = original_m * lk * ele_bytes // operator_units
        len0 = m * lk * ele_bytes // operator_units
        strides = [[len0, len1, 1, 1], [1, str1, 0, 0]]
        return strides

    def tcm_kmk_feature_load(self, shape, original_hk, ele_bytes=2, operator_units=L2.DMA_UNITS):
        assert len(shape) == 3, 'wrong shape'
        hk, m, lk = shape
        len1 = hk
        str1 = m * lk * ele_bytes // operator_units
        len0 = m * lk * ele_bytes // operator_units
        strides = [[len0, len1, 1, 1], [1, str1, 0, 0]]
        return strides
    

    def l2_feature_write(self, m, k, ele_bytes=2):
        len0 = L2.CORE_NUM
        str0 = self.core_size
        len1 = (m + self.m_base_unit - 1) // self.m_base_unit * k // self.c_base_unit
        str1 = self.m_base_unit // L2.CORE_NUM * self.c_base_unit * ele_bytes // L2.DMA_UNITS
        strides = [[len0, len1, 1, 1], [str0, str1, 0, 0]]
        return strides
    

    def l2_kmk_feature_write(self, shape, ele_bytes=2):
        mh,kh,ml,kl = shape
        len2 = L2.CORE_NUM
        str2 = self.core_size
        len1 = kh
        str1 = ml * kl * ele_bytes// L2.DMA_UNITS
        len0 = ml * kl * ele_bytes// L2.DMA_UNITS
        str0 = 1
        strides = [[len0, len1, len2, 1], [str0, str1, str2, 0]]
        return strides

    def l2_kmk_feature_read(self, shape, ele_bytes=2):
        return self.l2_kmk_feature_write(shape, ele_bytes)


    def l2_feature_read(self, m, k, ele_bytes=2):
        return self.l2_feature_write(m, k, ele_bytes)

    def tcm_feature_write(self, shape, original_m, ele_bytes=2, operator_units=L2.DMA_UNITS):
        return self.tcm_feature_load(shape, original_m, ele_bytes, operator_units)

    def tcm_mk_load(self, m, k, ele_bytes=2, operator_units=L2.DMA_UNITS):
        len0 = m * k * ele_bytes // operator_units
        strides = [[len0, 1, 1, 1], [1, 0, 0, 0]]
        return strides

    def l2_mk_write(self, m, k, ele_bytes=2, axis: int = 0):
        assert m % 16 == 0, "unsupport m % 16 != 0"
        if axis == 0:
            hm = 4
            lm = 4
            m_pie = m // (hm * lm)
            len0 = (lm * k * ele_bytes + L2.DMA_UNITS - 1) // L2.DMA_UNITS
            str0 = 1
            len1 = L2.CORE_NUM
            str1 = self.core_size
            len2 = m_pie
            str2 = len0
        else:
            k_pie = k // 16
            len0 = (4 * k_pie * ele_bytes + L2.DMA_UNITS - 1) // L2.DMA_UNITS
            str0 = 1
            len1 = L2.CORE_NUM
            str1 = self.core_size
            len2 = m
            str2 = len0
        strides = [[len0, len1, len2, 1], [str0, str1, str2, 0]]
        return strides

    def l2_elewise_write(self, length, ele_bytes=2):
        one_core_length = length // L2.CORE_NUM
        len0 = (one_core_length * ele_bytes +L2.DMA_UNITS -1)// L2.DMA_UNITS 
        str0 = 1
        len1 = L2.CORE_NUM
        str1 = self.core_size
        strides = [[len0, len1, 1, 1], [str0, str1, 0, 0]]
        return strides

    def l2_elewise_load(self, length, ele_bytes=2):
        return self.l2_elewise_write(length, ele_bytes)

    def tcm_elewise_load(self, length, ele_bytes=2):
        len0 = (length * ele_bytes + L2.DMA_UNITS - 1) //  L2.DMA_UNITS
        strides = [[len0, 1, 1, 1], [1, 0, 0, 0]]
        return strides
        
    def tcm_elewise_write(self, length, ele_bytes=2):
        return self.tcm_elewise_load(length, ele_bytes)


class AddrGeneratorStrides(object):

    def __init__(self, channel_units=16) -> None:
        self.c_base_unit = channel_units

    '''k', m, k16'''

    def gen_norm_feature_addr_strides(self, shape, tiling_unit, ele_bytes):
        if len(shape)>3:
            _, hk, M, lk = shape
        else:
            hk, M, lk = shape
        len0 = (M + tiling_unit - 1) // tiling_unit
        str0 = tiling_unit * lk * ele_bytes
        len1 = 1
        str1 = 0
        return [[len0, len1], [str0, str1]]

    def gen_batch_feature_addr_strides(self, shape, tiling_unit, ele_bytes, batch=1):
        len1 = batch
        if len(shape) == 4:
            _, hk, M, lk = shape
            str1 = hk // batch * M * lk * map_of_bytes_width[ele_bytes]
        else:
            _, b, hk, M, lk = shape
            str1 = hk * M * lk * map_of_bytes_width[ele_bytes]
        len0 = (M + tiling_unit - 1) // tiling_unit
        str0 = tiling_unit * lk * ele_bytes
        return [[len0, len1], [str0, str1]]

    def gen_kmm16k16_feature_addr_strides(self, shape, tiling_unit, ele_bytes):
        hk, hm, lm, lk = shape
        if hk < 0 and hm*lm ==1 :
            len0 = hk // tiling_unit
            str0 = tiling_unit * hm *lm * lk * ele_bytes
            str1 = 0
            len1 = 1
        else:
            hk, hm, lm, lk = shape
            str1 = hm * lm * lk * ele_bytes
            len1 = hk
            len0 = (hm + tiling_unit - 1) // tiling_unit
            str0 = tiling_unit * lm * lk * ele_bytes
        return [[len0, len1], [str0, str1]]


    def gen_element_wise_addr_strides(self, shape, tile_units, ele_bytes):
        prod = 1
        for _ in range(0, len(shape)):
            prod *= shape[_]
        len0 = (prod + tile_units - 1) // tile_units
        str0 = tile_units * ele_bytes
        return [[len0, 1], [str0, 0]]
        '''m, k'''

    def gen_mk_feature_addr_strides(self, shape, tilling_unit, ele_bytes):
        if len(shape) == 2:
            shape = (1,*shape)
        _, M, *rest = shape
        len0 = (M + tilling_unit - 1) // tilling_unit
        if is_dynamic_shape(shape):
            str0 = ele_bytes * tilling_unit
            for i in range(2, len(shape), 1):
                str0 = str0 * shape[i]
        else:
            str0 = np.prod(shape[2:]) * ele_bytes * tilling_unit

        len1 = 1
        str1 = 0
        return [[len0, len1], [str0, str1]]


    def gen_m_feature_addr_strides(self, shape, tilling_unit, ele_bytes):
        *_, M = shape
        len0 = (M + tilling_unit - 1) // tilling_unit
        str0 = tilling_unit * ele_bytes
        # if is_dynamic_shape(shape):
        #     str0 = ele_bytes * tilling_unit
        #     for i in range(2, len(shape), 1):
        #         str0 = str0 * shape[i]
        # else:
        #     str0 = tilling_unit * ele_bytes

        len1 = 1
        str1 = 0
        return [[len0, len1], [str0, str1]]


class AddrGeneratorProxy(object):

    def __init__(self) -> None:
        self.addr_strides = AddrGeneratorStrides()
        self.read_idx = 0
        self.write_idx = 0

    def post_process(self, tensor_info, lengths, strides):
        if tensor_info.data_operation == DataOperation.LOAD:
            res = AddrGenerator(EngineName.rdma, self.read_idx, tensor_info.addr, 1, lengths, strides)
            self.read_idx += 1
        elif tensor_info.data_operation == DataOperation.STROE:
            res = AddrGenerator(EngineName.wdma, self.write_idx, tensor_info.addr, 1, lengths, strides)
            self.write_idx += 1
        else:
            assert False, "Invalid Input"
        return res

    def process(self, tensor_info):
        if tensor_info.src_layout == LayoutKind.KMK16:
            return self.gen_norm_feature_addr_generator(tensor_info)
        elif tensor_info.src_layout == LayoutKind.BKMK16:
            return self.gen_batch_feature_addr_generator(tensor_info)
        elif tensor_info.src_layout == LayoutKind.ELEMENT_WISE:
            return self.gen_elementwise_addr_generator(tensor_info)
        elif tensor_info.src_layout == LayoutKind.BNKN16K16:
            return self.gen_wt_generator(tensor_info)
        elif tensor_info.src_layout == LayoutKind.MK or tensor_info.src_layout == LayoutKind.M1:
            return self.gen_mk_feature_addr_generator(tensor_info)
        elif tensor_info.src_layout == LayoutKind.M:
            return self.gen_m_feature_addr_generator(tensor_info)
        elif tensor_info.src_layout == LayoutKind.KMM16K16:
            return self.gen_kmm16k16_feature_addr_generator(tensor_info)
        else:
            return None

    def gen_norm_feature_addr_generator(self, tensor_info: TensorInfo):
        lengths, strides = self.addr_strides.gen_norm_feature_addr_strides(tensor_info.shape, tensor_info.tiling_unit, tensor_info.ele_bytes)
        return self.post_process(tensor_info, lengths, strides)

    def gen_batch_feature_addr_generator(self, tensor_info: TensorInfo):
        lengths, strides = self.addr_strides.gen_batch_feature_addr_strides(tensor_info.shape, tensor_info.tiling_unit, tensor_info.ele_bytes,
                                                                            tensor_info.batch)

        return self.post_process(tensor_info, lengths, strides)

    def gen_kmm16k16_feature_addr_generator(self, tensor_info: TensorInfo):
        lengths, strides = self.addr_strides.gen_kmm16k16_feature_addr_strides(tensor_info.shape, tensor_info.tiling_unit, tensor_info.ele_bytes)

        return self.post_process(tensor_info, lengths, strides)

    def gen_elementwise_addr_generator(self, tensor_info: TensorInfo):
        lengths, strides = self.addr_strides.gen_element_wise_addr_strides(tensor_info.shape, tensor_info.tiling_unit, tensor_info.ele_bytes)
        return self.post_process(tensor_info, lengths, strides)

    def gen_wt_generator(self, tensor_info: TensorInfo):
        wt_strdes = np.prod(tensor_info.shape[2:]) * tensor_info.ele_bytes
        res = TensorGenerator(wt_stride=wt_strdes)
        return res

    def gen_addr_generator(self, tensor_info: TensorInfo):
        addr_generator = self.process(tensor_info)
        return addr_generator

    def gen_mk_feature_addr_generator(self, tensor_info: TensorInfo):
        lengths, strides = self.addr_strides.gen_mk_feature_addr_strides(tensor_info.shape, tensor_info.tiling_unit, tensor_info.ele_bytes)
        return self.post_process(tensor_info, lengths, strides)

    def gen_m_feature_addr_generator(self, tensor_info: TensorInfo):
        lengths, strides = self.addr_strides.gen_m_feature_addr_strides(tensor_info.shape, tensor_info.tiling_unit, tensor_info.ele_bytes)
        return self.post_process(tensor_info, lengths, strides)


class RemapCellProxy(object):

    def __init__(self) -> None:
        self.remap_cell = RemapCell()

    def gen_tcmtol2_strides(self, tensor_info, kernel_tensors):
        original_m = tensor_info.shape[tensor_info.tiling_axis]
        var_unit = kernel_tensors[0].shape[tensor_info.tiling_axis]
        single_core_fallback = bool(getattr(tensor_info, 'single_core_fallback', False))
        if single_core_fallback and tensor_info.src_layout in [LayoutKind.MK, LayoutKind.M1]:
            return None, None
        if tensor_info.src_layout in [LayoutKind.BKMK16, LayoutKind.KMK16]:
            k = kernel_tensors[0].shape[-3] * kernel_tensors[0].shape[-1]
            src_strides = self.remap_cell.tcm_feature_load(kernel_tensors[0].shape, original_m)
            if tensor_info.dst_layout == LayoutKind.KMK16:
                dst_strides = self.remap_cell.l2_feature_write(var_unit, k)
        elif tensor_info.src_layout == LayoutKind.KMM16K16:
            shape = kernel_tensors[0].shape
            m = shape[0]
            if ExprProxy(m) == ExprProxy(1) or \
                (len(shape) == 4 and ExprProxy(shape[1]*shape[2])==ExprProxy(1)):
                k = 1
                if is_dynamic_shape(shape[1:]):
                    for i in range(1, len(shape), 1):
                        k = k * shape[i]
                else:
                    k = np.prod(shape[1:])

                length = m*k
                src_strides = self.remap_cell.tcm_elewise_load(length, tensor_info.ele_bytes)
                dst_strides = None
            else:
                shape = (4,shape[0]//4,shape[1],shape[2])
                k = kernel_tensors[0].shape[-3] * kernel_tensors[0].shape[-1]
                src_strides = self.remap_cell.tcm_kmk_feature_load(kernel_tensors[0].shape, original_m,tensor_info.ele_bytes)
                dst_strides = self.remap_cell.l2_kmk_feature_write(shape,tensor_info.ele_bytes)
            
        elif tensor_info.src_layout == LayoutKind.MK:
            shape = kernel_tensors[0].shape
            m = shape[0]
            k = 1
            if is_dynamic_shape(shape[1:]):
                for i in range(1, len(shape), 1):
                    k = k * shape[i]
            else:
                k = np.prod(shape[1:])
            src_strides = self.remap_cell.tcm_mk_load(m, k)
            if kernel_tensors[1].core_map:
                dst_strides = self.remap_cell.l2_mk_write(var_unit, k, axis=kernel_tensors[1].core_map.axis)
            else:
                dst_strides = self.remap_cell.l2_mk_write(var_unit, k)
        elif tensor_info.src_layout == LayoutKind.M1:
            src_strides = None
            shape = kernel_tensors[0].shape
            k = 1
            if is_dynamic_shape(shape[1:]):
                for i in range(1, len(shape), 1):
                    k = k * shape[i]
            else:
                k = np.prod(shape[1:])
            if kernel_tensors['tile_n']:
                dst_strides = None
            else:
                # M1 data is consumed by m_packed compute as a contiguous row-scalar vector on each core.
                # Reusing MK(k=1) remap packs 4-row groups and breaks the row index mapping.
                dst_strides = self.remap_cell.l2_elewise_write(var_unit * k, tensor_info.ele_bytes)
        else:  # ELEWISE
            src_strides = self.remap_cell.tcm_elewise_load(var_unit,tensor_info.ele_bytes)
            dst_strides = self.remap_cell.l2_elewise_write(var_unit,tensor_info.ele_bytes)

        return src_strides, dst_strides

    def gen_l2totcm_strides(self, tensor_info, kernel_tensors):
        original_m = tensor_info.shape[tensor_info.tiling_axis]
        var_unit = kernel_tensors[0].shape[tensor_info.tiling_axis]
        single_core_fallback = bool(getattr(tensor_info, 'single_core_fallback', False))
        if single_core_fallback and tensor_info.src_layout in [LayoutKind.MK, LayoutKind.M1]:
            return None, None
        if tensor_info.src_layout == LayoutKind.KMK16 or tensor_info.src_layout == LayoutKind.BKMK16:
            k = kernel_tensors[0].shape[-3] * kernel_tensors[0].shape[-1]
            src_strides = self.remap_cell.l2_feature_read(var_unit, k)
            if tensor_info.dst_layout == LayoutKind.KMK16 or tensor_info.dst_layout == LayoutKind.BKMK16:
                dst_strides = self.remap_cell.tcm_feature_write(kernel_tensors[0].shape, original_m)
        elif tensor_info.src_layout == LayoutKind.KMM16K16:
            shape = kernel_tensors[0].shape
            m = shape[0]
            if ExprProxy(m) == ExprProxy(1):
                k = 1
                if is_dynamic_shape(shape[1:]):
                    for i in range(1, len(shape), 1):
                        k = k * shape[i]
                else:
                    k = np.prod(shape[1:])

                length = m*k
                dst_strides = self.remap_cell.tcm_elewise_load(length,tensor_info.ele_bytes)
                src_strides = None
            else:
                shape = (4,shape[0]//4,shape[1],shape[2])
                k = kernel_tensors[0].shape[-3] * kernel_tensors[0].shape[-1]
                dst_strides = self.remap_cell.tcm_kmk_feature_load(kernel_tensors[1].shape, original_m, tensor_info.ele_bytes)
                src_strides = self.remap_cell.l2_kmk_feature_write(shape, tensor_info.ele_bytes)
        elif tensor_info.src_layout == LayoutKind.MK:
            shape = kernel_tensors[0].shape
            m = shape[0]
            k = 1
            if is_dynamic_shape(shape[1:]):
                for i in range(1, len(shape), 1):
                    k = k * shape[i]
            else:
                k = np.prod(shape[1:])
            src_strides = self.remap_cell.l2_mk_write(var_unit, k, axis=kernel_tensors[0].core_map.axis)
            dst_strides = self.remap_cell.tcm_mk_load(m, k)
        else:
            src_strides = self.remap_cell.l2_elewise_write(var_unit,tensor_info.ele_bytes)
            dst_strides = self.remap_cell.tcm_elewise_load(var_unit,tensor_info.ele_bytes)

        return src_strides, dst_strides
