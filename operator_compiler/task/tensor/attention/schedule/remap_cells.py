from abc import abstractmethod
import numpy as np
from AGOPS.utility import L2, SHTensor, map_of_bytes_width
from AGOPS.operator_compiler.task.tensor.attention.helper import SplitMode, GraphMode, SideMode


class RemapCells(object):

    def __init__(self, var_list, head_dim, normal_vars, i_size, o_size, heads) -> None:
        self.var_list = var_list
        self.head_dim = head_dim
        self.normal_vars = normal_vars
        self.core_strides = L2.L2_SIZE // L2.DMA_UNITS
        self.c16 = 16
        self.m16 = 16
        self.loop_times_list = [(self.var_list[0] / self.normal_vars[0]), (self.var_list[1] / self.normal_vars[1]),
                                (self.var_list[1] / self.normal_vars[2])]
        self.remain_vars = [(self.var_list[0] % self.normal_vars[0]), (self.var_list[1] % self.normal_vars[1]),
                            (self.var_list[1] % self.normal_vars[2])]
        self.i_size = i_size
        self.o_size = o_size
        self.heads = heads

    def is_whole_number(self, num):
        num_str = str(num)
        if num_str.endswith('.0'):
            return True
        else:
            return False

    def set_addr_gens(self, addr_gens):
        self.addr_gens = addr_gens

    def gen_k_tcm2tcm_strides(self, mode = 'dst'):
        if mode == 'dst':
            len2 = int(self.head_dim * self.heads[2]) // 16
            len1 = self.var_list[0] // 16
            str2 = self.c16 * self.c16 * self.i_size[2] // L2.DMA_UNITS
            str1 = self.head_dim // 16 * str2
            len0 = str2
            str0 = 1
            strides = [[len0, len1, len2, 1], [str0, str1, str2, 0]]
        else:
            len1 = int(self.head_dim * self.heads[2]) // 16
            str1 = self.batch * self.var_list[0] * self.c16 * self.i_size[1] // L2.DMA_UNITS
            len0 = self.var_list[0] * self.c16 * self.i_size[1] // L2.DMA_UNITS
            str0 = 1
            strides = [[
                len0,
                len1,
                1,
                1,
            ], [str0, str1, 0, 0]]
        return strides

    def gen_q_tcm_src_strides(self, ten, stage_flag, is_normal, need_tiling = False, batch=None):
        if stage_flag == 0:
            tile_num, kh, m, k16 = ten.shape
            if is_normal:
                strides = [[self.normal_vars[0] * k16 * self.i_size[0] // L2.DMA_UNITS, kh, 1, 1],
                           [1, m * k16 * self.i_size[0] // L2.DMA_UNITS, 0, 0]]
            else:
                strides = [[self.remain_vars[0] * k16 * self.i_size[0] // L2.DMA_UNITS, kh, 1, 1],
                           [1, m * k16 * self.i_size[0] // L2.DMA_UNITS, 0, 0]]
        else:
            len0 = 16 * self.c16 * self.i_size[0] // L2.DMA_UNITS
            len1 = int(self.head_dim * self.heads[0]) // self.c16
            len2 = 1
            len3 = 1
            str0 = 1
            str1 = batch * self.c16 * self.i_size[0] // L2.DMA_UNITS
            str2 = 0
            str3 = 0
            strides = [[len0, len1, len2, len3], [str0, str1, str2, str3]]
        return strides

    def gen_k_tcm_src_strides(self, stage_flag, is_normal = False, page_prefill = False, dynamic_len=None):
        if stage_flag == 0:
            if page_prefill == True:
                if is_normal:
                    len1 = self.normal_vars[1] // 16
                else:
                    len1 = self.remain_vars[1] // 16
        else:
            len1 = dynamic_len
        len0 = self.head_dim * self.c16 * self.i_size[1] // L2.DMA_UNITS
        strides = [[len0, len1, 1, 1], [1, int(len0 * self.heads[1]), 0, 0]]
        return strides

    def gen_v_tcm_src_strides(self, stage_flag, is_normal, page_prefill = False, dynamic_len=None):
        len0 = self.c16 * self.c16 * self.i_size[2] // L2.DMA_UNITS
        if is_normal:
            len1 = self.normal_vars[2] // 16
            assert (self.normal_vars[2]) % 16 == 0, "m0 must be 16 multiple"
        else:
            len1 = self.remain_vars[2] // 16
        len2 = int(self.head_dim * self.heads[2]) // 16
        assert (self.c16 * self.head_dim * self.i_size[2]) % L2.DMA_UNITS == 0, "error head dims"
        str1 = self.c16 * int(self.head_dim * self.heads[2]) * self.i_size[2] // L2.DMA_UNITS
        str2 = self.c16 * self.c16 * self.i_size[2] // L2.DMA_UNITS
        strides = [[len0, len1, len2, 0], [1, str1, str2, 1]]
        return strides

    def gen_mv_q_src_strides(self, norm_or_remain):
        head = int(1 / self.heads[0]) - 1
        len1 = head
        str1 = L2.L2_GROUP_SIZE // L2.DLT_UNITS
        var = self.normal_vars[0] if norm_or_remain else self.remain_vars[0]
        len0 = int(self.heads[0] * self.head_dim) * var *  \
        self.i_size[0] // L2.DLT_UNITS // L2.CORE_NUM
        strides = [[len0, len1, 1, 1], [1, str1, 0, 0]]
        return strides

    def gen_mv_q_strides(self, head, stage_flag):
        len1 = head
        str1 = 0
        len0 = int(self.heads[0] * self.head_dim) * self.i_size[0] // L2.DLT_UNITS
        if stage_flag == 0:
            str1 = int(self.heads[0] * self.head_dim) * self.normal_vars[0] * self.i_size[0] // L2.DLT_UNITS // L2.CORE_NUM
            len0 = str1
        strides = [[len0, len1, 1, 1], [1, str1, 0, 0]]
        return strides

    def gen_q_l2_dst_strides(self, stage_flag, is_normal):
        wi_unit = self.normal_vars[0] // 16 if is_normal else self.remain_vars[0] // 16
        strides = [[L2.CORE_NUM, int(self.head_dim * self.heads[0]) * wi_unit // 16, 1, 1], [self.core_strides, 1, 0, 0]]
        return strides

    def gen_k_l2_dst_strides(self, stage_flag, is_normal, need_tiling = False, dynamic_var=None):
        if stage_flag == 0:
            if is_normal:
                wi_unit = self.normal_vars[1] // 16
            else:
                wi_unit = self.remain_vars[1] // 16
        else:
            wi_unit = dynamic_var
        if self.is_whole_number(self.heads[1]):
            len2 = int(self.heads[1]) * self.head_dim // 16 * wi_unit
        else:
            len2 = int(self.head_dim * self.heads[1]) // 16 * wi_unit
        str2 = 1
        strides = [[L2.CORE_NUM, len2, 1, 1], [self.core_strides, str2, 0, 0]]
        return strides

    @abstractmethod
    def gen_k_noc_strides(self, stage_flag, norm_or_remain, dynamic_var=None):
        if stage_flag == 0:
            if norm_or_remain:
                co_unit = self.normal_vars[1] // 16
            else:
                co_unit = self.remain_vars[1] // 16
        else:
            co_unit = dynamic_var
        len1 = co_unit * int(self.head_dim * self.heads[1]) // 16
        strides = [[L2.CORE_NUM, len1, 1, 1], [self.core_strides, 1, 0, 0]]
        return strides

    @abstractmethod
    def gen_v_noc_strides(self, stage_flag, norm_or_remain, dynamic_var=None):
        if stage_flag == 0:
            if norm_or_remain:
                co_unit = self.normal_vars[2] // 16
            else:
                co_unit = self.remain_vars[2] // 16
        else:
            co_unit = dynamic_var
        len1 = co_unit * int(self.head_dim * self.heads[2]) // 16
        strides = [[L2.CORE_NUM, len1, 1, 1], [self.core_strides, 1, 0, 0]]
        return strides

    @abstractmethod
    def gen_k_l2_src_strides(self, stage_flag, is_normal, dynamic_var=None):
        pass

    @abstractmethod
    def gen_mask_l2_dst_strides(self, stage_flag, is_normal, need_tiling = False):
        if stage_flag == 0:
            if is_normal:
                m = (self.normal_vars[0] // 16)
                n = self.var_list[2]
            else:
                m = (self.remain_vars[0] // 16)
                n = self.var_list[2]
            strides = [[4 * n * self.i_size[3] // L2.DMA_UNITS, L2.CORE_NUM, m, 1], [1, self.core_strides, 4 * n * self.i_size[3] // L2.DMA_UNITS, 0]]
        return strides

    @abstractmethod
    def gen_v_l2_src_strides(self, stage_flag, is_normal):
        if stage_flag == 0:
            if is_normal:
                wi_unit = self.normal_vars[2]
            else:
                wi_unit = self.remain_vars[2]
            strides = [[L2.CORE_NUM, wi_unit // 16 * self.head_dim // 16, 1, 1], [self.core_strides, 1, 0, 0]]
        return strides

    @abstractmethod
    def gen_v_l2_dst_strides(self, stage_flag, is_normal, dynamic_len=None):
        wi_unit = self.normal_vars[2] // 16 if is_normal else (self.remain_vars[2] // 16)
        co_unit = int(self.head_dim * self.heads[2]) // 16
        strides = [[L2.CORE_NUM, wi_unit * co_unit, 1, 1], [self.core_strides, 1, 0, 0]]
        return strides

    def gen_mm_dst_strides(self, ele_bytes, stage_flag, is_normal):
        if stage_flag == 0:
            '''
            wi_unit0 = M // 4, wi_unit1 = N
            '''
            if is_normal[0] == 0 and is_normal[1] == 0:
                wi_unit0 = (self.normal_vars[0] // L2.CORE_NUM)
                wi_unit1 = (self.normal_vars[1])
            elif is_normal[0] == 0 and is_normal[1] == 1:
                wi_unit0 = (self.normal_vars[0] // L2.CORE_NUM)
                wi_unit1 = (self.remain_vars[1])
            elif is_normal[0] == 1 and is_normal[1] == 0:
                wi_unit0 = (self.remain_vars[0] // L2.CORE_NUM)
                wi_unit1 = (self.normal_vars[1])
            elif is_normal[0] == 1 and is_normal[1] == 1:
                wi_unit0 = (self.remain_vars[0] // L2.CORE_NUM)
                wi_unit1 = (self.remain_vars[1])
            strides = [[wi_unit0, 1, wi_unit1 // 16, 1], [wi_unit1 // 8, 0, 2, 0]]
        return strides

    def gen_mask_src_strides(self, stage_flag, is_normal):
        if stage_flag == 0:
            '''
            wi_unit0 = M // 4, wi_unit1 = N
            '''
            wi_unit1 = (((self.var_list[2] + 63) // 64) * 64)
            if is_normal == True:
                wi_unit0 = (self.normal_vars[0] // L2.CORE_NUM)
            else:
                wi_unit0 = (self.remain_vars[0] // L2.CORE_NUM)

            len1 = wi_unit0
            len0 = self.var_list[1] * self.i_size[3] // L2.VECTOR_UNITS

            str1 = wi_unit1 * self.i_size[3] // L2.VECTOR_UNITS
            strides = [[len0, len1, 1, 1], [1, str1, 0, 0]]
        else:
            strides = None
        return strides

    def gen_mulsadd_src_strides(self, stage_flag, is_normal, lhs_dtype, dynamic_len=None):
        if stage_flag == 0:
            len0 = self.c16 * map_of_bytes_width[lhs_dtype] // L2.VECTOR_UNITS
            str2 = self.c16 * map_of_bytes_width[lhs_dtype] // L2.VECTOR_UNITS
            wi_unit1 = (self.var_list[1])
            if is_normal[0] == True:
                wi_unit0 = (self.normal_vars[0] // L2.CORE_NUM)
            else:
                wi_unit0 = (self.remain_vars[0] // L2.CORE_NUM)

            len1 = wi_unit1 // 16
            len2 = wi_unit0

            str1 = wi_unit0 * self.c16 * map_of_bytes_width[lhs_dtype] // L2.VECTOR_UNITS
            strides = [[len0, len1, len2, 1], [1, str1, str2, 0]]
        else:
            len2 = 1
            len1 = dynamic_len
            len0 = self.c16 * map_of_bytes_width[lhs_dtype] // L2.VECTOR_UNITS
            str2 = self.c16 * map_of_bytes_width[lhs_dtype] // L2.VECTOR_UNITS
            str0 = 1
            str1 = 4 * self.c16 * map_of_bytes_width[lhs_dtype] // L2.VECTOR_UNITS
            strides = [[len0, len1, len2, 1], [str0, str1, str2, 0]]
        return strides

    '''(B, M, N) -> (B, N // 16, M ,16)'''

    def gen_vector_tensor_strides(self, stage_flag, is_normal, mem_unit: 16, head=None):
        if stage_flag == 0:
            w1 = self.var_list[1] // 16
            if is_normal:
                w0 = self.normal_vars[0] // L2.CORE_NUM
            else:
                w0 = self.remain_vars[0] // L2.CORE_NUM

            len0 = self.c16 * self.o_size[0] // mem_unit
            len1 = w1
            len2 = w0

            str1 = w0 * self.c16 * self.o_size[0] // mem_unit
            str2 = self.c16 * self.o_size[0] // mem_unit
            if head:
                len3 = head
                str3 = w0 * w1 * self.o_size[0] * self.c16 // mem_unit
            else:
                len3 = 1
                str3 = 0
            strides = [[len0, len1, len2, len3], [1, str1, str2, str3]]
        else:
            strides = None
        return strides

    @abstractmethod
    def gen_out_tcm_dst_strides(self, stage_flag, is_normal, batch=16):
        if stage_flag == 0:
            if is_normal:
                wi = (self.normal_vars[0])
            else:
                wi = (self.remain_vars[0])
            out_len0 = self.c16 * wi * self.o_size[0] // L2.DMA_UNITS
            out_len1 = int(self.head_dim * self.heads[2]) // 16
            out_str1 = self.var_list[0] * self.c16 * self.o_size[0] // L2.DMA_UNITS
            strides = [[out_len0, out_len1, 1, 1], [1, out_str1, 0, 0]]
        else:
            len0 = 16 * self.c16 * self.i_size[0] // L2.DMA_UNITS
            len1 = int(self.head_dim * self.heads[0]) // self.c16
            len2 = 1
            len3 = 1
            str0 = 1
            str1 = batch * self.c16 * self.i_size[0] // L2.DMA_UNITS
            str2 = 0
            str3 = 0
            strides = [[len0, len1, len2, len3], [str0, str1, str2, str3]]
        return strides

    def gen_out_src_strides(self, stage_flag, is_normal, need_tiling = False):
        wi_unit = (self.normal_vars[0] // 16) if is_normal else (self.remain_vars[0] // 16)
        strides = [[L2.CORE_NUM, wi_unit * int(self.head_dim * self.heads[2]) // 16, 1, 1], [self.core_strides, 1, 0, 0]]
        return strides

    def gen_intro_strides(self, idex, is_normal):
        var_unit = (self.normal_vars[idex] // 16) if is_normal else (self.remain_vars[idex] // 16)
        strides = [[L2.CORE_NUM, var_unit * int(self.head_dim[idex] * self.heads[1]) // 16, 1, 1], [self.core_strides, 1, 0, 0]]

        return strides

    def gen_mm2_dst_strides(self, partial_head_dim = 128):
        wi_unit0 = 1
        wi_unit2 = partial_head_dim
        strides = [[wi_unit0, 1, wi_unit2 // 16, 1],
                   [self.c16 * self.o_size[0] // L2.TENSOR_UNITS, 0, 4 * self.c16 * self.o_size[0] // L2.TENSOR_UNITS, 0]]
        return strides


class KVTransRemapCells(RemapCells):

    def __init__(self, var_list, head_dim, normal_vars, i_size, o_size, heads, batch) -> None:
        super().__init__(var_list, head_dim, normal_vars, i_size, o_size, heads)
        self.batch = batch

    def gen_q_tcm_src_strides(self, ten, stage_flag, is_normal, need_tiling = False, batch=None):
        tile_num, kh, _, k16 = ten.shape
        m = _ // self.batch
        var_unit = self.normal_vars[0] if is_normal else self.remain_vars[0]
        strides = [[var_unit * k16 * self.i_size[0] // L2.DMA_UNITS, kh, 1, 1], [1, self.batch * m * k16 * self.i_size[0] // L2.DMA_UNITS, 0, 0]]
        return strides

    def gen_k_tcm_src_strides(self, stage_flag, is_normal, page_prefill = False, dynamic_len=None):
        m_unit = self.normal_vars[1] if is_normal else self.remain_vars[1]
        len0 = self.c16 * self.c16 * self.i_size[1] // L2.DMA_UNITS
        len1 = int(self.head_dim * self.heads[1]) // 16
        len2 = m_unit // 16
        str0 = 1
        str1 = self.batch * self.var_list[1] * self.c16 * self.i_size[1] // L2.DMA_UNITS
        str2 = self.c16 * self.c16 * self.i_size[1] // L2.DMA_UNITS
        strides = [[len0, len1, len2, 1], [str0, str1, str2, 0]]
        return strides

    def gen_k_l2_src_strides(self, stage_flag, is_normal, dynamic_var=None):
        if is_normal:
            wi_unit = self.normal_vars[1] // 16
        else:
            wi_unit = self.remain_vars[1] // 16

        len3 = wi_unit
        str3 = int(self.head_dim * self.heads[1]) // 16
        len2 = int((1 / self.heads[1]))
        str2 = L2.L2_GROUP_SIZE // L2.DMA_UNITS
        len1 = int(self.head_dim * self.heads[1]) // 16
        str1 = 1

        strides = [[L2.CORE_NUM, len1, len2, len3], [self.core_strides, str1, str2, str3]]
        return strides

    def gen_k_l2_dst_strides(self, stage_flag, is_normal, need_tiling = False, dynamic_var=None):
        if is_normal:
            wi_unit = self.normal_vars[1] // 16
        else:
            wi_unit = self.remain_vars[1] // 16
        if self.is_whole_number(self.heads[1]):
            len3 = int(self.heads[1])
            len2 = self.head_dim // 16
            len1 = wi_unit
            str3 = wi_unit * len2
            str2 = 1
            str1 = len2
            strides = [[L2.CORE_NUM, len1, len2, len3], [self.core_strides, str1, str2, str3]]
        else:
            if need_tiling:
                len1 = int(self.head_dim * self.heads[1]) * wi_unit // 16
                str1 = 1
                strides = [[L2.CORE_NUM, len1, 1, 1], [self.core_strides, str1, 0, 0]]
            else:
                len2 = int(self.head_dim * self.heads[1]) // 16
                str2 = 1
                len1 = wi_unit
                str1 = len2
                strides = [[L2.CORE_NUM, len1, len2, 1], [self.core_strides, str1, str2, 0]]
        return strides

    def gen_mm_dst_strides(self, ele_bytes, stage_flag, is_normal):
        if stage_flag == 0:
            '''
            wi_unit0 = M // 4, wi_unit1 = N
            '''
            wi_unit2 = self.var_list[1]
            if is_normal[0] == True and is_normal[1] == True:
                wi_unit0 = (self.normal_vars[0] // L2.CORE_NUM)
                wi_unit1 = (self.normal_vars[1])
            elif is_normal[0] == True and is_normal[1] == False:
                wi_unit0 = (self.normal_vars[0] // L2.CORE_NUM)
                wi_unit1 = (self.remain_vars[1])
            elif is_normal[0] == False and is_normal[1] == True:
                wi_unit0 = (self.remain_vars[0] // L2.CORE_NUM)
                wi_unit1 = (self.normal_vars[1])
            elif is_normal[0] == False and is_normal[1] == False:
                wi_unit0 = (self.remain_vars[0] // L2.CORE_NUM)
                wi_unit1 = (self.remain_vars[1])
            strides = [[wi_unit0, 1, wi_unit1 // 16, 1], [wi_unit2 * ele_bytes // L2.TENSOR_UNITS, 0, self.c16 * ele_bytes // L2.TENSOR_UNITS, 0]]
        return strides

    @abstractmethod
    def gen_mask_l2_dst_strides(self, stage_flag, is_normal, need_tiling = False):
        if stage_flag == 0:
            if is_normal:
                if need_tiling:
                    m = (self.normal_vars[0] // 16)
                else:
                    m = (self.normal_vars[0] // 16 * int(np.ceil(self.heads[0])))
                n = self.var_list[2]
            else:
                m = (self.remain_vars[0] // 16)
                n = self.var_list[2]
            strides = [[4 * n * self.i_size[3] // L2.DMA_UNITS, L2.CORE_NUM, m, 1], [1, self.core_strides, 4 * n * self.i_size[3] // L2.DMA_UNITS, 0]]
        return strides

    def gen_v_tcm_src_strides(self, stage_flag, is_normal, page_prefill = False, dynamic_len=None):
        m_unit = self.normal_vars[2] if is_normal else self.remain_vars[2]
        len0 = m_unit * self.c16 * self.i_size[2] // L2.DMA_UNITS
        len1 = int(self.head_dim * self.heads[1]) // 16
        len2 = 1
        str0 = 1
        str1 = self.batch * self.var_list[1] * self.c16 * self.i_size[2] // L2.DMA_UNITS
        str2 = 0
        strides = [[len0, len1, len2, 1], [str0, str1, str2, 0]]
        return strides

    @abstractmethod
    def gen_out_tcm_dst_strides(self, stage_flag, is_normal, batch=None):
        if is_normal:
            wi = (self.normal_vars[0])
        else:
            wi = (self.remain_vars[0])
        out_len0 = self.c16 * wi * self.o_size[0] // L2.DMA_UNITS
        out_len1 = int(self.head_dim * self.heads[2]) // 16
        out_str1 = self.var_list[0] * self.c16 * self.o_size[0] // L2.DMA_UNITS
        if self.batch > 1:
            out_str1 = self.batch * self.var_list[0] * self.c16 * self.o_size[0] // L2.DMA_UNITS
        strides = [[out_len0, out_len1, 1, 1], [1, out_str1, 0, 0]]
        return strides


class RoundRemapCells(RemapCells):

    def __init__(self, var_list, head_dim, normal_vars, i_size, o_size, heads) -> None:
        super().__init__(var_list, head_dim, normal_vars, i_size, o_size, heads)

    def gen_k_l2_src_strides(self, stage_flag, is_normal, dynamic_var=None):
        if stage_flag == 0:
            if is_normal:
                wi_unit = self.normal_vars[1] // 16
            else:
                wi_unit = self.remain_vars[1] // 16
        else:
            wi_unit = dynamic_var

        len3 = wi_unit
        str3 = int(self.head_dim * self.heads[1]) // 16
        len2 = int((1 / self.heads[1]))
        str2 = L2.L2_GROUP_SIZE // L2.DMA_UNITS
        len1 = int(self.head_dim * self.heads[1]) // 16
        str1 = 1

        strides = [[L2.CORE_NUM, len1, len2, len3], [self.core_strides, str1, str2, str3]]
        return strides

    def gen_k_tcm_src_strides(self, stage_flag, is_normal = False, page_prefill = False, dynamic_len=None):
        if stage_flag == 0:
            if page_prefill == True:
                if is_normal:
                    len1 = self.normal_vars[1] // 16
                else:
                    len1 = self.remain_vars[1] // 16
        else:
            len1 = dynamic_len
        len0 = int(self.head_dim * self.heads[1]) * self.c16 * self.i_size[1] // L2.DMA_UNITS
        strides = [[len0, len1, 1, 1], [1, len0, 0, 0]]
        return strides

    def gen_v_tcm_src_strides(self, stage_flag, is_normal, page_prefill = False, dynamic_len = False):
        len0 = self.c16 * self.c16 * self.i_size[2] // L2.DMA_UNITS
        if stage_flag == 0:
            if is_normal:
                len1 = self.normal_vars[2] // 16
            else:
                len1 = self.remain_vars[2] // 16
        else:
            len1 = dynamic_len
        if page_prefill:
            len0 = int(self.head_dim * self.heads[2]) * self.c16 * self.i_size[1] // L2.DMA_UNITS
            strides = [[len0, len1, 1, 1], [1, len0, 0, 0]]
        return strides

    def gen_v_l2_dst_strides(self, stage_flag, is_normal, dynamic_len=None):
        if stage_flag == 0:
            wi_unit = self.normal_vars[2] // 16 if is_normal else (self.remain_vars[2] // 16)
        else:
            wi_unit = dynamic_len
        len2 = wi_unit
        str2 = 1
        len1 = int(self.head_dim * self.heads[2]) // 16
        str1 = len2
        strides = [[L2.CORE_NUM, len1, len2, 1], [self.core_strides, str1, str2, 0]]
        return strides


class GQARemapCells(RemapCells):

    def __init__(self, var_list, head_dim, normal_vars, i_size, o_size, heads) -> None:
        super().__init__(var_list, head_dim, normal_vars, i_size, o_size, heads)

    def gen_q_tcm_src_strides(self, ten, stage_flag, is_normal, need_tiling = False, batch=None):
        if stage_flag == 0:
            tile_num, kh, m, k16 = ten.shape
            if is_normal:
                strides = [[self.normal_vars[0] * k16 * self.i_size[0] // L2.DMA_UNITS, kh, 1, 1],
                           [1, m * k16 * self.i_size[0] // L2.DMA_UNITS, 0, 0]]
            else:
                strides = [[self.remain_vars[0] * k16 * self.i_size[0] // L2.DMA_UNITS, kh, 1, 1],
                           [1, m * k16 * self.i_size[0] // L2.DMA_UNITS, 0, 0]]
        else:
            len0 = 16 * self.c16 * self.i_size[0] // L2.DMA_UNITS
            len1 = self.head_dim // self.c16
            len2 = 1
            len3 = 1
            str0 = 1
            str1 = batch * self.c16 * self.i_size[0] // L2.DMA_UNITS
            str2 = 0
            str3 = 0
            strides = [[len0, len1, len2, len3], [str0, str1, str2, str3]]
        return strides

    def gen_out_tcm_dst_strides(self, stage_flag, is_normal, batch=16):
        if stage_flag == 0:
            if is_normal:
                wi = (self.normal_vars[0])
            else:
                wi = (self.remain_vars[0])
            out_len0 = self.c16 * wi * self.o_size[0] // L2.DMA_UNITS
            out_len1 = int(self.head_dim * self.heads[2]) // 16
            out_str1 = self.var_list[0] * self.c16 * self.o_size[0] // L2.DMA_UNITS
            strides = [[out_len0, out_len1, 1, 1], [1, out_str1, 0, 0]]
        else:
            len0 = 16 * self.c16 * self.i_size[0] // L2.DMA_UNITS
            len1 = self.head_dim // self.c16
            len2 = 1
            len3 = 1
            str0 = 1
            str1 = batch * self.c16 * self.i_size[0] // L2.DMA_UNITS
            str2 = 0
            str3 = 0
            strides = [[len0, len1, len2, len3], [str0, str1, str2, str3]]
        return strides

    def gen_q_l2_dst_strides(self, stage_flag, is_normal):
        wi_unit = self.normal_vars[0] // 16 if is_normal else self.remain_vars[0] // 16
        strides = [[L2.CORE_NUM, self.head_dim * wi_unit // 16, 1, 1], [self.core_strides, 1, 0, 0]]
        return strides

    def gen_v_tcm_src_strides(self, stage_flag, is_normal, page_prefill = False, dynamic_len = False):
        len0 = self.c16 * self.c16 * self.i_size[2] // L2.DMA_UNITS
        if stage_flag == 0:
            if is_normal:
                len1 = self.normal_vars[2] // 16
            else:
                len1 = self.remain_vars[2] // 16
        else:
            len1 = dynamic_len
        if page_prefill:
            len0 = int(self.head_dim * self.heads[2]) * self.c16 * self.i_size[1] // L2.DMA_UNITS
            strides = [[len0, len1, 1, 1], [1, len0, 0, 0]]
        return strides

    def gen_v_l2_dst_strides(self, stage_flag, is_normal, dynamic_len=None):
        if stage_flag == 0:
            wi_unit = self.normal_vars[2] // 16 if is_normal else (self.remain_vars[2] // 16)
        else:
            wi_unit = dynamic_len
        len2 = wi_unit
        str2 = 1
        len1 = self.head_dim // 16
        str1 = len2
        strides = [[L2.CORE_NUM, len1, len2, 1], [self.core_strides, str1, str2, 0]]
        return strides

    def gen_out_src_strides(self, stage_flag, is_normal, need_tiling = False):
        wi_unit = (self.normal_vars[0] // 16) if is_normal else (self.remain_vars[0] // 16)
        strides = [[L2.CORE_NUM, wi_unit * self.head_dim // 16, 1, 1], [self.core_strides, 1, 0, 0]]
        return strides


class MHAKVTransRemapCells(KVTransRemapCells):

    def __init__(self, var_list, head_dim, normal_vars, i_size, o_size, heads, batch) -> None:
        super().__init__(var_list, head_dim, normal_vars, i_size, o_size, heads, batch)

    def gen_k_tcm_src_strides(self, stage_flag, is_normal, page_prefill = False, dynamic_len=None):
        return None

    def gen_k_l2_dst_strides(self, stage_flag, is_normal, need_tiling = False, dynamic_var=None):
        wi_unit = self.normal_vars[1] // 16
        len3 = int(self.heads[1])
        len2 = self.head_dim // 16
        len1 = wi_unit
        str3 = wi_unit * len2
        str2 = 1
        str1 = len2
        strides = [[L2.CORE_NUM, len1, len2, len3], [self.core_strides, str1, str2, str3]]
        return strides

    def gen_v_tcm_src_strides(self, stage_flag, is_normal, page_prefill = False, dynamic_len=None):
        return None


class MHARemapCells(RemapCells):

    def __init__(self, var_list, head_dim, normal_vars, i_size, o_size, heads) -> None:
        super().__init__(var_list, head_dim, normal_vars, i_size, o_size, heads)

    def gen_q_tcm_src_strides(self, ten, stage_flag, is_normal, need_tiling = False, batch=None):
        if stage_flag == 0:
            tile_num, kh, m, k16 = ten.shape
            kh = int(kh // self.heads[0])
            if is_normal:
                strides = [[self.normal_vars[0] * k16 * self.i_size[0] // L2.DMA_UNITS, kh, 1, 1],
                           [1, m * k16 * self.i_size[0] // L2.DMA_UNITS, 0, 0]]
            else:
                strides = [[self.remain_vars[0] * k16 * self.i_size[0] // L2.DMA_UNITS, kh, 1, 1],
                           [1, m * k16 * self.i_size[0] // L2.DMA_UNITS, 0, 0]]
        else:
            raise NotImplementedError
        return strides

    def gen_q_l2_dst_strides(self, stage_flag, is_normal):
        wi_unit = self.normal_vars[0] // 16 if is_normal else self.remain_vars[0] // 16
        strides = [[L2.CORE_NUM, self.head_dim * wi_unit // 16, 1, 1], [self.core_strides, 1, 0, 0]]
        return strides

    def gen_out_src_strides(self, stage_flag, is_normal, need_tiling = False):
        wi_unit = (self.normal_vars[0] // 16) if is_normal else (self.remain_vars[0] // 16)
        strides = [[L2.CORE_NUM, wi_unit * self.head_dim // 16, 1, 1], [self.core_strides, 1, 0, 0]]
        return strides

    def gen_out_tcm_dst_strides(self, stage_flag, is_normal, batch=16):
        if stage_flag == 0:
            if is_normal:
                wi = (self.normal_vars[0])
            else:
                wi = (self.remain_vars[0])
            out_len0 = self.c16 * wi * self.o_size[0] // L2.DMA_UNITS
            out_len1 = self.head_dim // 16
            out_str1 = self.var_list[0] * self.c16 * self.o_size[0] // L2.DMA_UNITS
            strides = [[out_len0, out_len1, 1, 1], [1, out_str1, 0, 0]]
        return strides

    def gen_k_l2_dst_strides(self, stage_flag, is_normal, need_tiling = False, dynamic_var=None):
        if stage_flag == 0:
            if is_normal:
                wi_unit = self.normal_vars[1] // 16
            else:
                wi_unit = self.remain_vars[1] // 16
        else:
            wi_unit = dynamic_var
        len2 = self.head_dim // 16 * wi_unit
        str2 = 1
        strides = [[L2.CORE_NUM, len2, 1, 1], [self.core_strides, str2, 0, 0]]
        return strides

    def gen_v_l2_dst_strides(self, stage_flag, is_normal, dynamic_len=None):
        wi_unit = self.normal_vars[2] // 16 if is_normal else (self.remain_vars[2] // 16)
        co_unit = self.head_dim // 16
        strides = [[L2.CORE_NUM, wi_unit * co_unit, 1, 1], [self.core_strides, 1, 0, 0]]
        return strides


class GQARoundCells(GQARemapCells, RoundRemapCells):

    def __init__(self, var_list, head_dim, normal_vars, i_size, o_size, heads) -> None:
        super().__init__(var_list, head_dim, normal_vars, i_size, o_size, heads)

    def gen_q_tcm_src_strides(self, ten: SHTensor, stage_flag, is_normal, need_tiling = False, batch=None):
        if stage_flag == 0:
            tile_num, kh, m, k16 = ten.shape
            kh //= int(self.heads[0])
            if is_normal:
                strides = [[self.normal_vars[0] * k16 * self.i_size[0] // L2.DMA_UNITS, kh, 1, 1],
                           [1, m * k16 * self.i_size[0] // L2.DMA_UNITS, 0, 0]]
            else:
                strides = [[self.remain_vars[0] * k16 * self.i_size[0] // L2.DMA_UNITS, kh, 1, 1],
                           [1, m * k16 * self.i_size[0] // L2.DMA_UNITS, 0, 0]]
        else:
            len0 = 16 * self.c16 * self.i_size[0] // L2.DMA_UNITS
            len1 = self.head_dim // self.c16
            str0 = 1
            str1 = batch * self.c16 * self.i_size[0] // L2.DMA_UNITS
            strides = [[len0, len1, 1, 1], [str0, str1, 0, 0]]
        return strides

    def gen_out_src_strides(self, stage_flag, is_normal, need_tiling = False):
        wi_unit = (self.normal_vars[0] // 16) if is_normal else (self.remain_vars[0] // 16)
        strides = [[L2.CORE_NUM, wi_unit * self.head_dim // 16, 1, 1], [self.core_strides, 1, 0, 0]]
        return strides

    def gen_out_tcm_dst_strides(self, stage_flag, is_normal, batch=16):
        if stage_flag == 0:
            if is_normal:
                wi = (self.normal_vars[0])
            else:
                wi = (self.remain_vars[0])
            out_len0 = self.c16 * wi * self.o_size[0] // L2.DMA_UNITS
            out_len1 = self.head_dim // 16
            out_str1 = self.var_list[0] * self.c16 * self.o_size[0] // L2.DMA_UNITS
            strides = [[out_len0, out_len1, 1, 1], [1, out_str1, 0, 0]]
        else:
            len0 = 16 * self.c16 * self.i_size[0] // L2.DMA_UNITS
            len1 = self.head_dim // self.c16
            str0 = 1
            str1 = batch * self.c16 * self.i_size[0] // L2.DMA_UNITS
            strides = [[len0, len1, 1, 1], [str0, str1, 0, 0]]
        return strides

    def gen_v_l2_dst_strides(self, stage_flag, is_normal, dynamic_len=None):
        return RoundRemapCells.gen_v_l2_dst_strides(self, stage_flag, is_normal, dynamic_len)

    def gen_v_l2_src_strides(self, stage_flag, is_normal, dynamic_var=None):
        if stage_flag == 0:
            if is_normal:
                wi_unit = self.normal_vars[2] // 16
            else:
                wi_unit = self.remain_vars[2] // 16
        else:
            wi_unit = dynamic_var // 16

        len2 = int(1 / self.heads[2])
        str2 = L2.L2_GROUP_SIZE // L2.DMA_UNITS
        len1 = int(self.head_dim * self.heads[2]) // 16 * wi_unit
        str1 = 1
        strides = [[L2.CORE_NUM, len1, len2, 1], [self.core_strides, str1, str2, 0]]
        return strides

    def gen_q_l2_dst_strides(self, stage_flag, is_normal):
        wi_unit = self.normal_vars[0] // 16 if is_normal else self.remain_vars[0] // 16
        strides = [[L2.CORE_NUM, self.head_dim * wi_unit // 16, 1, 1], [self.core_strides, 1, 0, 0]]
        return strides

    def gen_k_tcm_src_transpose_strides(self, ori_m, stage_flag, is_normal = False, dynamic_len=None):
        if stage_flag == 0:
            if is_normal:
                len2 = self.normal_vars[1] // 16
            else:
                len2 = self.remain_vars[1] // 16
        else:
            ...
        len0 = self.c16 * self.c16 * self.i_size[1] // L2.DMA_UNITS
        len1 = int(self.head_dim * self.heads[1]) // self.c16
        str1 = ori_m * self.c16 * self.i_size[1] // L2.DMA_UNITS
        strides = [[len0, len1, len2, 1], [1, str1, len0, 0]]
        return strides

    def gen_v_l2_no_transpose_dst_strides(self, is_normal):
        len1 = self.normal_vars[2] // 16 if is_normal else (self.remain_vars[2] // 16)
        str1 = 1
        len1 = len1 * int(self.head_dim * self.heads[2]) // 16
        strides = [[L2.CORE_NUM, len1, 1, 1], [self.core_strides, str1, 0, 0]]
        return strides


class GQAAllRoundCells(GQARemapCells, RoundRemapCells):

    def __init__(self, var_list, head_dim, normal_vars, i_size, o_size, heads) -> None:
        super().__init__(var_list, head_dim, normal_vars, i_size, o_size, heads)

    def gen_q_tcm_src_strides(self, ten, stage_flag, is_normal, need_tiling = False, batch=None):
        if stage_flag == 0:
            tile_num, kh, m, k16 = ten.shape
            if is_normal:
                strides = [[self.normal_vars[0] * k16 * self.i_size[0] // L2.DMA_UNITS, kh, 1, 1],
                           [1, m * k16 * self.i_size[0] // L2.DMA_UNITS, 0, 0]]
            else:
                strides = [[self.remain_vars[0] * k16 * self.i_size[0] // L2.DMA_UNITS, kh, 1, 1],
                           [1, m * k16 * self.i_size[0] // L2.DMA_UNITS, 0, 0]]
        else:
            len0 = 16 * self.c16 * self.i_size[0] // L2.DMA_UNITS
            len1 = int(self.head_dim * self.heads[0]) // self.c16
            str0 = 1
            str1 = batch * self.c16 * self.i_size[0] // L2.DMA_UNITS
            strides = [[len0, len1, 1, 1], [str0, str1, 0, 0]]
        return strides

    def gen_out_src_strides(self, stage_flag, is_normal, need_tiling = False):
        wi_unit = (self.normal_vars[0] // 16) if is_normal else (self.remain_vars[0] // 16)
        strides = [[L2.CORE_NUM, wi_unit * int(self.head_dim * self.heads[0]) // 16, 1, 1], [self.core_strides, 1, 0, 0]]
        return strides

    def gen_out_tcm_dst_strides(self, stage_flag, is_normal, batch=16):
        if stage_flag == 0:
            if is_normal:
                wi = (self.normal_vars[0])
            else:
                wi = (self.remain_vars[0])
            out_len0 = self.c16 * wi * self.o_size[0] // L2.DMA_UNITS
            out_len1 = int(self.head_dim * self.heads[0]) // 16
            out_str1 = self.var_list[0] * self.c16 * self.o_size[0] // L2.DMA_UNITS
            strides = [[out_len0, out_len1, 1, 1], [1, out_str1, 0, 0]]
        else:
            len0 = 16 * self.c16 * self.i_size[0] // L2.DMA_UNITS
            len1 = int(self.head_dim * self.heads[0]) // self.c16
            str0 = 1
            str1 = batch * self.c16 * self.i_size[0] // L2.DMA_UNITS
            strides = [[len0, len1, 1, 1], [str0, str1, 0, 0]]
        return strides

    def gen_v_l2_dst_strides(self, stage_flag, is_normal, dynamic_len=None):
        return RoundRemapCells.gen_v_l2_dst_strides(self, stage_flag, is_normal, dynamic_len)

    def gen_v_l2_src_strides(self, stage_flag, is_normal, dynamic_var=None):
        if stage_flag == 0:
            if is_normal:
                wi_unit = self.normal_vars[2] // 16
            else:
                wi_unit = self.remain_vars[2] // 16
        else:
            wi_unit = dynamic_var // 16

        len2 = int(1 / self.heads[2])
        str2 = L2.L2_GROUP_SIZE // L2.DMA_UNITS
        len1 = int(self.head_dim * self.heads[2]) // 16 * wi_unit
        str1 = 1
        strides = [[L2.CORE_NUM, len1, len2, 1], [self.core_strides, str1, str2, 0]]
        return strides

    def gen_q_l2_dst_strides(self, stage_flag, is_normal):
        return RemapCells.gen_q_l2_dst_strides(self, stage_flag, is_normal)


class FARemapCells(RemapCells):

    def __init__(self, var_list, head_dim, normal_vars, i_size, o_size, heads, batch) -> None:
        super().__init__(var_list, head_dim, normal_vars, i_size, o_size, heads)
        self.batch = batch

    def gen_q_tcm_src_strides(self, ten, stage_flag, is_normal, need_tiling = False, batch=None):
        if stage_flag == 0:
            tile_num, kh, _, k16 = ten.shape
            m = _ // self.batch
            if is_normal:
                strides = [[self.normal_vars[0] * k16 * self.i_size[0] // L2.DMA_UNITS, self.head_dim // k16, 1, 1],
                           [1, m * k16 * self.i_size[0] // L2.DMA_UNITS, 0, 0]]
            else:
                strides = [[self.remain_vars[0] * k16 * self.i_size[0] // L2.DMA_UNITS, self.head_dim // k16, 1, 1],
                           [1, m * k16 * self.i_size[0] // L2.DMA_UNITS, 0, 0]]
        return strides

    def gen_k_tcm_src_strides(self, stage_flag, is_normal, page_prefill = False, dynamic_len=None):
        m_unit = self.normal_vars[4] if is_normal else (self.var_list[1] % self.normal_vars[4])
        len0 = self.c16 * self.c16 * self.i_size[1] // L2.DMA_UNITS
        len1 = int(self.head_dim * self.heads[1]) // 16
        len2 = m_unit // 16
        str0 = 1
        str1 = self.batch * self.var_list[1] * self.c16 * self.i_size[1] // L2.DMA_UNITS
        str2 = self.c16 * self.c16 * self.i_size[1] // L2.DMA_UNITS
        strides = [[len0, len1, len2, 1], [str0, str1, str2, 0]]
        return strides

    def gen_k_l2_dst_strides(self, stage_flag, is_normal, need_tiling = False, dynamic_var=None):
        if stage_flag == 0:
            if is_normal:
                wi_unit = self.normal_vars[4] // 16
            else:
                wi_unit = (self.var_list[1] % self.normal_vars[4]) // 16
        else:
            wi_unit = dynamic_var
        len2 = int(self.head_dim * self.heads[1]) // 16 * wi_unit
        str2 = 1
        strides = [[L2.CORE_NUM, len2, 1, 1], [self.core_strides, str2, 0, 0]]
        return strides

    def gen_pre_k_l2_src_strides(self, is_normal):
        len2 = int(1 // self.heads[0])
        str2 = int(self.heads[0] * L2.L2_GROUP_SIZE * L2.L2_GROUP_NUM) // L2.DMA_UNITS
        wi_unit = self.normal_vars[3] // 16 if is_normal else (self.var_list[0] % self.normal_vars[3]) // 16
        len3 = wi_unit
        str3 = int(self.head_dim * self.heads[0]) * 16 * 2 // 4 // L2.DMA_UNITS
        strides = [[L2.CORE_NUM, int(self.head_dim * self.heads[0]) // 16, len2, len3], [self.core_strides, 1, str2, str3]]
        return strides

    def gen_q_l2_dst_strides(self, stage_flag, is_normal):
        wi_unit = self.normal_vars[0] // 16 if is_normal else self.remain_vars[0] // 16
        strides = [[L2.CORE_NUM, self.head_dim * wi_unit // 16, 1, 1], [self.core_strides, 1, 0, 0]]
        return strides

    def gen_pre_q_tcm_strides(self, norm_or_remain):
        len1 = int(self.head_dim * self.heads[0]) // 16
        str1 = self.batch * self.var_list[0] * self.i_size[0] * self.c16 // L2.DMA_UNITS
        var = self.normal_vars[3] if norm_or_remain else (self.var_list[0] % self.normal_vars[3])
        len0 = var * self.c16 * self.i_size[1] // L2.DMA_UNITS
        str0 = 1
        strides = [[len0, len1, 1, 1], [str0, str1, 0, 0]]
        return strides

    def gen_pre_q_l2_dst_strides(self, is_normal):
        wi_unit = self.normal_vars[3] // 16 if is_normal else (self.var_list[0] % self.normal_vars[3]) // 16
        strides = [[L2.CORE_NUM, int(self.head_dim * self.heads[0]) * wi_unit // 16, 1, 1], [self.core_strides, 1, 0, 0]]
        return strides

    def gen_pre_q_l2_src_strides(self, is_normal):
        len2 = int(1 // self.heads[0])
        str2 = int(self.heads[0] * L2.L2_GROUP_SIZE * L2.L2_GROUP_NUM) // L2.DMA_UNITS
        wi_unit = self.normal_vars[3] // 16 if is_normal else (self.var_list[0] % self.normal_vars[3]) // 16
        strides = [[L2.CORE_NUM, int(self.head_dim * self.heads[0]) * wi_unit // 16, len2, 1], [self.core_strides, 1, str2, 0]]
        return strides

    def gen_v_tcm2tcm_strides(self, norm_or_remain, mode='dst'):
        norm_var = self.var_list[0] // self.normal_vars[2] * self.normal_vars[2]
        var = norm_var if norm_or_remain else self.remain_vars[2]
        if mode == 'dst':
            len3 = 1
            len2 = int(self.head_dim * self.heads[2]) // 16
            len1 = self.var_list[0] // self.normal_vars[2] if norm_or_remain else 1
            if norm_or_remain:
                len0 = self.normal_vars[2] * self.c16 * self.i_size[2] // L2.DMA_UNITS
            else:
                len0 = self.remain_vars[2] * self.c16 * self.i_size[2] // L2.DMA_UNITS
            str0 = 1
            str1 = len2 * len0
            str2 = len0
            str3 = 0
            strides = [[len0, len1, len2, len3], [str0, str1, str2, str3]]
        else:
            len1 = int(self.head_dim * self.heads[2]) // 16
            len0 = var * self.c16 * self.i_size[2] // L2.DMA_UNITS
            str1 = self.batch * self.var_list[0] * self.c16 * 2 // L2.DMA_UNITS
            str0 = 1
            strides = [[len0, len1, 1, 1], [str0, str1, 0, 0]]
        return strides

    def gen_sp_v_tcm2tcm_strides(self, norm_or_remain, mode='dst'):
        norm_var = self.var_list[0] // self.normal_vars[2] * self.normal_vars[2]
        var = norm_var if norm_or_remain else self.remain_vars[2]
        if mode == 'dst':
            len3 = 1
            len2 = int(self.head_dim * self.heads[2]) // 16
            len1 = self.var_list[0] // self.normal_vars[2] if norm_or_remain else 1
            if norm_or_remain:
                len0 = self.normal_vars[2] * self.c16 * self.i_size[2] // L2.DMA_UNITS
            else:
                len0 = self.remain_vars[2] * self.c16 * self.i_size[2] // L2.DMA_UNITS
            str0 = 1
            str1 = self.head_dim // 16 * len0
            str2 = len0
            str3 = 0
            strides = [[len0, len1, len2, len3], [str0, str1, str2, str3]]
        else:
            len1 = int(self.head_dim * self.heads[2]) // 16
            len0 = var * self.c16 * self.i_size[2] // L2.DMA_UNITS
            str1 = self.batch * self.var_list[0] * self.c16 * 2 // L2.DMA_UNITS
            str0 = 1
            strides = [[len0, len1, 1, 1], [str0, str1, 0, 0]]
        return strides

    def gen_mm_dst_strides(self, shape, ele_bytes = 4):
        m, n = shape
        strides = [[m // L2.CORE_NUM, 1, n // 16, 1], [n * ele_bytes // L2.TENSOR_UNITS, 0, self.c16 * ele_bytes // L2.TENSOR_UNITS, 0]]
        return strides

    def gen_v2t_strides(self, ele_bytes, shape, mem_units = 16):
        m, n = shape
        len2 = m
        len1 = n // self.c16
        len0 = self.c16 * ele_bytes // mem_units
        str2 = self.c16 * ele_bytes // mem_units
        str1 = m * str2
        str0 = 1
        strides = [[len0, len1, len2, 1], [str0, str1, str2, 0]]
        return strides

    def gen_out_tcm_dst_strides(self, stage_flag, is_normal, batch=None):
        if is_normal:
            wi = (self.normal_vars[0])
        else:
            wi = (self.remain_vars[0])
        out_len0 = self.c16 * wi * self.o_size[0] // L2.DMA_UNITS
        out_len1 = int(self.head_dim * self.heads[2]) // 16
        out_str1 = self.var_list[0] * self.c16 * self.o_size[0] // L2.DMA_UNITS
        if self.batch > 1:
            out_str1 = self.batch * self.var_list[0] * self.c16 * self.o_size[0] // L2.DMA_UNITS
        strides = [[out_len0, out_len1, 1, 1], [1, out_str1, 0, 0]]
        return strides


class FlashMaskRemapCells(FARemapCells):

    def __init__(self, var_list, head_dim, normal_vars, i_size, o_size, heads, batch) -> None:
        super().__init__(var_list, head_dim, normal_vars, i_size, o_size, heads, batch)

    def gen_t2v_strides(self, m, n, ele_bytes, mem_unit):
        strides = [[m // L2.CORE_NUM, 1, n // 16, 1], [n * ele_bytes // mem_unit, 0, self.c16 * ele_bytes // mem_unit, 0]]
        return strides

    def gen_mask_tcm_strides(self, m, n):
        strides = [[n * self.i_size[3] // L2.DMA_UNITS, m, 1, 1], [1, self.var_list[2] * self.i_size[3] // L2.DMA_UNITS, 0, 0]]
        return strides

    def gen_mask_l2_strides(self, m, n):
        m_l = self.m16 // L2.CORE_NUM
        len0 = m_l * n * self.i_size[3] // L2.DMA_UNITS
        strides = [[len0, L2.CORE_NUM, m // self.m16, 1], [1, self.core_strides, len0, 0]]
        return strides

    def gen_mask_src_strides(self, m, n, mem_unit = L2.VECTOR_UNITS):
        _n = (((n + 63) // 64) * 64)
        len1 = m // 16 * L2.CORE_NUM
        len0 = n * self.i_size[3] // mem_unit
        str1 = _n * self.i_size[3] // mem_unit
        str0 = 1
        return [[len0, len1, 1, 1], [str0, str1, 0, 0]]

    def gen_fea_tcm_strides(self, var, k, b=1):
        kh = k // self.c16
        m = self.var_list[0]
        strides = [[var * self.c16 * self.i_size[0] // L2.DMA_UNITS, kh, 1, 1], [1, b * m * self.c16 * self.i_size[0] // L2.DMA_UNITS, 0, 0]]
        return strides

    def gen_k_tcm_strides(self, var, k, page_prefill_enable: True):
        if page_prefill_enable:
            len1 = var // self.c16
            str1 = k * self.c16 * self.i_size[1] // L2.DMA_UNITS
            # if self.heads[1].is_integer():
            #     len0 = self.head_dim * self.c16 * self.i_size[1] // L2.DMA_UNITS
            # else:
            #     len0 = int(self.heads[1] * self.head_dim) * self.c16 * self.i_size[1] // L2.DMA_UNITS
            len0 = str1
            str0 = 1
            strides = [[len0, len1, 1, 1], [str0, str1, 0, 0]]
        else:
            var_pie = var // self.c16
            k_pie = k // self.c16
            len0 = self.c16 * self.c16 * self.i_size[2] // L2.DMA_UNITS
            str0 = 1
            len1 = k_pie
            str1 = self.var_list[1] * self.c16 * self.i_size[2] // L2.DMA_UNITS
            len2 = var_pie
            str2 = self.c16 * self.c16 * self.i_size[2] // L2.DMA_UNITS
            strides = [[len0, len1, len2, 1], [str0, str1, str2, 0]]

        return strides

    def gen_k_l2_strides(self, var, k, need_transpose = False):
        if not need_transpose:
            len0 = L2.CORE_NUM
            str0 = self.core_strides
            len1 = var // self.c16 * k // self.c16
            strides = [[len0, len1, 1, 1], [str0, 1, 0, 0]]
        else:
            raise NotImplementedError
        return strides

    def gen_common_l2_dst_strides(self, var, k):
        var_pie = var // self.m16
        strides = [[L2.CORE_NUM, var_pie * k // 16, 1, 1], [self.core_strides, 1, 0, 0]]
        return strides

    def gen_2d_l2_strides(self, var, k, ele_bytes):
        var_pie = var // self.m16
        len0 = 4 * k * ele_bytes // L2.DMA_UNITS
        str0 = 1
        len1 = L2.CORE_NUM
        str1 = self.core_strides
        len2 = var_pie
        str2 = 4 * k * ele_bytes // L2.DMA_UNITS
        len3 = 1
        str3 = 0

        strides = [[len0, len1, len2, len3], [str0, str1, str2, str3]]
        return strides

    def gen_round_k_l2_dst_strides(self, var, k):
        len2 = k // self.c16
        len1 = var // self.m16
        strides = [[L2.CORE_NUM, len1, len2, 0], [self.core_strides, len2, 1, 0]]
        return strides

    def gen_round_k_l2_src_strides(self, var, k, times):
        len3 = var // self.m16
        str3 = k // self.c16
        len2 = times
        str2 = (L2.L2_GROUP_NUM // times) * L2.L2_GROUP_SIZE // L2.DMA_UNITS
        len1 = k // self.c16
        str1 = 1
        strides = [[L2.CORE_NUM, len1, len2, len3], [self.core_strides, str1, str2, str3]]
        return strides

    def gen_round_q_l2_strides(self, var, k, times):
        var_pie = var // self.m16
        str2 = (L2.L2_GROUP_NUM // times) * L2.L2_GROUP_SIZE // L2.DMA_UNITS
        strides = [[L2.CORE_NUM, var_pie * k // 16, times, 1], [self.core_strides, 1, str2, 0]]
        return strides

    def gen_v_tcm_src_strides(self, var, k, b, page_enable = False, layout_kind = False):
        if page_enable:
            len1 = var // self.m16
            str1 = int(self.heads[2] * self.head_dim) * self.c16 * self.i_size[2] // L2.DMA_UNITS
            if self.heads[2].is_integer():
                len0 = self.head_dim * self.c16 * self.i_size[2] // L2.DMA_UNITS
            else:
                len0 = int(self.heads[2] * self.head_dim) * self.c16 * self.i_size[2] // L2.DMA_UNITS
            str0 = 1
            strides = [[len0, len1, 1, 1], [str0, str1, 0, 0]]
        elif layout_kind:
            m_pie = var // self.c16
            k_pie = k // self.c16
            len0 = self.c16 * self.c16 * self.i_size[2] // L2.DMA_UNITS
            str0 = 1
            len1 = m_pie
            str1 = self.c16 * self.c16 * self.i_size[2] // L2.DMA_UNITS
            len2 = k_pie
            str2 = self.var_list[1] * self.c16 * self.i_size[2] // L2.DMA_UNITS
            strides = [[len0, len1, len2, 1], [str0, str1, str2, 0]]
        else:
            len1 = k // self.c16
            len0 = var * self.c16 * self.i_size[2] // L2.DMA_UNITS
            str1 = b * self.var_list[1] * self.c16 * self.i_size[2] // L2.DMA_UNITS
            str0 = 1
            strides = [[len0, len1, 1, 1], [str0, str1, 0, 0]]
        return strides

    def gen_v_l2_dst_strides(self, m, n):
        len2 = m // self.m16
        len1 = n // self.c16
        str2 = 1
        str1 = len2 * str2
        strides = [[L2.CORE_NUM, len1, len2, 1], [self.core_strides, str1, str2, 0]]
        return strides

    def gen_v_tcm_dst_strides(self, k, offset, base_unit):
        len2 = k // self.m16
        len1 = (self.var_list[0] // self.normal_vars[2]) if offset == 0 else 1
        len0 = base_unit * self.c16 * self.i_size[2] // L2.DMA_UNITS
        str2 = len0
        str1 = len2 * len0
        str0 = 1
        strides = [[len0, len1, len2, 1], [str0, str1, str2, 0]]
        return strides

    def gen_v2t_strides(self, m, k, ele_bytes = 2, mem_unit = L2.DLT_UNITS):
        len2 = m
        len1 = k // self.c16
        len0 = self.c16 * ele_bytes // mem_unit
        str2 = len0
        str1 = m * len0
        return [[len0, len1, len2, 1], [1, str1, str2, 0]]


class MLARemapCells(object):

    def __init__(self, var_list, head_dims, normal_vars, i_size, o_size, times) -> None:
        self.var_list = var_list
        self.head_dims = head_dims
        self.normal_vars = normal_vars
        self.core_strides = L2.L2_SIZE // L2.DMA_UNITS
        self.c16 = 16
        normal_vars.append(1)
        self.loop_times_list = [var_list[i] // normal_vars[i] for i in range(len(var_list))]
        self.remain_vars = [var_list[i] % normal_vars[i] for i in range(len(var_list))]
        self.i_size = i_size
        self.o_size = o_size
        self.times = times

    def gen_nope_q_tcm_strides(self, ten, split_mode, stage_flag):
        if stage_flag == GraphMode.PREFILL:
            tile_num, kh, m, k16 = ten.shape
            kh = kh // self.times
            if split_mode.NORMAL:
                strides = [[self.normal_vars[0] * k16 * self.i_size[0] // L2.DMA_UNITS, kh, 1, 1],
                           [1, m * k16 * self.i_size[0] // L2.DMA_UNITS, 0, 0]]
            else:
                strides = [[self.remain_vars[0] * k16 * self.i_size[0] // L2.DMA_UNITS, kh, 1, 1],
                           [1, m * k16 * self.i_size[0] // L2.DMA_UNITS, 0, 0]]
        else:
            tile_num, kh, batch, k16 = ten.shape
            len0 = 16 * self.c16 * self.i_size[0] // L2.DMA_UNITS
            len1 = kh // self.times
            str0 = 1
            str1 = batch * self.c16 * self.i_size[0] // L2.DMA_UNITS
            strides = [[len0, len1, 1, 1], [str0, str1, 0, 0]]
        return strides

    def gen_rope_q_tcm_strides(self, ten, split_mode, stage_flag):
        if stage_flag == GraphMode.PREFILL:
            tile_num, kh, m, k16 = ten.shape
            kh = kh // self.times
            if split_mode == SplitMode.NORMAL:
                strides = [[self.normal_vars[0] * k16 * self.i_size[2] // L2.DMA_UNITS, kh, 1, 1],
                           [1, m * k16 * self.i_size[2] // L2.DMA_UNITS, 0, 0]]
            else:
                strides = [[self.remain_vars[0] * k16 * self.i_size[2] // L2.DMA_UNITS, kh, 1, 1],
                           [1, m * k16 * self.i_size[2] // L2.DMA_UNITS, 0, 0]]
        else:
            tile_num, kh, batch, k16 = ten.shape
            len0 = 16 * self.c16 * self.i_size[0] // L2.DMA_UNITS
            len1 = kh // self.times
            str0 = 1
            str1 = batch * self.c16 * self.i_size[0] // L2.DMA_UNITS
            strides = [[len0, len1, 1, 1], [str0, str1, 0, 0]]
        return strides

    def gen_nope_q_l2_strides(self, stage_flag, split_mode):
        wi_unit = self.normal_vars[0] // 16 if split_mode == SplitMode.NORMAL else self.remain_vars[0] // 16
        strides = [[L2.CORE_NUM, self.head_dims[0] * wi_unit // 16, 1, 1], [self.core_strides, 1, 0, 0]]
        return strides

    def gen_rope_q_l2_strides(self, stage_flag, split_mode):
        wi_unit = self.normal_vars[0] // 16 if split_mode == SplitMode.NORMAL else self.remain_vars[0] // 16
        strides = [[L2.CORE_NUM, self.head_dims[2] * wi_unit // 16, 1, 1], [self.core_strides, 1, 0, 0]]
        return strides

    def gen_latent_kv_tcm_strides(self, stage_flag, split_mode, page_prefill = False, dynamic_len=None):
        if stage_flag == GraphMode.PREFILL:
            if page_prefill == True:
                if split_mode == SplitMode.NORMAL:
                    len1 = self.normal_vars[1] // 16
                else:
                    len1 = self.remain_vars[1] // 16
        else:
            len1 = dynamic_len
        len0 = self.head_dims[1] * self.c16 * self.i_size[1] // L2.DMA_UNITS
        strides = [[len0, len1, 1, 1], [1, len0, 0, 0]]
        return strides

    def gen_rope_k_tcm_strides(self, stage_flag, split_mode, page_prefill = False, dynamic_len=None):
        if stage_flag == GraphMode.PREFILL:
            if page_prefill == True:
                if split_mode == SplitMode.NORMAL:
                    len1 = self.normal_vars[1] // 16
                else:
                    len1 = self.remain_vars[1] // 16
        else:
            len1 = dynamic_len
        len0 = self.head_dims[3] * self.c16 * self.i_size[3] // L2.DMA_UNITS
        strides = [[len0, len1, 1, 1], [1, len0, 0, 0]]
        return strides

    def gen_latent_kv_l2_strides(self, stage_flag: GraphMode, split_mode: SplitMode, dynamic_var=None):
        if stage_flag == GraphMode.PREFILL:
            if split_mode == SplitMode.NORMAL:
                wi_unit = self.normal_vars[1] // 16
            else:
                wi_unit = self.remain_vars[1] // 16
        else:
            wi_unit = dynamic_var
        len1 = wi_unit * (self.head_dims[1] // 16)
        str1 = 1
        strides = [[L2.CORE_NUM, len1, 1, 1], [self.core_strides, str1, 0, 0]]
        return strides

    def gen_rope_k_l2_strides(self, stage_flag: GraphMode, split_mode: SplitMode, dynamic_var=None):
        if stage_flag == GraphMode.PREFILL:
            if split_mode == SplitMode.NORMAL:
                wi_unit = self.normal_vars[1] // 16
            else:
                wi_unit = self.remain_vars[1] // 16
        else:
            wi_unit = dynamic_var
        len1 = wi_unit * (self.head_dims[3] // 16)
        str1 = 1
        strides = [[L2.CORE_NUM, len1, 1, 1], [self.core_strides, str1, 0, 0]]
        return strides

    def gen_mm_dst_strides(self, shape, ele_bytes = 4):
        m, n = shape
        strides = [[m // L2.CORE_NUM, 1, n // 16, 1], [n * ele_bytes // L2.TENSOR_UNITS, 0, self.c16 * ele_bytes // L2.TENSOR_UNITS, 0]]
        return strides

    def gen_mask_l2_strides(self, split_mode):
        if split_mode == SplitMode.NORMAL:
            m = (self.normal_vars[0] // 16)
            n = self.var_list[2]
        else:
            m = (self.remain_vars[0] // 16)
            n = self.var_list[2]
        strides = [[4 * n * self.i_size[3] // L2.DMA_UNITS, L2.CORE_NUM, m, 1], [1, self.core_strides, 4 * n * self.i_size[3] // L2.DMA_UNITS, 0]]
        return strides

    def gen_v2t_strides(self, q_split_mode, k_split_mode, side_mode, mem_unit = 32):
        if q_split_mode == SplitMode.NORMAL:
            m = (self.normal_vars[0] // L2.CORE_NUM)
            if k_split_mode == SplitMode.NORMAL:
                n = self.normal_vars[1] // self.c16
            else:
                n = self.remain_vars[1] // self.c16
        else:
            m = (self.remain_vars[0] // L2.CORE_NUM)
            if k_split_mode == SplitMode.NORMAL:
                n = self.normal_vars[1] // self.c16
            else:
                n = self.remain_vars[1] // self.c16
        if side_mode == SideMode.DST:
            len0 = self.c16 * self.o_size[0] // mem_unit
            strides = [[len0, n, m, 1], [1, m * len0, len0, 0]]
        return strides

    def gen_tranpose_v_strides(self, split_mode, side_mode, past_kv_len=None):
        mem_unit = L2.DLT_UNITS
        if side_mode == SideMode.DST:
            if split_mode == SplitMode.NORMAL:
                len2 = self.normal_vars[1] // self.c16
            else:
                len2 = self.remain_vars[1] // self.c16
            if past_kv_len != None:
                len2 = past_kv_len
            len1 = self.head_dims[-1] // self.c16
            len0 = self.c16 // L2.CORE_NUM * self.c16 * self.o_size[0] // mem_unit
            str2 = len0
            str1 = len2 * len0
            strides = [[len0, len1, len2, 1], [1, str1, str2, 0]]
        else:
            raise NotImplementedError
        return strides

    def gen_out_l2_src_strides(self, stage_flag, split_mode):
        wi_unit = self.normal_vars[0] // 16 if split_mode == SplitMode.NORMAL else self.remain_vars[0] // 16
        strides = [[L2.CORE_NUM, self.head_dims[-1] * wi_unit // 16, 1, 1], [self.core_strides, 1, 0, 0]]
        return strides

    def gen_out_tcm_dst_strides(self, stage_flag, split_mode, batch=16):
        if split_mode == SplitMode.NORMAL:
            wi = (self.normal_vars[0])
        else:
            wi = (self.remain_vars[0])
        out_len0 = self.c16 * wi * self.o_size[0] // L2.DMA_UNITS
        out_len1 = self.head_dims[-1] // 16
        out_str1 = self.var_list[0] * self.c16 * self.o_size[0] // L2.DMA_UNITS
        strides = [[out_len0, out_len1, 1, 1], [1, out_str1, 0, 0]]
        return strides

    def gen_mask_src_strides(self, m, n, mem_unit = L2.VECTOR_UNITS):
        _n = (((n + 63) // 64) * 64)
        len1 = m // 16 * L2.CORE_NUM
        len0 = n * self.i_size[3] // mem_unit
        str1 = _n * self.i_size[3] // mem_unit
        str0 = 1
        return [[len0, len1, 1, 1], [str0, str1, 0, 0]]
