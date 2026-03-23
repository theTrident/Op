from abc import abstractclassmethod
from AGOPS.utility.data import floor
from AGOPS.utility import L2
from AGOPS.operator_compiler.task.common import OpInfo

class BaseTiler(object):

    def __init__(self, op_info: OpInfo, tensor_infos, dag) -> None:
        self.op_info = op_info
        self.tensor_infos = tensor_infos
        self.dag = dag

    @abstractclassmethod
    def gen_tiling_list(self):
        ...

    @abstractclassmethod
    def gen_placeholder(self):
        ...


class GemmTiler(BaseTiler):

    def __init__(self, op_info: OpInfo, tensor_infos, dag) -> None:
        super().__init__(op_info, tensor_infos, dag)


class BMMTiler(BaseTiler):

    def __init__(self, op_info: OpInfo, tensor_infos, dag) -> None:
        super().__init__(op_info, tensor_infos, dag)

    def gen_placeholder(self):
        return len(self.dag) - 1

    def gen_tiling_list(self):
        '''ifeature occupy 4 group, ofeature occupy 4 group'''
        res = []
        num_placeholder = self.gen_placeholder()
        i_group_num = L2.L2_GROUP_NUM // num_placeholder
        o_group_num = L2.L2_GROUP_NUM // num_placeholder
        i_unit = i_group_num * L2.L2_GROUP_SIZE * L2.CORE_NUM // self.op_info.k // self.op_info.i_list[0].ele_bytes
        o_unit = o_group_num * L2.L2_GROUP_SIZE * L2.CORE_NUM // self.op_info.n // self.op_info.o_list[0].ele_bytes
        m_unit = floor(min(i_unit, o_unit), 16, align_enable=True)
        assert m_unit >= 16, "input k is too large"
        res.append(m_unit)
        m = self.tensor_infos[0].shape[-2]
        b = self.tensor_infos[0].shape[1]
        self.tensor_infos[0].tiling_unit = m_unit
        self.tensor_infos[0].remain_unit = m % m_unit
        self.tensor_infos[2].tiling_unit = m_unit
        self.tensor_infos[2].remain_unit = m % m_unit
        '''if use double buffer m_unit can be half'''
        return res, [b, m]


class RDMsTiler(BaseTiler):

    def __init__(self, op_info: OpInfo, tensor_infos, dag) -> None:
        super().__init__(op_info, tensor_infos, dag)

    def gen_tiling_list(self):
        res = []
        kernel_cnt = 4
        group_num = L2.L2_GROUP_NUM // kernel_cnt
        i_unit = group_num * L2.L2_GROUP_SIZE * L2.CORE_NUM // self.op_info.i_list[0].ele_bytes // self.op_info.i_list[0].shape[-1]
        o_unit = group_num * L2.L2_GROUP_SIZE * L2.CORE_NUM // self.op_info.o_list[0].ele_bytes // self.op_info.o_list[0].shape[-1]
        m_unit = floor(min(i_unit, o_unit), 16, align_enable=True)
        res.append(m_unit)
        m = self.tensor_infos[0].shape[1]
        self.tensor_infos[0].tiling_unit = m_unit
        self.tensor_infos[0].remain_unit = m % m_unit
        self.tensor_infos[1].tiling_unit = m_unit
        self.tensor_infos[1].remain_unit = m % m_unit
        return res, [m]


class VVVTiler(BaseTiler):

    def __init__(self, op_info: OpInfo, tensor_infos, dag, attrs) -> None:
        super().__init__(op_info, tensor_infos, dag)
        self.attrs = attrs

    def gen_tiling_list(self):
        '''in0, in1 out'''
        res = []
        group_num = L2.L2_GROUP_NUM // 3
        shape = self.op_info.i_list[0].shape
        if len(shape) == 2:
            i_unit = group_num * L2.L2_GROUP_SIZE * L2.CORE_NUM // self.op_info.i_list[0].ele_bytes // shape[-1]
            o_unit = group_num * L2.L2_GROUP_SIZE * L2.CORE_NUM // self.op_info.o_list[0].ele_bytes // shape[-1]
            if shape[-1] * 64 > group_num * L2.L2_GROUP_SIZE:
                self.op_info.add_attribute('tile_n', True)
            m_unit = floor(min(i_unit, o_unit), 16, align_enable=True)
            res.append(m_unit)
            m = shape[-2]
        elif len(shape) == 1:
            i_unit = group_num * L2.L2_GROUP_SIZE * L2.CORE_NUM // self.op_info.i_list[0].ele_bytes
            o_unit = group_num * L2.L2_GROUP_SIZE * L2.CORE_NUM // self.op_info.o_list[0].ele_bytes
            m_unit = floor(min(i_unit, o_unit), 16, align_enable=True)
            res.append(m_unit)
            m = shape[-1]
        elif len(shape) == 4:
            i_unit = group_num * L2.L2_GROUP_SIZE * L2.CORE_NUM // self.op_info.i_list[0].ele_bytes// (shape[-1]*shape[-2])
            o_unit = group_num * L2.L2_GROUP_SIZE * L2.CORE_NUM // self.op_info.o_list[0].ele_bytes// (shape[-1]*shape[-2])
            if shape[-3] >= 4:
                self.op_info.add_attribute('tile_n', True)
            m_unit = floor(min(i_unit, o_unit), 4, align_enable=True)
            res.append(m_unit)
            m = shape[-3]
        #TODO
        #other len type
        self.tensor_infos[0].tiling_unit = m_unit
        self.tensor_infos[0].remain_unit = m % m_unit

        if self.tensor_infos[1].src_layout in ["m","M"]:
            self.tensor_infos[1].tiling_unit = self.tensor_infos[1].shape[-1]
            self.tensor_infos[1].remain_unit = self.tensor_infos[1].shape[-1]
        elif self.tensor_infos[1].src_layout in ['KMM16K16']:
            if self.tensor_infos[0].shape[0] < 1:
                self.tensor_infos[1].tiling_unit = 16
                self.tensor_infos[1].remain_unit = 16
            else:
                self.tensor_infos[1].tiling_unit = self.tensor_infos[1].shape[-4]
                self.tensor_infos[1].remain_unit = self.tensor_infos[1].shape[-4]
        else:
            self.tensor_infos[1].tiling_unit = m_unit
            self.tensor_infos[1].remain_unit = m % m_unit
        self.tensor_infos[2].tiling_unit = m_unit
        self.tensor_infos[2].remain_unit = m % m_unit

        # Conservative correctness fallback for (M, N) x (M, 1) m_packed broadcast:
        # dynamic M can be small at runtime and M1 multi-core RDMA packing may overread due to 128B granularity.
        m1_single_core_fallback = False
        if self.attrs.get('broadcast') == 'm_packed' and getattr(self.op_info, 'layout_in1', None) == 'M1' and not self.op_info.tile_n:
            m_dim = self.tensor_infos[1].shape[-2] if len(self.tensor_infos[1].shape) >= 2 else None
            if isinstance(m_dim, int):
                align_m = L2.DMA_UNITS // max(1, self.tensor_infos[1].ele_bytes)
                m1_single_core_fallback = m_dim <= align_m
            else:
                # Dynamic M: fallback conservatively to preserve correctness.
                m1_single_core_fallback = True
        if m1_single_core_fallback:
            self.op_info.add_attribute('single_core_fallback', True)
            self.attrs['single_core_fallback'] = True
            for ti in self.tensor_infos:
                if ti is not None:
                    setattr(ti, 'single_core_fallback', True)

        return res, [m]


class VSVTiler(BaseTiler):

    def __init__(self, op_info: OpInfo, tensor_infos, dag) -> None:
        super().__init__(op_info, tensor_infos, dag)

    def gen_tiling_list(self):
        '''in, out, scalar'''
        res = []
        group_num = L2.L2_GROUP_NUM // 2
        shape = self.op_info.i_list[0].shape
        mem_for_use = group_num * L2.L2_GROUP_SIZE * L2.CORE_NUM
        i_unit = mem_for_use // self.op_info.i_list[0].ele_bytes
        o_unit = mem_for_use // self.op_info.o_list[0].ele_bytes
        m_unit = floor(min(i_unit, o_unit), 16, align_enable=True)
        res.append(m_unit)
        m = shape[-1]
        self.tensor_infos[0].tiling_unit = m_unit
        self.tensor_infos[0].remain_unit = m % m_unit
        self.tensor_infos[1].tiling_unit = m_unit
        self.tensor_infos[1].remain_unit = m % m_unit
        return res, [m]
