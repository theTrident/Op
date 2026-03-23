import numpy as np
from AGOPS.utility import ParallelDataMap, L2, SHJob, NodeType, Var, SHType
from AGOPS.operator_compiler.kernel import *
from AGOPS.operator_compiler.task.tensor.attention.schedule.buffer_manage import L2BufferManager
from AGOPS.operator_compiler.task.tensor.attention.schedule.remap_cell import DynamicRemapCells


class DynamicKernelManger(object):

    def __init__(self, i_list, o_list, attrs, buffer, rc) -> None:
        self.i_list = i_list
        self.o_list = o_list
        self.attrs = attrs
        self.buffer = buffer
        self.lm = L2BufferManager()
        self.rc = rc
        self.map_of_kernel = {
            NodeType.Gemm: GemmKernel,
            NodeType.ReduceMax: ReduceMaxKernel,
            NodeType.MulsAdd: MulsAddKernel,
            NodeType.SoftMax: SoftmaxKernel,
            NodeType.ReduceMax: ReduceMaxKernel,
            NodeType.Add: AddKernel,
            'Mul': MulKernel,
            'RDMA': KlRDMA,
            'DLT': KlDLT,
            'TDMA': KlTDMA,
            'WDMA': KlWDMA,
            'p1': SoftmaxP1Kernel,
            'Sync': SyncKernel
        }
        self.core_strides = L2.L2_SIZE // L2.DMA_UNITS

    def get_base_kernel(self, node_type, i_list, o_list, core, attrs={}, name='', inter_sbarriers=[], inter_wbarriers=[], inter_addr=None):
        kn = self.map_of_kernel[node_type](name)
        kn.construct(i_list, o_list, attrs)
        kn.set_core_id([core_id for core_id in range(core)])
        if inter_sbarriers:
            kn.set_inter_sbarrier(inter_sbarriers)
        if inter_wbarriers:
            kn.set_inter_wbarrier(inter_wbarriers)
        if inter_addr:
            o_list[-1].inter_addr_id = inter_addr
        return kn

    def set_barrier(self, kn, sb, wb, intro_sb=None, intro_wb=None, addr_id=None):
        kn.set_sbarrier(sb)
        kn.set_wbarrier(wb)
        if intro_sb:
            kn.set_inter_sbarrier(intro_sb)
            kn.set_head_addr_id(addr_id)
            kn.tensor_out_list[0].inter_addr_id = addr_id
        if intro_wb:
            kn.set_inter_wbarrier(intro_wb)
            kn.set_head_addr_id(addr_id)
            kn.tensor_in_list[0].inter_addr_id = addr_id

    def sync(self, job, sb, wb):
        sync_kn = self.get_base_kernel('Sync', [], [], L2.CORE_NUM, name='sync')
        self.set_barrier(sync_kn, sb, wb)
        job._fn(sync_kn)

    def read_q(self, job, head = 1, addr_generator=None, sb=[0]):
        addr_q = self.buffer['Q_addr']
        ten = self.i_list[0]
        shape = (self.rc.head_dims[0] // 16, 16, 16)
        data_map = ParallelDataMap(1, L2.CORE_NUM, [i for i in range(L2.CORE_NUM)])
        src_str = self.rc.get_q_tcm_src_strides(head, self.rc.batch)
        dst_str = self.rc.get_q_l2_dst_strides(head)
        tcm_q = self.lm.gen_tcm_tensor(ten, 'tcm_q_', shape, addr_generator=addr_generator, strides=src_str, addr=0)
        l2_q = self.lm.gen_l2_tensor(ten, 'l2_q_', addr_q, shape, data_map, dst_str)

        wb = [12]
        ld_q_kn = self.get_base_kernel('RDMA', [tcm_q], [l2_q], L2.CORE_NUM, name='read_q')
        self.set_barrier(ld_q_kn, sb, wb)
        job._fn(ld_q_kn)

    def dlt_ofeature(self, job, head = 1, sb=[], wb=[]):
        ten = self.i_list[0]
        i_addr = self.buffer['ofeature_mm_2']
        o_addr = self.buffer['Q_addr']

        src_shape = (4, self.rc.head_dims[0] * head // 16, 16)
        dst_shape = (self.rc.head_dims[0] * head // 16, 4, 16)
        core_map = ParallelDataMap(0, L2.CORE_NUM, [i for i in range(L2.CORE_NUM)])
        dst_str = self.rc.get_transpose_strides(head)
        i_ten = self.lm.gen_l2_tensor(ten, '', i_addr, src_shape, core_map, None)
        o_ten = self.lm.gen_l2_tensor(ten, '', o_addr, dst_shape, core_map, dst_str)
        dlt_kn = self.get_base_kernel('DLT', [i_ten], [o_ten], L2.CORE_NUM, name='last_transpose')
        self.set_barrier(dlt_kn, sb, wb)
        job._fn(dlt_kn)

    def dlt_ifeature(self, job, head = 1, sb=[], wb=[]):
        ten = self.i_list[0]
        i_addr = self.buffer['Q_addr']
        o_addr = self.buffer['mask'] + int(0.5 * L2.L2_GROUP_SIZE)

        src_shape = (self.rc.head_dims[0] * head // 16, 4, 16)
        dst_shape = (4, self.rc.head_dims[0] * head // 16, 16)

        core_map = ParallelDataMap(0, L2.CORE_NUM, [i for i in range(L2.CORE_NUM)])

        src_str = self.rc.get_transpose_strides(head)
        i_ten = self.lm.gen_l2_tensor(ten, '', i_addr, src_shape, core_map, src_str)
        o_ten = self.lm.gen_l2_tensor(ten, '', o_addr, dst_shape, core_map, None)
        dlt_kn = self.get_base_kernel('DLT', [i_ten], [o_ten], L2.CORE_NUM, name='transpose_ifeature')
        self.set_barrier(dlt_kn, sb, wb)
        job._fn(dlt_kn)

    def read_k_index(self, job, len, addr, sb, wb, l2_addr = 0):
        ten = self.i_list[4]
        shape = (len,)
        data_map = ParallelDataMap(1, L2.CORE_NUM, [i for i in range(L2.CORE_NUM)])
        tcm_k_idx = self.lm.gen_tcm_tensor(ten, 'tcm_k_idx', shape, None, None, addr=addr, dtype=self.i_list[4].dtype)
        l2_k_idx = self.lm.gen_l2_tensor(ten, 'l2_k_idx', l2_addr, shape, data_map, dtype=self.i_list[4].dtype)

        ld_k_idx_kn = self.get_base_kernel('RDMA', [tcm_k_idx], [l2_k_idx], L2.CORE_NUM, attrs={'rdma_mode': 'fill_param'}, name='read_k_index')
        self.set_barrier(ld_k_idx_kn, sb, wb)
        job._fn(ld_k_idx_kn)

    def read_v_index(self, job: SHJob, len, addr, sb, wb):
        ten = self.i_list[5]
        shape = (len,)
        data_map = ParallelDataMap(1, L2.CORE_NUM, [i for i in range(L2.CORE_NUM)])
        tcm_v_idx = self.lm.gen_tcm_tensor(ten, 'tcm_v_idx', shape, None, None, addr=addr, dtype=self.i_list[5].dtype)
        l2_v_idx = self.lm.gen_l2_tensor(ten, 'l2_v_idx', 0, shape, data_map, dtype=self.i_list[5].dtype)
        ld_v_idx_kn = self.get_base_kernel('RDMA', [tcm_v_idx], [l2_v_idx], L2.CORE_NUM, attrs={'rdma_mode': 'fill_param'}, name='read_v_index')
        self.set_barrier(ld_v_idx_kn, sb, wb)
        job._fn(ld_v_idx_kn)

    def read_v(self, job, len, addr, sb, wb, pp = 0, head = 1, param_group_idx=0):
        ten = self.i_list[2]
        shape = (len, self.attrs['head_dim'] // 16, 16, 16)
        src_str = self.rc.get_k_l2_src_strides(len, head)
        dst_str = self.rc.get_v_l2_dst_strides(len)
        o_addr = self.buffer['V_pong_1'] if pp == 0 else self.buffer['V_ping_1']
        data_map = ParallelDataMap(1, L2.CORE_NUM, [i for i in range(L2.CORE_NUM)])
        tcm_v = self.lm.gen_tcm_tensor(ten, 'tcm_v_', shape, None, src_str, addr=addr)
        attrs_v = {'rdma_mode': 'gather', 'axis': 0, 'param_group_idx': param_group_idx}
        if self.i_list[2].dtype == SHType.fp8:
            attrs_v['cast_type'] = self.attrs['cast_type']
            attrs_v['cast_bias'] = self.attrs['cast_bias']
        v = self.lm.gen_l2_tensor(ten, 'l2_v', o_addr, shape, data_map, dst_str, dtype=self.o_list[0].dtype)

        ld_kn = self.get_base_kernel('RDMA', [tcm_v], [v], L2.CORE_NUM, attrs=attrs_v, name='read_v')
        self.set_barrier(ld_kn, sb, wb)
        job._fn(ld_kn)

    def read_v_v2(self, job, len, addr, sb, wb, pp = 0, head = 1, param_group_idx=0):
        ten = self.i_list[2]
        shape = (len, self.attrs['head_dim'] // 16, 16, 16)
        src_str = self.rc.get_k_l2_src_strides(len, head)
        dst_str = self.rc.get_v_l2_dst_strides(len)
        o_addr = L2.L2_GROUP_SIZE * 3
        data_map = ParallelDataMap(1, L2.CORE_NUM, [i for i in range(L2.CORE_NUM)])
        tcm_v = self.lm.gen_tcm_tensor(ten, 'tcm_v_', shape, None, src_str, addr=addr)
        attrs_v = {'rdma_mode': 'gather', 'axis': 0, 'param_group_idx': param_group_idx}
        if self.i_list[2].dtype == SHType.fp8:
            attrs_v['cast_type'] = self.attrs['cast_type']
            attrs_v['cast_bias'] = self.attrs['cast_bias']
        v = self.lm.gen_l2_tensor(ten, 'l2_v', o_addr, shape, data_map, dst_str, dtype=self.o_list[0].dtype)
        ld_kn = self.get_base_kernel('RDMA', [tcm_v], [v], L2.CORE_NUM, attrs=attrs_v, name='read_v')
        self.set_barrier(ld_kn, sb, wb)
        job._fn(ld_kn)

    def read_v_one_core(self, job, len, addr, sb, wb, pp = 0, head = 1, param_group_idx=0):
        ten = self.i_list[2]
        shape = (len, self.attrs['head_dim'] // 16, 16, 16)
        src_str = self.rc.get_k_l2_src_strides(len, head)
        dst_str = self.rc.get_v_l2_dst_strides(len)
        o_addr = L2.L2_GROUP_SIZE if pp == 0 else 2 * L2.L2_GROUP_SIZE
        data_map = ParallelDataMap(1, L2.CORE_NUM, [i for i in range(L2.CORE_NUM)])
        tcm_v = self.lm.gen_tcm_tensor(ten, 'tcm_v_', shape, None, src_str, addr=addr)
        attrs_v = {'rdma_mode': 'gather', 'axis': 0, 'param_group_idx': param_group_idx}
        if self.i_list[2].dtype == SHType.fp8:
            attrs_v['cast_type'] = self.attrs['cast_type']
            attrs_v['cast_bias'] = self.attrs['cast_bias']
        v = self.lm.gen_l2_tensor(ten, 'l2_v', o_addr, shape, data_map, dst_str, dtype=self.o_list[0].dtype)
        ld_kn = self.get_base_kernel('RDMA', [tcm_v], [v], L2.CORE_NUM, attrs=attrs_v, name='read_v')
        self.set_barrier(ld_kn, sb, wb)
        job._fn(ld_kn)

    def read_v_large(self, job, len, addr, sb, wb, head = 1, param_group_idx=0):
        ten = self.i_list[2]
        shape = (len, self.attrs['head_dim'] // 16, 16, 16)
        src_str = self.rc.get_k_l2_src_strides(len, head)
        dst_str = self.rc.get_v_l2_dst_strides(len)
        o_addr = L2.L2_GROUP_SIZE * 2
        data_map = ParallelDataMap(1, L2.CORE_NUM, [i for i in range(L2.CORE_NUM)])
        tcm_v = self.lm.gen_tcm_tensor(ten, 'tcm_v_', shape, None, src_str, addr=addr)
        attrs_v = {'rdma_mode': 'gather', 'axis': 0, 'param_group_idx': param_group_idx}
        if self.i_list[2].dtype == SHType.fp8:
            attrs_v['cast_type'] = self.attrs['cast_type']
            attrs_v['cast_bias'] = self.attrs['cast_bias']
        v = self.lm.gen_l2_tensor(ten, 'l2_v', o_addr, shape, data_map, dst_str, dtype=self.o_list[0].dtype)
        ld_kn = self.get_base_kernel('RDMA', [tcm_v], [v], L2.CORE_NUM, attrs=attrs_v, name='read_v')
        self.set_barrier(ld_kn, sb, wb)
        job._fn(ld_kn)

    def read_k(self, job, len, addr, sb, wb, pp = 0, head = 1, param_group_idx=0):
        ten = self.i_list[1]
        o_addr = self.buffer['K_ping_1'] if pp == 0 else self.buffer['K_pong_1']
        shape = (len, self.attrs['head_dim'] // 16, 16, 16)
        src_str = self.rc.get_k_l2_src_strides(len, head)
        dst_str = self.rc.get_k_l2_dst_strides(len)
        data_map = ParallelDataMap(1, L2.CORE_NUM, [i for i in range(L2.CORE_NUM)])
        tcm_k = self.lm.gen_tcm_tensor(ten, 'tcm_k_', shape, None, src_str, addr=addr)
        l2_k = self.lm.gen_l2_tensor(ten, 'l2_k', o_addr, shape, data_map, dst_str, dtype=self.i_list[0].dtype)
        attrs_k = {'rdma_mode': 'gather', 'axis': 0, 'param_group_idx': param_group_idx}
        if self.i_list[1].dtype == SHType.fp8:
            attrs_k['cast_type'] = self.attrs['cast_type']
            attrs_k['cast_bias'] = self.attrs['cast_bias']
        ld_kn = self.get_base_kernel('RDMA', [tcm_k], [l2_k], L2.CORE_NUM, attrs=attrs_k, name='read_k')
        self.set_barrier(ld_kn, sb, wb)
        job._fn(ld_kn)

    def read_k_v3(self, job, len, addr, sb, wb, pp = 0, head = 1, param_group_idx=0):
        ten = self.i_list[1]
        o_addr = L2.L2_GROUP_SIZE if pp == 0 else 2 * L2.L2_GROUP_SIZE
        shape = (len, self.attrs['head_dim'] // 16, 16, 16)
        src_str = self.rc.get_k_l2_src_strides(len, head)
        dst_str = self.rc.get_k_l2_dst_strides(len)
        data_map = ParallelDataMap(1, L2.CORE_NUM, [i for i in range(L2.CORE_NUM)])
        tcm_k = self.lm.gen_tcm_tensor(ten, 'tcm_k_', shape, None, src_str, addr=addr)
        l2_k = self.lm.gen_l2_tensor(ten, 'l2_k', o_addr, shape, data_map, dst_str, dtype=self.i_list[0].dtype)
        attrs_k = {'rdma_mode': 'gather', 'axis': 0, 'param_group_idx': param_group_idx}
        if self.i_list[1].dtype == SHType.fp8:
            attrs_k['cast_type'] = self.attrs['cast_type']
            attrs_k['cast_bias'] = self.attrs['cast_bias']
        ld_kn = self.get_base_kernel('RDMA', [tcm_k], [l2_k], L2.CORE_NUM, attrs=attrs_k, name='read_k')
        self.set_barrier(ld_kn, sb, wb)
        job._fn(ld_kn)

    def write(self, job, sb, wb, head = 1, addr_gen=None):
        addr_q = self.buffer['Q_addr']
        ten = self.o_list[0]
        shape = (self.i_list[0].shape[1], 16, 16)
        data_map = ParallelDataMap(1, L2.CORE_NUM, [i for i in range(L2.CORE_NUM)])
        src_str = self.rc.get_wr_strides(head)
        dst_str = self.rc.get_q_tcm_src_strides(head, self.rc.batch)
        o_ten = self.lm.gen_tcm_tensor(ten, 'tcm_in', shape, addr_generator=addr_gen, strides=dst_str, addr=0)
        i_ten = self.lm.gen_l2_tensor(ten, 'l2_out', addr_q, shape, data_map, src_str)

        sd_kn = self.get_base_kernel('WDMA', [i_ten], [o_ten], L2.CORE_NUM, name='store')
        self.set_barrier(sd_kn, sb, wb)
        job._fn(sd_kn)

    def write_multi(self, job, sb, wb, head = 1, addr_gen=None):
        addr_q = self.buffer['Q_addr']
        ten = self.o_list[0]
        shape = (self.rc.head_dims[0] // 16, 16, 16)
        data_map = ParallelDataMap(1, L2.CORE_NUM, [i for i in range(L2.CORE_NUM)])
        src_str = self.rc.get_wr_strides(head)
        dst_str = self.rc.get_q_tcm_src_strides(head, self.rc.batch)
        o_ten = self.lm.gen_tcm_tensor(ten, 'tcm_in', shape, addr_generator=addr_gen, strides=dst_str, addr=0)
        i_ten = self.lm.gen_l2_tensor(ten, 'l2_out', addr_q, shape, data_map, src_str)

        sd_kn = self.get_base_kernel('WDMA', [i_ten], [o_ten], L2.CORE_NUM, name='store')
        self.set_barrier(sd_kn, sb, wb)
        job._fn(sd_kn)

    def mm1_v2(self, job, len, len_sum, of_index, sb, wb, norm_res=[], pp=0, batch_size = 16):
        f_addr = self.buffer['Q_addr']
        o_addr = self.buffer['ofeature_mm_1'] + of_index * 256 * 4
        w_base_addr = self.buffer['K_ping_1'] if pp == 0 else self.buffer['K_pong_1']
        w_addr = w_base_addr + of_index * 64 * self.rc.head_dims[0] * 2
        ten = self.i_list[0]
        w_shape = (len, self.rc.head_dims[0] // 16, 16, 16)
        f_shape = (self.rc.head_dims[0] // 16, batch_size, 16)
        o_shape = (len, 16, 16)
        data_map = ParallelDataMap(0, L2.CORE_NUM, [i for i in range(L2.CORE_NUM)])
        o_str = self.rc.get_mm_dst_strides(SHType.fp32, norm_res, batch_size, len, len_sum)
        f = self.lm.gen_l2_tensor(ten, '', f_addr, f_shape, data_map)
        w = self.lm.gen_l2_tensor(ten, '', w_addr, w_shape, data_map, strides=None)
        o = self.lm.gen_l2_tensor(ten, ' ', o_addr, o_shape, data_map, strides=o_str, dtype=SHType.fp32)
        mm1 = self.get_base_kernel(NodeType.Gemm, [f, w], [o], 1, attrs={'out_4': False}, name='mm1')
        mm1.set_core_id([i for i in range(L2.CORE_NUM)])
        self.set_barrier(mm1, sb, wb)
        job._fn(mm1)

    def mm1_v3(self, job, len, len_sum, of_index, name, sb, wb, norm_res=[], pp=0, batch_size = 16):
        f_addr = self.buffer['Q_addr']
        o_addr = 5 * L2.L2_GROUP_SIZE + of_index * 256 * 4
        w_addr = L2.L2_GROUP_SIZE + of_index * self.rc.head_dims[0] * 64 * 2
        ten = self.i_list[0]
        w_shape = (len, self.rc.head_dims[0] // 16, 16, 16)
        f_shape = (self.rc.head_dims[0] // 16, batch_size, 16)
        o_shape = (len, 16, 16)
        data_map = ParallelDataMap(0, L2.CORE_NUM, [i for i in range(L2.CORE_NUM)])
        o_str = self.rc.get_mm_dst_strides(SHType.fp32, norm_res, batch_size, len, len_sum)
        f = self.lm.gen_l2_tensor(ten, '', f_addr, f_shape, data_map)
        w = self.lm.gen_l2_tensor(ten, '', w_addr, w_shape, data_map, strides=None)
        o = self.lm.gen_l2_tensor(ten, ' ', o_addr, o_shape, data_map, strides=o_str, dtype=SHType.fp32)
        mm1 = self.get_base_kernel(NodeType.Gemm, [f, w], [o], 1, attrs={'out_4': False}, name=name)
        mm1.set_core_id([i for i in range(L2.CORE_NUM)])
        self.set_barrier(mm1, sb, wb)
        job._fn(mm1)

    def mm1_large(self, job, len, of_index, w_index, name, sb, wb, pp=0, core_id = 0, batch_no = 0):
        f_addr = self.buffer['mask'] + int(0.5 * L2.L2_GROUP_SIZE) + batch_no * self.rc.head_dims[0] * 2
        w_base_addr = L2.L2_GROUP_SIZE if pp == 0 else 2 * L2.L2_GROUP_SIZE
        o_addr = 4 * L2.L2_GROUP_SIZE + of_index * 256 * 4
        w_addr = w_base_addr + w_index * self.rc.head_dims[0] * 64 * 2
        ten = self.i_list[0]
        w_shape = (len, self.rc.head_dims[0] // 16, 16, 16)
        f_shape = (self.rc.head_dims[0] // 16, 1, 16)
        o_shape = (len, 1, 16)
        data_map = ParallelDataMap(0, 1, [i for i in range(1)])
        o_str = None
        f = self.lm.gen_l2_tensor(ten, '', f_addr, f_shape, data_map)
        w = self.lm.gen_l2_tensor(ten, '', w_addr, w_shape, data_map, strides=None)
        o = self.lm.gen_l2_tensor(ten, ' ', o_addr, o_shape, data_map, strides=o_str, dtype=SHType.fp32)
        mm1 = self.get_base_kernel(NodeType.Gemm, [f, w], [o], 1, attrs={}, name=name)
        mm1.set_core_id([core_id])
        self.set_barrier(mm1, sb, wb)
        job._fn(mm1)

    def mm2_v3(self, job, if_index, of_index, len, sb, wb, batch_size = 16, pp = 0):
        f_addr = self.buffer['add_O']
        o_addr = self.buffer['ofeature_mm_2'] + of_index * self.rc.head_dims[0] * 2
        ten = self.i_list[0]
        w_shape = (self.rc.head_dims[0] // 16, len, 16, 16)
        w_addr = self.buffer['V_pong_1'] if pp == 0 else self.buffer['V_ping_1']
        f_shape = (len, batch_size, 16)
        o_shape = (self.rc.head_dims[0] // 16, batch_size, 16)
        data_map = ParallelDataMap(0, L2.CORE_NUM, [i for i in range(L2.CORE_NUM)])
        f = self.lm.gen_l2_tensor(ten, '', f_addr, f_shape, data_map)
        w = self.lm.gen_l2_tensor(
            ten,
            '',
            w_addr,
            w_shape,
            data_map,
        )
        o_str = self.rc.get_mm_dst_strides_v2(self.o_list[0].dtype, batch_size)
        o = self.lm.gen_l2_tensor(ten, ' ', o_addr, o_shape, data_map, strides=o_str)
        mm2 = self.get_base_kernel(NodeType.Gemm, [f, w], [o], core=1, attrs={'swap_weight_mode': True, 'out_4': False}, name=f'mm2_')
        mm2.set_core_id([i for i in range(L2.CORE_NUM)])
        self.set_barrier(mm2, sb, wb)
        job._fn(mm2)

    def mm2_v4(self, job, w_index, of_index, len, sb, wb, batch_size = 16, pp = 0, partition = 2):
        f_addr = self.buffer['add_O']
        o_addr = self.buffer['ofeature_mm_2'] + of_index * self.rc.head_dims[0] // partition * 2
        ten = self.i_list[0]
        w_shape = (self.rc.head_dims[0] // partition // 16, len, 16, 16)
        w_base_addr = self.buffer['V_pong_1'] if pp == 0 else self.buffer['V_ping_1']
        w_addr = w_base_addr + w_index * self.rc.head_dims[0] // partition * len * 16 * 2 // L2.CORE_NUM
        f_shape = (len, batch_size, 16)
        o_shape = (self.rc.head_dims[0] // partition // 16, batch_size, 16)
        data_map = ParallelDataMap(0, 1, [i for i in range(1)])
        f = self.lm.gen_l2_tensor(ten, '', f_addr, f_shape, data_map)
        w = self.lm.gen_l2_tensor(
            ten,
            '',
            w_addr,
            w_shape,
            data_map,
        )
        o_str = self.rc.get_mm_dst_strides_v2(self.o_list[0].dtype, batch_size, int(self.rc.head_dims[0] // partition))
        o = self.lm.gen_l2_tensor(ten, ' ', o_addr, o_shape, data_map, strides=o_str)
        mm2 = self.get_base_kernel(NodeType.Gemm, [f, w], [o], core=1, attrs={'swap_weight_mode': True, 'out_4': False}, name=f'mm2_')
        mm2.set_core_id([i for i in range(L2.CORE_NUM)])
        self.set_barrier(mm2, sb, wb)
        job._fn(mm2)

    def mm2_v5(self, job, w_index, of_index, len, sb, wb, batch_size = 16, partition = 2, head_no=0):
        f_addr = L2.L2_GROUP_SIZE
        o_addr = self.buffer['ofeature_mm_2'] + of_index * self.rc.head_dims[0] // partition * 2 + head_no * self.rc.head_dims[0] // partition * 2
        ten = self.i_list[0]
        w_shape = (self.rc.head_dims[0] // partition // 16, len, 16, 16)
        w_base_addr = 3 * L2.L2_GROUP_SIZE
        w_addr = w_base_addr + w_index * self.rc.head_dims[0] // partition * len * 16 * 2 // L2.CORE_NUM
        f_shape = (len, batch_size, 16)
        o_shape = (self.rc.head_dims[0] // partition // 16, batch_size, 16)
        data_map = ParallelDataMap(0, 1, [i for i in range(1)])
        f = self.lm.gen_l2_tensor(ten, '', f_addr, f_shape, data_map)
        w = self.lm.gen_l2_tensor(
            ten,
            '',
            w_addr,
            w_shape,
            data_map,
        )
        o_str = self.rc.get_mm_dst_strides_v2(self.o_list[0].dtype, batch_size, int(self.rc.head_dims[0] // partition))
        o = self.lm.gen_l2_tensor(ten, ' ', o_addr, o_shape, data_map, strides=o_str)
        mm2 = self.get_base_kernel(NodeType.Gemm, [f, w], [o], core=1, attrs={'swap_weight_mode': True, 'out_4': False}, name=f'mm2_')
        mm2.set_core_id([i for i in range(L2.CORE_NUM)])
        self.set_barrier(mm2, sb, wb)
        job._fn(mm2)

    def mm2_large(self, job, w_index, of_index, len, sb, wb, batch_size = 16, partition = 2, head_no=0):
        f_addr = L2.L2_GROUP_SIZE
        o_addr = self.buffer['ofeature_mm_2'] + of_index * self.rc.head_dims[0] // partition * 2 + head_no * self.rc.head_dims[0] // partition * 2
        ten = self.i_list[0]
        w_shape = (self.rc.head_dims[0] // partition // 16, len, 16, 16)
        w_base_addr = 2 * L2.L2_GROUP_SIZE
        w_addr = w_base_addr + w_index * self.rc.head_dims[0] // partition * len * 16 * 2 // L2.CORE_NUM
        f_shape = (len, batch_size, 16)
        o_shape = (self.rc.head_dims[0] // partition // 16, batch_size, 16)
        data_map = ParallelDataMap(0, L2.CORE_NUM, [i for i in range(L2.CORE_NUM)])
        f = self.lm.gen_l2_tensor(ten, '', f_addr, f_shape, data_map)
        w = self.lm.gen_l2_tensor(
            ten,
            '',
            w_addr,
            w_shape,
            data_map,
        )
        o_str = self.rc.get_mm_dst_strides_v2(self.o_list[0].dtype, batch_size, int(self.rc.head_dims[0] // partition))
        o = self.lm.gen_l2_tensor(ten, ' ', o_addr, o_shape, data_map, strides=o_str)
        mm2 = self.get_base_kernel(NodeType.Gemm, [f, w], [o], core=1, attrs={'swap_weight_mode': True, 'out_4': False}, name=f'mm2_')
        mm2.set_core_id([i for i in range(L2.CORE_NUM)])
        self.set_barrier(mm2, sb, wb)
        job._fn(mm2)

    def mm2_one_core(self,
                     job,
                     index,
                     len,
                     sb,
                     wb,
                     batch_no = 0,
                     pp = 0,
                     core_id = 0,
                     partition = 2,
                     is_large = 0):
        f_addr = 5 * L2.L2_GROUP_SIZE if is_large else 3 * L2.L2_GROUP_SIZE
        o_addr = int(6 * L2.L2_GROUP_SIZE) + index * self.rc.head_dims[0] // partition * 2 + batch_no * self.rc.head_dims[0] * 2
        ten = self.i_list[0]
        w_shape = (self.rc.head_dims[0] // partition // 16, len, 16, 16)
        w_base_addr = 1 * L2.L2_GROUP_SIZE if pp == 0 else 2 * L2.GROUP_SIZE
        w_addr = w_base_addr + index * self.rc.head_dims[0] // partition * len * 16 * 2 // L2.CORE_NUM
        f_shape = (len, 1, 16)
        o_shape = (self.rc.head_dims[0] // partition // 16, 1, 16)
        data_map = ParallelDataMap(0, L2.CORE_NUM, [i for i in range(L2.CORE_NUM)])
        f = self.lm.gen_l2_tensor(ten, '', f_addr, f_shape, data_map)
        w = self.lm.gen_l2_tensor(
            ten,
            '',
            w_addr,
            w_shape,
            data_map,
        )
        o = self.lm.gen_l2_tensor(ten, ' ', o_addr, o_shape, data_map)
        mm2 = self.get_base_kernel(NodeType.Gemm, [f, w], [o], core=1, attrs={
            'swap_weight_mode': True,
        }, name=f'mm2')
        mm2.set_core_id([core_id])
        self.set_barrier(mm2, sb, wb)
        job._fn(mm2)

    def mm2_one_core_ci(self, job, index, len, sb, wb, pp= 0, core_id = 0):
        f_addr = 5 * L2.L2_GROUP_SIZE + index * 512 * 2 + pp * 256 * 2
        o_addr = 3 * L2.L2_GROUP_SIZE if pp == 0 else 4 * L2.L2_GROUP_SIZE
        ten = self.i_list[0]
        w_shape = (self.rc.head_dims[0] // 16, len, 16, 16)
        w_base_addr = 1 * L2.L2_GROUP_SIZE if pp == 0 else 2 * L2.L2_GROUP_SIZE
        w_addr = w_base_addr
        f_shape = (len, 1, 16)
        o_shape = (self.rc.head_dims[0] // 16, 1, 16)
        data_map = ParallelDataMap(0, L2.CORE_NUM, [i for i in range(L2.CORE_NUM)])
        f = self.lm.gen_l2_tensor(ten, '', f_addr, f_shape, data_map)
        w = self.lm.gen_l2_tensor(
            ten,
            '',
            w_addr,
            w_shape,
            data_map,
        )
        o = self.lm.gen_l2_tensor(ten, ' ', o_addr, o_shape, data_map, dtype=SHType.fp32)

        mm2 = self.get_base_kernel(NodeType.Gemm, [f, w], [o], core=1, attrs={
            'swap_weight_mode': True,
        }, name=f'mm2')
        mm2.set_core_id([core_id])
        self.set_barrier(mm2, sb, wb)
        job._fn(mm2)

    def gen_mask(self, job, valid_len, l, left_index, right_index, core_id=0, sb=[], wb=[], name=''):
        l2_addr = self.buffer['mask'] + core_id * L2.L2_SIZE
        ten = self.i_list[3]
        shape = (1, ((l * 16) + 63) / 64 * 64)

        data_map = ParallelDataMap(1, L2.CORE_NUM, [i for i in range(L2.CORE_NUM)])
        nop = self.lm.gen_l2_tensor(
            ten,
            'nop',
            l2_addr,
            shape,
            data_map,
        )
        l2_mask = self.lm.gen_l2_tensor(
            ten,
            'l2_mask_',
            l2_addr,
            shape,
            data_map,
        )

        gen_mask_kn = self.get_base_kernel('TDMA', [nop], [l2_mask],
                                           L2.CORE_NUM,
                                           attrs={
                                               'valid_length': valid_len,
                                               'left_index': left_index,
                                               'right_index': right_index
                                           },
                                           name=name)
        self.set_barrier(gen_mask_kn, sb, wb)
        gen_mask_kn.set_core_id([core_id])
        job._fn(gen_mask_kn)

    def mulsadd(self, job, len, sb, wb, if_index, name=''):
        lhs_addr = 5 * L2.L2_GROUP_SIZE + if_index * len * 16 * 4
        rhs_addr = self.buffer['mask']
        o_addr = 2 * L2.L2_GROUP_SIZE
        ten = self.i_list[0]
        shape = (L2.CORE_NUM, len * 16)

        data_map = ParallelDataMap(0, L2.CORE_NUM, [i for i in range(L2.CORE_NUM)])

        lhs = self.lm.gen_l2_tensor(ten, '', lhs_addr, shape, data_map, dtype=SHType.fp32)

        rhs = self.lm.gen_l2_tensor(ten, '', rhs_addr, (1, len * 16), data_map, dtype=self.i_list[3].dtype)
        scalar = self.lm.gen_scalar_tensor(ten, 'scalar', scalar=np.float32(1 / np.sqrt(self.rc.head_dims[0])))
        o = self.lm.gen_l2_tensor(ten, ' ', o_addr, shape, data_map, dtype=SHType.fp32)
        muls_add = self.get_base_kernel(NodeType.MulsAdd, [lhs, rhs, scalar], [o], 1, name=name)
        muls_add.set_core_id([i for i in range(L2.CORE_NUM)])
        self.set_barrier(muls_add, sb, wb)
        job._fn(muls_add)

    def mulsadd_one_core(self, job, core_id, len, sb, wb, name=''):
        lhs_addr = 4 * L2.L2_GROUP_SIZE
        rhs_addr = self.buffer['mask']
        o_addr = 3 * L2.L2_GROUP_SIZE
        ten = self.i_list[0]
        shape = (1, len * 16)

        data_map = ParallelDataMap(0, 1, [i for i in range(1)])

        lhs = self.lm.gen_l2_tensor(ten, '', lhs_addr, shape, data_map, dtype=SHType.fp32)

        rhs = self.lm.gen_l2_tensor(ten, '', rhs_addr, (1, len * 16), data_map, dtype=self.i_list[3].dtype)
        scalar = self.lm.gen_scalar_tensor(ten, 'scalar', scalar=np.float32(1 / np.sqrt(self.rc.head_dims[0])))
        o = self.lm.gen_l2_tensor(ten, ' ', o_addr, shape, data_map, dtype=SHType.fp32)
        muls_add = self.get_base_kernel(NodeType.MulsAdd, [lhs, rhs, scalar], [o], 1, name=name)
        muls_add.set_core_id([core_id])
        self.set_barrier(muls_add, sb, wb)
        job._fn(muls_add)

    def add(self, job, core_id, core_num, comp_no, is_last, batch_no, sb, wb, name=''):
        group_no_list = [[3, 4, 7], [3, 7, 0.5], [4, 0.5, 7], [4, 0.5, 6], [3, 7, 6]]
        lhs_addr = int(group_no_list[comp_no][0] * L2.L2_GROUP_SIZE)
        rhs_addr = int(group_no_list[comp_no][1] * L2.L2_GROUP_SIZE)
        o_addr = int(group_no_list[comp_no][2] * L2.L2_GROUP_SIZE)
        if is_last:
            o_addr = o_addr + batch_no * self.rc.head_dims[0] * 2
        ten = self.i_list[0]
        shape = (1, self.rc.head_dims[0])

        data_map = ParallelDataMap(0, core_num, [i for i in range(core_num)])

        lhs = self.lm.gen_l2_tensor(ten, '', lhs_addr, shape, data_map, dtype=SHType.fp32)

        rhs = self.lm.gen_l2_tensor(ten, '', rhs_addr, shape, data_map, dtype=SHType.fp32)

        o_dtype = self.o_list[0].dtype if is_last else SHType.fp32
        o = self.lm.gen_l2_tensor(ten, ' ', o_addr, shape, data_map, dtype=o_dtype)

        add = self.get_base_kernel(NodeType.Add, [lhs, rhs], [o], 1, name=name)
        add.set_core_id([core_id])
        self.set_barrier(add, sb, wb)
        job._fn(add)

    def reduce_max(self, job, len, sb, wb, name=''):
        lhs_addr = 2 * L2.L2_GROUP_SIZE
        o_addr = 1 * L2.L2_GROUP_SIZE
        ten = self.i_list[0]
        shape = (L2.CORE_NUM, len * 16)

        data_map = ParallelDataMap(0, L2.CORE_NUM, [i for i in range(L2.CORE_NUM)])

        lhs = self.lm.gen_l2_tensor(ten, '', lhs_addr, shape, data_map, dtype=SHType.fp32)

        o = self.lm.gen_l2_tensor(ten, ' ', o_addr, shape, data_map, dtype=SHType.fp32)

        reduce_max = self.get_base_kernel(NodeType.ReduceMax, [lhs], [o], 1, attrs={'softmax_pipe': 1}, name=name)
        reduce_max.set_core_id([i for i in range(L2.CORE_NUM)])
        self.set_barrier(reduce_max, sb, wb)
        job._fn(reduce_max)

    def reduce_max_one_core(self, job, core_id, len, sb, wb, name='', is_large=False):
        lhs_addr = 3 * L2.L2_GROUP_SIZE
        o_addr = 2 * L2.L2_GROUP_SIZE
        ten = self.i_list[0]
        shape = (1, len * 16)

        data_map = ParallelDataMap(0, 1, [i for i in range(1)])

        lhs = self.lm.gen_l2_tensor(ten, '', lhs_addr, shape, data_map, dtype=SHType.fp32)

        o = self.lm.gen_l2_tensor(ten, ' ', o_addr, shape, data_map, dtype=SHType.fp32)
        if is_large:
            reduce_max = self.get_base_kernel(NodeType.ReduceMax, [lhs], [o], 1, attrs={'softmax_pipe': 1, 'mn_mode': False}, name=name)
        else:
            reduce_max = self.get_base_kernel(NodeType.ReduceMax, [lhs], [o], 1, attrs={'softmax_pipe': 1}, name=name)
        reduce_max.set_core_id([core_id])
        self.set_barrier(reduce_max, sb, wb)
        job._fn(reduce_max)

    def softmax_p1(self, job, len, sb, wb, name=''):
        lhs_addr = 2 * L2.L2_GROUP_SIZE
        o_addr = 3 * L2.L2_GROUP_SIZE
        ten = self.i_list[0]
        shape = (L2.CORE_NUM, len * 16)

        data_map = ParallelDataMap(0, L2.CORE_NUM, [i for i in range(L2.CORE_NUM)])

        lhs = self.lm.gen_l2_tensor(ten, '', lhs_addr, shape, data_map, dtype=SHType.fp32)

        o = self.lm.gen_l2_tensor(ten, ' ', o_addr, shape, data_map, dtype=SHType.fp32)

        softmax_p1 = self.get_base_kernel('p1', [lhs], [o], 1, name=name)
        softmax_p1.set_core_id([i for i in range(L2.CORE_NUM)])
        self.set_barrier(softmax_p1, sb, wb)
        job._fn(softmax_p1)

    def softmax_p1_one_core(self, job, core_id, len, sb, wb, name=''):
        lhs_addr = 3 * L2.L2_GROUP_SIZE
        o_addr = 4 * L2.L2_GROUP_SIZE
        ten = self.i_list[0]
        shape = (1, len * 16)

        data_map = ParallelDataMap(0, 1, [i for i in range(1)])

        lhs = self.lm.gen_l2_tensor(ten, '', lhs_addr, shape, data_map, dtype=SHType.fp32)

        o = self.lm.gen_l2_tensor(ten, ' ', o_addr, shape, data_map, dtype=SHType.fp32)

        softmax_p1 = self.get_base_kernel('p1', [lhs], [o], 1, name=name)
        softmax_p1.set_core_id([core_id])
        self.set_barrier(softmax_p1, sb, wb)
        job._fn(softmax_p1)

    def softmax_mul(self, job, len, sb, wb, name=''):
        lhs_addr = 3 * L2.L2_GROUP_SIZE
        rhs_addr = 2 * L2.L2_GROUP_SIZE
        o_addr = 1 * L2.L2_GROUP_SIZE
        ten = self.i_list[0]
        shape = (L2.CORE_NUM, len * 16)

        data_map = ParallelDataMap(0, L2.CORE_NUM, [i for i in range(L2.CORE_NUM)])

        lhs = self.lm.gen_l2_tensor(ten, '', lhs_addr, shape, data_map, dtype=SHType.fp32)

        rhs = self.lm.gen_l2_tensor(ten, '', rhs_addr, shape, data_map, dtype=SHType.fp32)
        one_core_batch = 16 // L2.CORE_NUM
        o_str = self.rc.get_vector_tensor_strides(one_core_batch, len)
        o = self.lm.gen_l2_tensor(ten, ' ', o_addr, shape, data_map, strides=o_str, dtype=self.o_list[0].dtype)

        softmax_mul = self.get_base_kernel('Mul', [lhs, rhs], [o], 1, attrs={'softmax_pipe': 1}, name=name)
        softmax_mul.set_core_id([i for i in range(L2.CORE_NUM)])
        self.set_barrier(softmax_mul, sb, wb)
        job._fn(softmax_mul)

    def softmax_mul_one_core(self, job, core_id, len, sb, wb, name=''):
        lhs_addr = 4 * L2.L2_GROUP_SIZE
        rhs_addr = 3 * L2.L2_GROUP_SIZE
        o_addr = 5 * L2.L2_GROUP_SIZE
        ten = self.i_list[0]
        shape = (1, len * 16)

        data_map = ParallelDataMap(0, 1, [i for i in range(1)])

        lhs = self.lm.gen_l2_tensor(ten, '', lhs_addr, shape, data_map, dtype=SHType.fp32)

        rhs = self.lm.gen_l2_tensor(ten, '', rhs_addr, shape, data_map, dtype=SHType.fp32)
        o_str = None
        o = self.lm.gen_l2_tensor(ten, ' ', o_addr, shape, data_map, strides=o_str, dtype=self.o_list[0].dtype)

        softmax_mul = self.get_base_kernel('Mul', [lhs, rhs], [o], 1, attrs={'softmax_pipe': 1}, name=name)
        softmax_mul.set_core_id([core_id])
        self.set_barrier(softmax_mul, sb, wb)
        job._fn(softmax_mul)

    def softmax_fused_for_one_core(self, job, len, sb, wb, core_id):
        lhs_addr = 4 * L2.L2_GROUP_SIZE
        rhs_addr = self.buffer['mask']
        o_addr = 3 * L2.L2_GROUP_SIZE
        ten = self.i_list[0]
        shape = (1, len * 16)
        data_map = ParallelDataMap(0, 1, [i for i in range(1)])
        lhs = self.lm.gen_l2_tensor(ten, '', lhs_addr, shape, data_map, dtype=SHType.fp32)
        rhs = self.lm.gen_l2_tensor(ten, '', rhs_addr, shape, data_map)
        scalar = self.lm.gen_scalar_tensor(ten, 'scalar', scalar=np.float32(1 / np.sqrt(self.rc.head_dims[0])))
        o = self.lm.gen_l2_tensor(ten, ' ', o_addr, shape, data_map, dtype=self.o_list[0].dtype)
        softmax_kn = self.get_base_kernel(NodeType.SoftMax, [lhs, scalar, rhs], [o], 1, name='softmax_fused')
        softmax_kn.set_core_id([core_id])
        self.set_barrier(softmax_kn, sb, wb)
        job._fn(softmax_kn)

    def softmax_v4(self, job, head, len, sb, wb, batch_size, if_index = 0):
        lhs_addr = self.buffer['ofeature_mm_1'] + if_index * len * 16 * 4
        rhs_addr = self.buffer['mask']
        o_addr = self.buffer['add_O']
        ten = self.i_list[0]
        shape = (L2.CORE_NUM * head, len * 16)
        data_map = ParallelDataMap(0, L2.CORE_NUM, [i for i in range(1)])
        lhs = self.lm.gen_l2_tensor(ten, '', lhs_addr, shape, data_map, dtype=SHType.fp32)
        rhs = self.lm.gen_l2_tensor(ten, '', rhs_addr, shape, data_map)
        scalar = self.lm.gen_scalar_tensor(ten, 'scalar', scalar=np.float32(1 / np.sqrt(self.rc.head_dims[0])))
        one_core_batch = batch_size // L2.CORE_NUM
        o_str = self.rc.get_vector_tensor_strides(one_core_batch, len)
        o = self.lm.gen_l2_tensor(ten, ' ', o_addr, shape, data_map, strides=o_str, dtype=self.o_list[0].dtype)
        softmax_kn = self.get_base_kernel(NodeType.SoftMax, [lhs, scalar, rhs], [o], 1, name='softmax_fused')
        softmax_kn.set_core_id([i for i in range(L2.CORE_NUM)])
        self.set_barrier(softmax_kn, sb, wb)
        job._fn(softmax_kn)

    def softmax_v5(self, job, head, len, sb, wb, batch_size = 16, if_index = 0):
        lhs_addr = 5 * L2.L2_GROUP_SIZE + if_index * len * 16 * 4
        rhs_addr = self.buffer['mask']
        o_addr = 1 * L2.L2_GROUP_SIZE
        ten = self.i_list[0]
        shape = (L2.CORE_NUM * head, len * 16)
        data_map = ParallelDataMap(0, L2.CORE_NUM, [i for i in range(1)])
        lhs = self.lm.gen_l2_tensor(ten, '', lhs_addr, shape, data_map, dtype=SHType.fp32)
        rhs = self.lm.gen_l2_tensor(ten, '', rhs_addr, shape, data_map)
        scalar = self.lm.gen_scalar_tensor(ten, 'scalar', scalar=np.float32(1 / np.sqrt(self.rc.head_dims[0])))
        one_core_batch = batch_size // L2.CORE_NUM
        o_str = self.rc.get_vector_tensor_strides(one_core_batch, len)
        o = self.lm.gen_l2_tensor(ten, ' ', o_addr, shape, data_map, strides=o_str, dtype=self.o_list[0].dtype)
        softmax_kn = self.get_base_kernel(NodeType.SoftMax, [lhs, scalar, rhs], [o], 1, name='softmax_fused')
        softmax_kn.set_core_id([i for i in range(L2.CORE_NUM)])
        self.set_barrier(softmax_kn, sb, wb)
        job._fn(softmax_kn)
