import numpy as np
from AGOPS.operator_compiler.task.tensor.attention.helper.barrier_alloc import BarrierManager
from AGOPS.operator_compiler.task.tensor.attention.schedule.kernel_pool import KernelPool
from AGOPS.operator_compiler.task.tensor.attention.helper import KernelAdapter, SplitMode, BarrierPool
from AGOPS.operator_compiler.task.tensor.attention.schedule.memory import Tiling
from AGOPS.operator_compiler.task.tensor.attention.schedule.buffer_allocator import BaseTensorGenerator
from AGOPS.utility import Var, SHJob, SHType, NodeType, L2, Weight


class MHAScheduler(object):

    def __init__(self, i_list, sbarrier, wbarrier, attrs, round_times) -> None:
        self.ka = KernelAdapter(i_list)
        self.kp = KernelPool(None)
        self.sbarrier = sbarrier
        self.wbarrier = wbarrier
        self.attrs = attrs
        self.round_times = round_times

    def load_lut(self, tensor_gens, job):
        ld_lut_tens = tensor_gens.gen_ld_lut_tens()
        ld_lut_kn = self.kp.gen_kernel('RDMA', ld_lut_tens, name='load_muls_lut')
        self.kp.set_kn_attrs(ld_lut_kn, {"rdma_mode": "broadcast"})
        self.kp.set_barrier(ld_lut_kn, [], [])
        job._fn(ld_lut_kn)

    def gen_load_q_kn(self, tensor_gens, loc_map, norm_or_remain, need_tiling, barriers, batch=None):
        load_q_tens = tensor_gens.gen_load_q_tens(loc_map['Q_addr'], norm_or_remain, need_tiling, batch)
        load_q_kn = self.kp.gen_kernel('RDMA', load_q_tens, name='load_q')
        self.kp.set_barrier(load_q_kn, barriers[0], barriers[1])
        return load_q_kn

    def gen_mv_feature_kn(self, tensor_gens, loc_map, norm_or_remain, barriers):
        dlt_q_tens = tensor_gens.gen_mv_q_tens(loc_map, norm_or_remain)
        dlt_q_kn = self.kp.gen_kernel('DLT', dlt_q_tens, name='dlt_feature')
        self.kp.set_barrier(dlt_q_kn, barriers[0], barriers[1], barriers[2], barriers[3], addr_id=0)
        return dlt_q_kn

    def gen_noc_q_kn(self, tensor_gens, loc_map, norm_or_remain, barriers, round_id):
        noc_q_tens = tensor_gens.gen_noc_q_kn(loc_map, norm_or_remain, round_id)
        noc_q_kn = self.kp.gen_kernel('WDMA', noc_q_tens, name='noc_q')
        self.kp.set_barrier(noc_q_kn, barriers[0], barriers[1], barriers[2], barriers[3], addr_id=13)
        return noc_q_kn

    def gen_noc_attn_o_kn(self, tensor_gens, loc_map, norm_or_remain, barriers, round_ix):
        noc_attn_o_tens = tensor_gens.noc_out_tens(loc_map, norm_or_remain, round_ix)
        noc_attn_o_kn = self.kp.gen_kernel('WDMA', noc_attn_o_tens, name='noc_attn_o')
        self.kp.set_barrier(noc_attn_o_kn, barriers[0], barriers[1], barriers[2], barriers[3], addr_id=13)
        return noc_attn_o_kn

    def gen_load_idx_kn(self, tensor_gens, pos, kv_idx, past_kv_len, barriers):
        ld_k_idx_tens = tensor_gens.gen_ld_kv_idx(pos, kv_idx, past_kv_len)
        load_kv_idx_kn = self.kp.gen_kernel('RDMA', ld_k_idx_tens, name='load_idx')
        self.kp.set_kn_attrs(load_kv_idx_kn, self.ka.gen_fill_param_attrs())
        self.kp.set_barrier(load_kv_idx_kn, barriers[0], barriers[1])
        return load_kv_idx_kn

    def gen_load_k_kn(self, tensor_gens, loc_map, norm_or_remain, need_tiling, barriers, past_kv_len=None, need_idx=True):
        load_k_tens = tensor_gens.gen_load_k_tens(loc_map['K_addr'], norm_or_remain, need_tiling, past_kv_len, need_idx=need_idx)
        if need_idx:
            load_k_tens[0].addr_generator = None
        load_k_kn = self.kp.gen_kernel('RDMA', load_k_tens, name='load_k')
        self.kp.set_barrier(load_k_kn, barriers[0], barriers[1])
        if need_idx:
            self.kp.set_kn_attrs(load_k_kn, self.ka.gen_gather_attrs())
            self.kp.update_kernel_attribute(load_k_kn, self.ka.gen_kv_cache_attrs(self.attrs, 1))
        return load_k_kn

    def gen_mm1_kn(self, tensor_gens, loc_map, norm_or_remains, barriers, past_kv_len=None):
        mm1_tens = tensor_gens.gen_mm1_kn(loc_map, norm_or_remains, past_kv_len)
        mm1_kn = self.kp.gen_kernel('Gemm', mm1_tens, name='mm1')
        self.kp.set_kn_attrs(mm1_kn, self.ka.gen_matmul_1_attrs(False, False))
        self.kp.set_barrier(mm1_kn, barriers[0], barriers[1], barriers[2], barriers[3], addr_id=9)
        return mm1_kn

    def gen_noc_score_kn(self, tensor_gens, loc_map, norm_or_remains, pp, barriers, past_kv_len=None, core_id=0):
        noc_add_tens = tensor_gens.gen_noc_score_tens(loc_map, norm_or_remains, pp, past_kv_len, core_id)
        noc_score_kn = self.kp.gen_kernel('WDMA', noc_add_tens, name='noc_score')
        self.kp.set_barrier(noc_score_kn, barriers[0], barriers[1], barriers[2], barriers[3], addr_id=8)
        self.ka.set_addr_id(noc_score_kn, 8)
        return noc_score_kn

    def gen_noc_add_kn(self, tensor_gens, loc_map, norm_or_remains, pp, barriers, past_kv_len=None):
        noc_add_tens = tensor_gens.gen_noc_add_tens(loc_map, norm_or_remains, pp, past_kv_len)
        noc_add_kn = self.kp.gen_kernel('Add', noc_add_tens, name='noc_add')
        self.kp.set_barrier(noc_add_kn, barriers[0], barriers[1], barriers[2], barriers[3], addr_id=9)
        return noc_add_kn

    def gen_load_mask_kn(self, tensor_gens, loc_map, norm_or_remain, need_tiling, barriers):
        load_mask_tens = tensor_gens.gen_load_mask_tens(loc_map['mask_addr'], norm_or_remain, need_tiling, False)
        load_mask_kn = self.kp.gen_kernel('RDMA', load_mask_tens, name='load_mask')
        self.kp.set_barrier(load_mask_kn, barriers[0], barriers[1])
        return load_mask_kn

    def gen_softmax_kn(self, tensor_gens, loc_map, norm_or_remain, barriers, dynamic_len=None):
        softmax_tens = tensor_gens.gen_softmax_kn(loc_map, norm_or_remain, dynamic_len=dynamic_len)
        softmax_kn = self.kp.gen_kernel('SoftMax', softmax_tens, name='softmax')
        self.kp.set_barrier(softmax_kn, barriers[0], barriers[1])
        return softmax_kn

    def gen_mulsadd_kn(self, tensor_gens, loc_map, norm_or_remain, barriers, dynamic_len=None, core_id=None):
        mulsadd_tens = tensor_gens.gen_mulsadd_tens(loc_map, norm_or_remain, dynamic_len=dynamic_len)
        mulsadd_kn = self.kp.gen_kernel('MulsAdd', mulsadd_tens, name='mulsadd')
        if core_id != None:
            mulsadd_kn.set_core_id([core_id])
        self.kp.set_barrier(mulsadd_kn, barriers[0], barriers[1])
        return mulsadd_kn

    def gen_reducemax_kn(self, tensor_gens, loc_map, iter, barriers, dynamic_len=None, core_id=None):
        reducemax_tens = tensor_gens.gen_reducemax_tens(loc_map, iter, dynamic_len)
        reducemax_kn = self.kp.gen_kernel('ReduceMax', reducemax_tens, name='reducemax')
        if core_id != None:
            reducemax_kn.set_core_id([core_id])
        self.kp.set_kn_attrs(reducemax_kn, self.ka.gen_softmax_attrs(False))
        self.kp.set_barrier(reducemax_kn, barriers[0], barriers[1])
        return reducemax_kn

    def gen_p1_kn(self, tensor_gens, loc_map, iter, barriers, dynamic_len=None, core_id=None):
        p1_tens = tensor_gens.gen_p1_tens(loc_map, iter, dynamic_len)
        p1_kn = self.kp.gen_kernel('p1', p1_tens, name='p1')
        if core_id != None:
            p1_kn.set_core_id([core_id])
        self.kp.set_barrier(p1_kn, barriers[0], barriers[1])
        return p1_kn

    def gen_mul_kn(self, tensor_gens, loc_map, iter, norm_or_remain, barriers, dynamic_len=None, core_id=None):
        mul_tens = tensor_gens.gen_mul_tens(loc_map, iter, norm_or_remain, dynamic_len)
        mul_kn = self.kp.gen_kernel('Mul', mul_tens, name='mul')
        if core_id != None:
            mul_kn.set_core_id([core_id])
        self.kp.set_kn_attrs(mul_kn, self.ka.gen_softmax_attrs(False))
        self.kp.set_barrier(mul_kn, barriers[0], barriers[1])
        return mul_kn

    def gen_load_v_kn(self, tensor_gens, loc_map, norm_or_remain, need_tiling, barriers, past_kv_len=None, need_idx=True):
        load_v_tens = tensor_gens.gen_load_v_tens(loc_map['V_addr'], norm_or_remain, need_tiling, past_kv_len, need_idx=need_idx)
        if need_idx:
            load_v_tens[0].addr_generator = None
        load_v_kn = self.kp.gen_kernel('RDMA', load_v_tens, name='load_v')
        self.kp.set_barrier(load_v_kn, barriers[0], barriers[1])
        if need_idx:
            self.kp.set_kn_attrs(load_v_kn, self.ka.gen_gather_attrs())
            self.kp.update_kernel_attribute(load_v_kn, self.ka.gen_kv_cache_attrs(self.attrs, 2))
        return load_v_kn

    def gen_mm2_kn(self, tensor_gens, loc_map, norm_or_remains, barriers, past_kv_len=None, batch=None, core_id=None):
        mm2_tens = tensor_gens.gen_mm2_kn(loc_map, norm_or_remains, past_kv_len, batch)
        mm2_kn = self.kp.gen_kernel('Gemm', mm2_tens, name='mm2')
        if core_id != None:
            mm2_kn.set_core_id([core_id])
        self.kp.set_kn_attrs(mm2_kn, self.ka.gen_matmul_2_attrs(True))
        self.kp.set_barrier(mm2_kn, barriers[0], barriers[1])
        return mm2_kn

    def gen_store_kn(self, tensor_gens, loc_map, norm_or_remain, need_tiling, barriers, batch=None):
        store_tens = tensor_gens.gen_store_tens(loc_map['store_i_addr'], norm_or_remain, need_tiling, batch)
        store_kn = self.kp.gen_kernel('WDMA', store_tens, name='store')
        self.kp.set_barrier(store_kn, barriers[0], barriers[1])
        return store_kn

    def forward(self, tensor_gens, sch_info, var_limit, is_static):
        ...


class PrefillMHAScheduler(MHAScheduler):

    def __init__(self, i_list, sbarrier, wbarrier, attrs, round_times, k_idx=None, v_idx=None) -> None:
        super().__init__(i_list, sbarrier, wbarrier, attrs, round_times)
        self.k_idx = k_idx
        self.v_idx = v_idx

    def forward(self, tensor_gens, sch_info, var_limit, is_static):
        ...


class PrefillFMHAScheduler(PrefillMHAScheduler):

    def __init__(self, i_list, sbarrier, wbarrier, attrs, round_times, k_idx, v_idx) -> None:
        super().__init__(i_list, sbarrier, wbarrier, attrs, round_times, k_idx, v_idx)

    def tiny_forward(self, tensor_gens, var_limit, l2_buffer):
        bm = BarrierManager()
        job = SHJob()
        i = Var('i', dtype=SHType.int32)
        M = tensor_gens.rc.var_list[0]
        M_64 = tensor_gens.rc.var_list[2]
        k_pie = tensor_gens.i_list[0].shape[-3]
        with job._for(i, 0, i < M // 16, 1):
            load_q_tens = tensor_gens.gen_load_q_tens(l2_buffer['Q_addr'], True, False)
            load_q_tens[0].addr = load_q_tens[0].addr + i * 16 * 16 * 2
            load_q_tens[0].strides = [[16 * 16 * 2 // 128, k_pie, 1, 1], [1, M * 16 * 2 // 128, 0, 0]]
            load_q_kn = self.kp.gen_kernel('RDMA', load_q_tens, name='load_q')
            self.kp.set_barrier(load_q_kn, bm.gen_sb(), bm.gen_wb(times=-1))
            job._fn(load_q_kn)

            load_k_tens = tensor_gens.gen_load_k_tens(l2_buffer['K_addr'], True, False)
            load_k_kn = self.kp.gen_kernel('RDMA', load_k_tens, name='load_k')
            self.kp.set_barrier(load_k_kn, bm.gen_sb(), bm.gen_wb(times=-1))
            job._fn(load_k_kn)

            mm1_tens = tensor_gens.gen_mm1_tens(l2_buffer, [True, True], False, o_dtype=tensor_gens.o_list[0].dtype)
            mm10_kn = self.kp.gen_kernel(NodeType.Gemm, mm1_tens[0], name='matmul10')
            self.kp.set_barrier(mm10_kn, [], bm.gen_wb(times=2))
            job._fn(mm10_kn)

            mm11_kn = self.kp.gen_kernel(NodeType.Gemm, mm1_tens[1], name='matmul11')
            self.kp.set_barrier(mm11_kn, bm.gen_sb(), [])
            job._fn(mm11_kn)

            mask_tens = tensor_gens.gen_load_mask_tens(l2_buffer['mask_addr'], True, False, True)
            mask_tens[0].addr = mask_tens[0].addr + i * 16 * M_64 * 2
            mask_tens[0].shape = (mask_tens[0].shape[0], 16, mask_tens[0].shape[-1])
            mask_tens[0].size = mask_tens[0].shape[0] * 16 * mask_tens[0].shape[-1] * 2
            mask_tens[0].strides = [[16 * M_64 * 2 // 128, 2, 1, 1], [1, M * M_64 * 2 // 128, 0, 0]]
            mask_tens[1].shape = (mask_tens[0].shape[0], 16, mask_tens[0].shape[-1])
            mask_tens[1].strides = [[4, 4, 2, 1], [1, 2048, 4, 0]]
            mask_tens[1].size = mask_tens[1].shape[0] * 16 * mask_tens[1].shape[-1] * 2
            load_mask_kn = self.kp.gen_kernel('RDMA', mask_tens, name='load_mask')
            self.kp.set_barrier(load_mask_kn, bm.gen_sb(), bm.gen_wb(times=-1))
            job._fn(load_mask_kn)

            softmax_tens = tensor_gens.gen_softmax_tens(l2_buffer, tensor_gens.i_list[0].dtype, [True, True], scalar=1.0, dirt_mask=True)
            
            softmax_tens[0][2].strides = [[1, 4, 1, 1], [1, 4, 0, 0]]
            softmax0_kn = self.kp.gen_kernel(NodeType.SoftMax, softmax_tens[0], name='softmax_fused')
            self.kp.set_barrier(softmax0_kn, [], bm.gen_wb(times=2))
            job._fn(softmax0_kn)

            softmax_tens[1][2].addr = softmax_tens[1][2].addr + 4 * M_64 * 2
            softmax1_kn = self.kp.gen_kernel(NodeType.SoftMax, softmax_tens[1], name='softmax_fused')
            self.kp.set_barrier(softmax1_kn, bm.gen_sb(), [])
            job._fn(softmax1_kn)
  
            load_v_tens = tensor_gens.gen_load_v_tens(l2_buffer['V_addr'])
            load_v_kn = self.kp.gen_kernel('RDMA', load_v_tens, name='load_v')
            self.kp.set_barrier(load_v_kn, bm.gen_sb(), bm.gen_wb(times=-1))
            job._fn(load_v_kn)

            matmul2_tens = tensor_gens.gen_mm2_tens(l2_buffer, [True, True])
            matmul20_kn = self.kp.gen_kernel(NodeType.Gemm, matmul2_tens[0], name='matmul2')
            self.kp.set_barrier(matmul20_kn, [], bm.gen_wb(times=2))
            self.kp.set_kn_attrs(matmul20_kn, self.ka.gen_matmul_2_attrs())
            job._fn(matmul20_kn)

            matmul21_kn = self.kp.gen_kernel(NodeType.Gemm, matmul2_tens[1], name='matmul2')
            self.kp.set_barrier(matmul21_kn, bm.gen_sb(), [])
            self.kp.set_kn_attrs(matmul21_kn, self.ka.gen_matmul_2_attrs())
            job._fn(matmul21_kn)

            store_tens = tensor_gens.gen_store_tens(l2_buffer['store_i_addr'], True)
            store_tens[1].addr = store_tens[1].addr + i * 16 * 16 * 2
            store_tens[1].strides = [[16 * 16 * 2 // 128, k_pie, 1, 1], [1, M * 16 * 2 // 128, 0, 0]]
            store_kn = self.kp.gen_kernel('WDMA', store_tens, name='store')
            self.kp.set_barrier(store_kn, bm.gen_sb(), bm.gen_wb(times=1))
            job._fn(store_kn)

            job.scalar_wait(False, bm.gen_wb(times=1))
        return job

    def gen_mm1_kn(self, tensor_gens, loc_map, norm_or_remains, barriers, past_kv_len=None):
        mm1_tens = tensor_gens.gen_mm1_kn(loc_map, norm_or_remains, past_kv_len)
        mm1_tens[0].shape = (tensor_gens.rc.head_dim // tensor_gens.rc.c16, mm1_tens[0].shape[1], 16)
        mm1_tens[1].shape = (mm1_tens[1].shape[0], tensor_gens.rc.head_dim // tensor_gens.rc.c16, 16, 16)
        mm1_kn = self.kp.gen_kernel('Gemm', mm1_tens, name='mm1')
        self.kp.set_kn_attrs(mm1_kn, self.ka.gen_matmul_1_attrs(False, False))
        self.kp.set_barrier(mm1_kn, barriers[0], barriers[1])
        return mm1_kn

    def gen_mm2_kn(self, tensor_gens: BaseTensorGenerator, loc_map, norm_or_remains, barriers, past_kv_len=None, batch=None, core_id=None):
        mm2_tens = tensor_gens.gen_mm2_kn(loc_map, norm_or_remains, past_kv_len, batch)
        mm2_tens[1].shape = (tensor_gens.rc.head_dim // 16, mm2_tens[1].shape[1], mm2_tens[1].shape[2], mm2_tens[1].shape[3])
        mm2_tens[2].shape = (tensor_gens.rc.head_dim // 16, mm2_tens[2].shape[1], mm2_tens[2].shape[2])
        mm2_kn = self.kp.gen_kernel('Gemm', mm2_tens, name='mm2')
        if core_id != None:
            mm2_kn.set_core_id([core_id])
        self.kp.set_kn_attrs(mm2_kn, self.ka.gen_matmul_2_attrs(True))
        self.kp.set_barrier(mm2_kn, barriers[0], barriers[1])
        return mm2_kn

    def gen_load_k_kn(self, tensor_gens, loc_map, norm_or_remain, need_tiling, barriers, past_kv_len=None, head_no=1):
        load_k_tens = tensor_gens.gen_load_k_tens(loc_map['K_addr'], norm_or_remain, need_tiling, past_kv_len)
        load_k_tens[0].addr = head_no * tensor_gens.rc.head_dim * 16 * tensor_gens.i_list[1].ele_bytes
        load_k_kn = self.kp.gen_kernel('RDMA', load_k_tens, name='load_k')
        self.kp.set_kn_attrs(load_k_kn, self.ka.gen_gather_attrs())
        self.kp.set_barrier(load_k_kn, barriers[0], barriers[1])
        self.kp.update_kernel_attribute(load_k_kn, self.ka.gen_kv_cache_attrs(self.attrs, 1))
        return load_k_kn

    def gen_load_v_kn(self, tensor_gens, loc_map, norm_or_remain, need_tiling, barriers, past_kv_len=None, head_no=1):
        load_v_tens = tensor_gens.gen_load_v_tens(loc_map['V_addr'], norm_or_remain, need_tiling, past_kv_len)
        load_v_tens[0].addr = head_no * tensor_gens.rc.head_dim * 16 * tensor_gens.i_list[2].ele_bytes
        load_v_kn = self.kp.gen_kernel('RDMA', load_v_tens, name='load_v')
        self.kp.set_kn_attrs(load_v_kn, self.ka.gen_gather_attrs())
        self.kp.set_barrier(load_v_kn, barriers[0], barriers[1])
        self.kp.update_kernel_attribute(load_v_kn, self.ka.gen_kv_cache_attrs(self.attrs, 2))
        return load_v_kn

    def large_forward(self, tensor_gens, loc_map):
        job = SHJob()
        job.set_addr_generator(tensor_gens.gen_addr_gens(0))
        job.set_addr_generator(tensor_gens.gen_addr_gens(3))
        job.set_addr_generator(tensor_gens.gen_addr_gens(-1))
        q_loop = Var('q_loop', dtype=SHType.int32)
        job.scalar_set([13])
        bp = BarrierPool(13, 13)
        head_no = Var('head_no', dtype=SHType.int32)
        with job._for(head_no, 0, head_no < int(tensor_gens.rc.heads[0]), 1):

            def _forward(norm_or_remain):
                job._fn(self.gen_load_q_kn(tensor_gens, loc_map, norm_or_remain, True, [[], [13]]))
                job._fn(self.gen_load_idx_kn(tensor_gens, 4, self.k_idx, tensor_gens.rc.normal_vars[1] // 16, [bp.set_barriers('ld_k_idx'), []]))
                job._fn(
                    self.gen_load_k_kn(tensor_gens, loc_map, True, True,
                                       [bp.set_barriers('ld_k'), bp.wait_barriers(['ld_k_idx'])], head_no=head_no))
                job._fn(self.gen_mm1_kn(tensor_gens, loc_map, [1 - norm_or_remain, 0], [bp.set_barriers('mm1'), bp.wait_barriers(['ld_k'])]))

                job._fn(self.gen_load_mask_kn(tensor_gens, loc_map, norm_or_remain, True, [bp.set_barriers('ld_mask'), []]))
                job._fn(self.gen_softmax_kn(tensor_gens, loc_map, norm_or_remain, [bp.set_barriers('sm'), bp.wait_barriers(['ld_mask', 'mm1'])]))

                job._fn(self.gen_load_idx_kn(tensor_gens, 5, self.v_idx, tensor_gens.rc.normal_vars[1] // 16, [bp.set_barriers('ld_v_idx'), []]))
                job._fn(
                    self.gen_load_v_kn(tensor_gens, loc_map, True, True,
                                       [bp.set_barriers('ld_v'), bp.wait_barriers(['ld_v_idx'])], head_no=head_no))
                job._fn(self.gen_mm2_kn(tensor_gens, loc_map, [norm_or_remain, True], [bp.set_barriers('mm2'), bp.wait_barriers(['ld_v', 'sm'])]))
                job._fn(self.gen_store_kn(tensor_gens, loc_map, norm_or_remain, True, [bp.set_barriers('store'), bp.wait_barriers(['mm2'])]))

                job.scalar_wait(False, bp.wait_barriers(['store']))
                job.scalar_set([13])

            with job._for(q_loop, 0, q_loop < tensor_gens.rc.loop_times_list[0], 1):
                _forward(True)

            with job._if(tensor_gens.rc.remain_vars[0] != 0):
                _forward(False)
        job.scalar_wait(False, [13])
        return job

    def huge_forward(self, tensor_gens, loc_map):
        job = SHJob()
        job.set_addr_generator(tensor_gens.gen_addr_gens(0))
        job.set_addr_generator(tensor_gens.gen_addr_gens(3))
        job.set_addr_generator(tensor_gens.gen_addr_gens(-1))
        q_loop = Var('q_loop', dtype=SHType.int32)
        job.scalar_set([13])
        bp = BarrierPool(13, 13)
        pp_iter = Var('pp_iter', dtype=SHType.int32)
        head_no = Var('head_no', dtype=SHType.int32)
        with job._for(head_no, 0, head_no < int(tensor_gens.rc.heads[0]), 1):

            def _forward(norm_or_remain):
                job._fn(self.gen_load_q_kn(tensor_gens, loc_map, norm_or_remain, True, [[], [13]]))
                job._fn(self.gen_load_idx_kn(tensor_gens, 4, self.k_idx, tensor_gens.rc.normal_vars[1] // 16, [bp.set_barriers('ld_k_idx'), []]))
                job._fn(
                    self.gen_load_k_kn(tensor_gens, loc_map, True, True,
                                       [bp.set_barriers('ld_k'), bp.wait_barriers(['ld_k_idx'])], head_no=head_no))
                job._fn(self.gen_mm1_kn(
                    tensor_gens,
                    loc_map,
                    [1 - norm_or_remain, 0],
                    [bp.set_barriers('mm1'), bp.wait_barriers(['ld_k'])],
                ))

                job._fn(self.gen_load_mask_kn(tensor_gens, loc_map, norm_or_remain, True, [bp.set_barriers('ld_mask'), bp.wait_barriers(['mm1'])]))
                job._fn(self.gen_mulsadd_kn(tensor_gens, loc_map, norm_or_remain, [bp.set_barriers('mulsadd'), bp.wait_barriers(['ld_mask'])]))
                job.scalar_wait(False, bp.wait_barriers(['mulsadd']))
                job.scalar_set([14])
                loop_times = (tensor_gens.rc.normal_vars[0] // L2.CORE_NUM) if norm_or_remain else (tensor_gens.rc.remain_vars[0] // L2.CORE_NUM)
                with job._for(pp_iter, 0, pp_iter < loop_times, 1):
                    job._fn(self.gen_reducemax_kn(tensor_gens, loc_map, pp_iter, [[], [14]]))
                    job._fn(self.gen_p1_kn(tensor_gens, loc_map, pp_iter, [[], []]))
                    job._fn(self.gen_mul_kn(tensor_gens, loc_map, pp_iter, norm_or_remain, [[14], []]))

                job.scalar_wait(False, [14])
                job.scalar_set(bp.set_barriers('sync'))
                job._fn(self.gen_load_idx_kn(tensor_gens, 5, self.v_idx, tensor_gens.rc.normal_vars[1] // 16, [bp.set_barriers('ld_v_idx'), []]))
                job._fn(
                    self.gen_load_v_kn(tensor_gens,
                                       loc_map,
                                       True,
                                       True, [bp.set_barriers('ld_v'), bp.wait_barriers(['ld_v_idx', 'sync'])],
                                       head_no=head_no))
                job._fn(self.gen_mm2_kn(tensor_gens, loc_map, [norm_or_remain, True], [bp.set_barriers('mm2'), bp.wait_barriers(['ld_v'])]))
                job._fn(self.gen_store_kn(tensor_gens, loc_map, norm_or_remain, True, [bp.set_barriers('store'), bp.wait_barriers(['mm2'])]))

                job.scalar_wait(False, bp.wait_barriers(['store']))
                job.scalar_set([13])

            with job._for(q_loop, 0, q_loop < tensor_gens.rc.loop_times_list[0], 1):
                _forward(True)

            with job._if(tensor_gens.rc.remain_vars[0] != 0):
                _forward(False)
        job.scalar_wait(False, [13])
        return job

    def forward(self, tensor_gens, sch_info, var_limit, is_static):
        if sch_info.gen_tiling_mode() == Tiling.TINY:
            return self.tiny_forward(tensor_gens, var_limit, sch_info.l2_attr['l2_alloc'])
        elif sch_info.gen_tiling_mode() == Tiling.LARGE:
            return self.large_forward(tensor_gens, sch_info.l2_attr['l2_alloc'])
        elif sch_info.gen_tiling_mode() == Tiling.HUGE:
            return self.huge_forward(tensor_gens, sch_info.l2_attr['l2_alloc'])


class PrefillGQAScheduler(PrefillMHAScheduler):

    def __init__(self, i_list, sbarrier, wbarrier, attrs, round_times, k_idx, v_idx) -> None:
        super().__init__(i_list, sbarrier, wbarrier, attrs, round_times, k_idx, v_idx)


class PrefillGQAMultiScheduler(PrefillGQAScheduler):

    def __init__(self, i_list, sbarrier, wbarrier, attrs, round_times, k_idx, v_idx) -> None:
        super().__init__(i_list, sbarrier, wbarrier, attrs, round_times, k_idx, v_idx)

    def tiny_forward(self, tensor_gens, var_limit, l2_buffer):
        job = SHJob()
        bm = BarrierManager()
        head_no = Var('head_no', dtype=SHType.int32)
        with job._if(tensor_gens.rc.var_list[0] <= var_limit):
            ld_k_idx_tens = tensor_gens.gen_ld_kv_idx(4, self.k_idx, tensor_gens.rc.var_list[1] // 16)
            load_k_idx_kn = self.kp.gen_kernel('RDMA', ld_k_idx_tens, name='load_k_idx')
            self.kp.set_kn_attrs(load_k_idx_kn, self.ka.gen_fill_param_attrs())
            self.kp.set_barrier(load_k_idx_kn, bm.gen_sb(), bm.gen_wb(times=-1))
            job._fn(load_k_idx_kn)

            load_k_tens = tensor_gens.gen_load_k_tens(l2_buffer['K_addr'], True, False)
            load_k_kn = self.kp.gen_kernel('RDMA', load_k_tens, name='load_k')
            self.kp.set_kn_attrs(load_k_kn, self.ka.gen_gather_attrs())
            self.kp.set_barrier(load_k_kn, bm.gen_sb(), bm.gen_wb(times=1))
            self.kp.update_kernel_attribute(load_k_kn, self.ka.gen_kv_cache_attrs(self.attrs, 1))
            job._fn(load_k_kn)

            load_q_tens = tensor_gens.gen_load_q_tens(l2_buffer['Q_addr'], True, False)
            load_q_tens[0].addr = load_q_tens[0].addr + head_no * tensor_gens.rc.head_dim * tensor_gens.rc.var_list[0] * 2
            load_q_kn = self.kp.gen_kernel('RDMA', load_q_tens, name='load_q')
            self.kp.set_barrier(load_q_kn, bm.gen_sb(), bm.gen_wb(times=-1))
            job._fn(load_q_kn)

            mm1_tens = tensor_gens.gen_mm1_tens(l2_buffer, [True, True], False)
            mm1_kn = self.kp.gen_kernel(NodeType.Gemm, mm1_tens[0], name='matmul1')
            self.kp.set_barrier(mm1_kn, bm.gen_sb(), bm.gen_wb(times=2))
            job._fn(mm1_kn)

            mask_tens = tensor_gens.gen_load_mask_tens(l2_buffer['mask_addr'], True, False, False)
            load_mask_kn = self.kp.gen_kernel('RDMA', mask_tens, name='load_mask')
            self.kp.set_barrier(load_mask_kn, bm.gen_sb(), bm.gen_wb(times=-1))
            job._fn(load_mask_kn)

            softmax_tens = tensor_gens.gen_softmax_tens(l2_buffer,
                                                        SHType.fp32, [True, True],
                                                        scalar=1 / np.sqrt(tensor_gens.rc.head_dim),
                                                        dirt_mask=True)

            softmax_kn = self.kp.gen_kernel(NodeType.SoftMax, softmax_tens[0], name='softmax_fused')
            self.kp.set_barrier(softmax_kn, bm.gen_sb(), bm.gen_wb(times=2))
            job._fn(softmax_kn)

            ld_v_idx_tens = tensor_gens.gen_ld_kv_idx(5, self.v_idx, tensor_gens.rc.var_list[1] // 16)
            load_v_idx_kn = self.kp.gen_kernel('RDMA', ld_v_idx_tens, name='load_v_idx')
            self.kp.set_kn_attrs(load_v_idx_kn, self.ka.gen_fill_param_attrs())
            self.kp.set_barrier(load_v_idx_kn, bm.gen_sb(), bm.gen_wb(times=-1))
            job._fn(load_v_idx_kn)

            load_v_tens = tensor_gens.gen_load_v_tens(l2_buffer['V_addr'], True, False)
            load_v_kn = self.kp.gen_kernel('RDMA', load_v_tens, name='load_v')
            self.kp.set_kn_attrs(load_v_kn, self.ka.gen_gather_attrs())
            self.kp.set_barrier(load_v_kn, bm.gen_sb(), bm.gen_wb(sbarrier_idx=-2))
            self.kp.update_kernel_attribute(load_v_kn, self.ka.gen_kv_cache_attrs(self.attrs, 2))
            job._fn(load_v_kn)

            matmul2_tens = tensor_gens.gen_mm2_tens(l2_buffer, [True, True])
            matmul2_kn = self.kp.gen_kernel(NodeType.Gemm, matmul2_tens[0], name='matmul2')
            self.kp.set_barrier(matmul2_kn, bm.gen_sb(), bm.gen_wb(times=2))
            self.kp.set_kn_attrs(matmul2_kn, self.ka.gen_matmul_2_attrs())
            job._fn(matmul2_kn)

            store_tens = tensor_gens.gen_store_tens(l2_buffer['store_i_addr'], True)
            store_tens[-1].addr = store_tens[-1].addr + head_no * tensor_gens.rc.head_dim * tensor_gens.rc.var_list[0] * 2
            store_kn = self.kp.gen_kernel('WDMA', store_tens, name='store')
            self.kp.set_barrier(store_kn, bm.gen_sb(), bm.gen_wb(times=1))
            job._fn(store_kn)

            job.scalar_wait(False, bm.gen_wb(times=1))
        return job

    def forward(self, tensor_gens, sch_info, var_limit, is_static):
        if sch_info.gen_tiling_mode() == Tiling.TINY:
            return self.tiny_forward(tensor_gens, var_limit, sch_info.l2_attr['l2_alloc'])


class PrefillGQARoundScheduler(PrefillGQAScheduler):

    def __init__(self, i_list, sbarrier, wbarrier, attrs, round_times, k_idx=None, v_idx=None) -> None:
        super().__init__(i_list, sbarrier, wbarrier, attrs, round_times, k_idx, v_idx)
        self.is_need_idx = False if 'no_kv_cache' in self.attrs and self.attrs['no_kv_cache'] == True else True

    def gen_mm1_kn(self, tensor_gens, loc_map, norm_or_remains, pp, barriers, past_len=None):
        mm1_tens = tensor_gens.gen_mm1_kn(loc_map, norm_or_remains, past_len, pp)
        mm1_kn = self.kp.gen_kernel('Gemm', mm1_tens, name='mm1')
        self.kp.set_kn_attrs(mm1_kn, self.ka.gen_matmul_1_attrs(False, False))
        self.kp.set_barrier(mm1_kn, barriers[0], barriers[1], barriers[2], barriers[3], addr_id=9)
        return mm1_kn

    def gen_noc_k_kn(self, tensor_gens, loc_map, norm_or_remain, pp, barriers, past_len=None):
        noc_k_tens = tensor_gens.gen_noc_k_tens(loc_map, norm_or_remain, pp, past_len)
        noc_k_kn = self.kp.gen_kernel('WDMA', noc_k_tens, name='noc_k')
        self.kp.set_barrier(noc_k_kn, barriers[0], barriers[1], barriers[2], barriers[3], addr_id=8)
        self.ka.set_addr_id(noc_k_kn, 8)
        return noc_k_kn

    def gen_noc_v_kn(self, tensor_gens, loc_map, norm_or_remain, pp, barriers, past_len=None):
        noc_v_tens = tensor_gens.gen_noc_k_tens(loc_map, norm_or_remain, pp, past_len)
        noc_v_kn = self.kp.gen_kernel('WDMA', noc_v_tens, name='noc_v')
        self.kp.set_barrier(noc_v_kn, barriers[0], barriers[1], barriers[2], barriers[3], addr_id=8)
        self.ka.set_addr_id(noc_v_kn, 8)
        return noc_v_kn

    def gen_add_score_kn(self, tensor_gens, loc_map, norm_or_remains, pp, barriers, past_len=None):
        add_score_tens = tensor_gens.gen_add_score_kn(loc_map, norm_or_remains, pp, past_len)
        add_score_kn = self.kp.gen_kernel('Add', add_score_tens, name='add')
        self.kp.set_barrier(add_score_kn, barriers[0], barriers[1], barriers[2], barriers[3], addr_id=9)
        return add_score_kn

    def gen_mm2_kn(self, tensor_gens, loc_map, norm_or_remains, pp, barriers, past_kv_len=None):
        mm2_tens = tensor_gens.gen_mm2_kn(loc_map, norm_or_remains, pp, past_kv_len)
        mm2_kn = self.kp.gen_kernel('Gemm', mm2_tens, name='mm2')
        self.kp.set_kn_attrs(mm2_kn, self.ka.gen_matmul_2_attrs(True))
        self.kp.set_barrier(mm2_kn, barriers[0], barriers[1], barriers[2], barriers[3], addr_id=9)
        return mm2_kn

    def tiny_forward(self, tensor_gens, loc_map):
        job = SHJob()
        job.set_addr_generator(tensor_gens.gen_addr_gens(0))
        if not self.is_need_idx:
            job.set_addr_generator(tensor_gens.gen_addr_gens(1))
            job.set_addr_generator(tensor_gens.gen_addr_gens(2))
        job.set_addr_generator(tensor_gens.gen_addr_gens(3))
        job.set_addr_generator(tensor_gens.gen_addr_gens(-1))
        head_no = Var('head_no', dtype=SHType.int32)
        q_loop = Var('q_loop', dtype=SHType.int32)
        job.scalar_set([14])
        kv_len = tensor_gens.rc.var_list[1]

        def _forward(norm_or_remain):
            bp = BarrierPool(14, 14)
            job._fn(self.gen_load_q_kn(tensor_gens, loc_map, norm_or_remain, True, [bp.set_barriers('ld_q'), [14]]))
            if self.is_need_idx:
                job._fn(self.gen_load_idx_kn(tensor_gens, 4, self.k_idx, kv_len // 16, [bp.set_barriers('ld_k_idx'), []]))
            else:
                job.scalar_set(bp.set_barriers('ld_k_idx'))
            job._fn(
                self.gen_load_k_kn(tensor_gens,
                                   loc_map,
                                   True,
                                   True, [bp.set_barriers('ld_k'), bp.wait_barriers(['ld_k_idx'])],
                                   need_idx=self.is_need_idx))
            job._fn(
                self.gen_mm1_kn(tensor_gens, loc_map, [1 - norm_or_remain, 0], 0,
                                [bp.set_barriers('add_score_0'),
                                 bp.wait_barriers(['ld_q', 'ld_k']),
                                 bp.set_barriers('add_score_0', 1, True), []]))

            for r in range(self.round_times):
                job._fn(
                    self.gen_noc_k_kn(tensor_gens, loc_map, True, r, [
                        bp.set_barriers(f'noc_k_{r}'),
                        bp.wait_barriers([f'add_score_{r}']),
                        bp.set_barriers(f'noc_k_{r}', 1, True),
                        bp.wait_barriers([f'add_score_{r}'], True)
                    ]))

                job._fn(
                    self.gen_mm1_kn(tensor_gens, loc_map, [1 - norm_or_remain, 0], r + 1,
                                    [bp.set_barriers(f'mm1_{r}'),
                                     bp.wait_barriers([f'noc_k_{r}']), [],
                                     bp.wait_barriers([f'noc_k_{r}'], True)]))

                job._fn(
                    self.gen_add_score_kn(
                        tensor_gens, loc_map, [norm_or_remain, True], r,
                        [bp.set_barriers(f'add_score_{r + 1}'),
                         bp.wait_barriers([f'mm1_{r}']),
                         bp.set_barriers(f'add_score_{r + 1}', 1, True), []]))
            job.scalar_wait(True, bp.wait_barriers([f'add_score_{self.round_times}'], True))
            job._fn(
                self.gen_load_mask_kn(tensor_gens, loc_map, norm_or_remain, True,
                                      [bp.set_barriers('ld_mask'), bp.wait_barriers([f'add_score_{self.round_times}'])]))
            job._fn(self.gen_softmax_kn(tensor_gens, loc_map, norm_or_remain, [bp.set_barriers('sm'), bp.wait_barriers([f'ld_mask'])]))

            if self.is_need_idx:
                job._fn(self.gen_load_idx_kn(tensor_gens, 5, self.v_idx, kv_len // 16, [bp.set_barriers('v_idx'), []]))
            else:
                job.scalar_set(bp.set_barriers('v_idx'))
            job._fn(
                self.gen_load_v_kn(tensor_gens,
                                   loc_map,
                                   True,
                                   False, [bp.set_barriers('ld_v'), bp.wait_barriers([f'v_idx', 'sm'])],
                                   need_idx=self.is_need_idx))
            job._fn(
                self.gen_mm2_kn(
                    tensor_gens, loc_map, [norm_or_remain, True], 0,
                    [bp.set_barriers('mm2_0'), bp.wait_barriers([f'ld_v']),
                     bp.set_barriers('mm2_0', 1, True), []]))
            for r in range(self.round_times):
                job._fn(
                    self.gen_noc_v_kn(tensor_gens, loc_map, True, r, [
                        bp.set_barriers(f'noc_v_{r}'),
                        bp.wait_barriers([f'mm2_{r}']),
                        bp.set_barriers(f'noc_v_{r}', 1, True),
                        bp.wait_barriers([f'mm2_{r}'], True)
                    ]))

                job._fn(
                    self.gen_mm2_kn(tensor_gens, loc_map, [norm_or_remain, True], r + 1, [
                        bp.set_barriers(f'mm2_{r + 1}'),
                        bp.wait_barriers([f'noc_v_{r}']),
                        bp.set_barriers(f'mm2_{r + 1}', 1, True),
                        bp.wait_barriers([f'noc_v_{r}'], True)
                    ]))

            job._fn(
                self.gen_store_kn(tensor_gens, loc_map, norm_or_remain, True,
                                  [bp.set_barriers('store'), bp.wait_barriers([f'mm2_{self.round_times}'])]))
            job.scalar_wait(False, bp.wait_barriers(['store']))
            job.scalar_wait(True, bp.wait_barriers([f'mm2_{self.round_times}'], True))
            job.scalar_set([14])

        head_no = Var('head_no', dtype=SHType.int32)
        with job._for(head_no, 0, head_no < int(tensor_gens.rc.heads[0]), 1):
            with job._for(q_loop, 0, q_loop < (tensor_gens.rc.loop_times_list[0]), 1):
                _forward(True)

            with job._if(tensor_gens.rc.remain_vars[0] != 0):
                _forward(False)

        job.scalar_wait(False, [14])
        return job

    def forward(self, tensor_gens, sch_info, var_limit, is_static):
        if sch_info.gen_tiling_mode() == Tiling.TINY:
            return self.tiny_forward(tensor_gens, sch_info.l2_attr['l2_alloc'])


class PrefillGQAAllRoundScheduler(PrefillGQARoundScheduler):

    def __init__(self, i_list, sbarrier, wbarrier, attrs, round_times, k_idx, v_idx) -> None:
        super().__init__(i_list, sbarrier, wbarrier, attrs, round_times, k_idx, v_idx)

    def tiny_forward(self, tensor_gens, loc_map):
        job = SHJob()
        bp = BarrierPool(14, 14)
        job.set_addr_generator(tensor_gens.gen_addr_gens(0))
        job.set_addr_generator(tensor_gens.gen_addr_gens(3))
        job.set_addr_generator(tensor_gens.gen_addr_gens(-1))
        q_loop = Var('q_loop', dtype=SHType.int32)
        job.scalar_set([14])
        kv_len = tensor_gens.rc.var_list[1]
        job._group_init(self.round_times[1])
        job._re_group(self.round_times[0])
        with job._for(q_loop, 0, q_loop < (tensor_gens.rc.loop_times_list[0]), 1):

            def _foward(norm_or_remain):
                ld_q_kn = self.gen_load_q_kn(tensor_gens, loc_map, norm_or_remain, True, [[], []])
                self.kp.set_barrier(ld_q_kn, bp.set_barriers('ld_q_0'), [14], bp.set_barriers('ld_q_0', 1, True), [], addr_id=14)
                job._fn(ld_q_kn)

                job.set_scalar_addr_id(14)
                for r in range(self.round_times[0] - 1):
                    job._fn(
                        self.gen_noc_q_kn(tensor_gens, loc_map, norm_or_remain, [
                            bp.set_barriers(f'noc_q_{r}'),
                            bp.wait_barriers([f'ld_q_{r}']),
                            bp.set_barriers(f'noc_q_{r}', 1, True),
                            bp.wait_barriers([f'ld_q_{r}'], True)
                        ], r))
                    job.scalar_wait(False, bp.wait_barriers([f'noc_q_{r}']))
                    job.scalar_wait(True, bp.wait_barriers([f'noc_q_{r}'], True))
                    job.scalar_set(bp.set_barriers(f'ld_q_{r + 1}'))
                    job.scalar_set_inter_barrier(bp.set_barriers(f'ld_q_{r + 1}', 1, True))

                job._fn(
                    self.gen_mv_feature_kn(tensor_gens, loc_map, norm_or_remain, [
                        bp.set_barriers('dlt_q'),
                        bp.wait_barriers([f'ld_q_{self.round_times[0] - 1}']), [],
                        bp.wait_barriers([f'ld_q_{self.round_times[0] - 1}'], True)
                    ]))

                job._fn(self.gen_load_idx_kn(tensor_gens, 4, self.k_idx, kv_len // 16, [bp.set_barriers('ld_k_idx'), []]))
                job._fn(self.gen_load_k_kn(tensor_gens, loc_map, True, True, [bp.set_barriers('ld_k'), bp.wait_barriers(['ld_k_idx', 'dlt_q'])]))
                job._fn(
                    self.gen_mm1_kn(tensor_gens, loc_map, [1 - norm_or_remain, 0], 0,
                                    [bp.set_barriers('add_score_0'),
                                     bp.wait_barriers(['ld_k']),
                                     bp.set_barriers('add_score_0', 1, True), []]))

                for r in range(self.round_times[1] - 1):
                    job._fn(
                        self.gen_noc_k_kn(tensor_gens, loc_map, True, r, [
                            bp.set_barriers(f'noc_k_{r}'),
                            bp.wait_barriers([f'add_score_{r}']),
                            bp.set_barriers(f'noc_k_{r}', 1, True),
                            bp.wait_barriers([f'add_score_{r}'], True)
                        ]))

                    job._fn(
                        self.gen_mm1_kn(tensor_gens, loc_map, [1 - norm_or_remain, 0], r + 1,
                                        [bp.set_barriers(f'mm1_{r}'),
                                         bp.wait_barriers([f'noc_k_{r}']), [],
                                         bp.wait_barriers([f'noc_k_{r}'], True)]))

                    job._fn(
                        self.gen_add_score_kn(tensor_gens, loc_map, [norm_or_remain, True], r, [
                            bp.set_barriers(f'add_score_{r + 1}'),
                            bp.wait_barriers([f'mm1_{r}']),
                            bp.set_barriers(f'add_score_{r + 1}', 1, True), []
                        ]))

                job.scalar_wait(True, bp.wait_barriers([f'add_score_{self.round_times[1] - 1}'], True))
                job._fn(
                    self.gen_load_mask_kn(
                        tensor_gens, loc_map, norm_or_remain, True,
                        [bp.set_barriers('ld_mask'), bp.wait_barriers([f'add_score_{self.round_times[1] - 1}'])]))
                job._fn(self.gen_softmax_kn(tensor_gens, loc_map, norm_or_remain, [bp.set_barriers('sm'), bp.wait_barriers([f'ld_mask'])]))
                job._fn(self.gen_load_idx_kn(tensor_gens, 5, self.v_idx, kv_len // 16, [bp.set_barriers('v_idx'), []]))
                job._fn(self.gen_load_v_kn(tensor_gens, loc_map, True, True, [bp.set_barriers('ld_v'), bp.wait_barriers([f'v_idx', 'sm'])]))
                job._fn(
                    self.gen_mm2_kn(
                        tensor_gens, loc_map, [norm_or_remain, True], 0,
                        [bp.set_barriers('mm2_0'), bp.wait_barriers([f'ld_v']),
                         bp.set_barriers('mm2_0', 1, True), []]))

                for r in range(self.round_times[2] - 1):
                    job._fn(
                        self.gen_noc_v_kn(tensor_gens, loc_map, True, r, [
                            bp.set_barriers(f'noc_v_{r}'),
                            bp.wait_barriers([f'mm2_{r}']),
                            bp.set_barriers(f'noc_v_{r}', 1, True),
                            bp.wait_barriers([f'mm2_{r}'], True)
                        ]))

                    job._fn(
                        self.gen_mm2_kn(tensor_gens, loc_map, [norm_or_remain, True], r + 1, [
                            bp.set_barriers(f'mm2_{r + 1}'),
                            bp.wait_barriers([f'noc_v_{r}']),
                            bp.set_barriers(f'mm2_{r + 1}', 1, True),
                            bp.wait_barriers([f'noc_v_{r}'], True)
                        ]))

                job.scalar_wait(True, bp.wait_barriers([f'mm2_{self.round_times[2] - 1}'], True))
                job.scalar_wait(False, bp.wait_barriers([f'mm2_{self.round_times[2] - 1}']))
                job.set_scalar_addr_id(14)
                job.scalar_set_inter_barrier(bp.set_barriers('sync_0', 1, True))
                job.scalar_set(bp.set_barriers('sync_0'))
                for r in range(self.round_times[0] - 1):
                    job._fn(
                        self.gen_noc_attn_o_kn(tensor_gens, loc_map, norm_or_remain, [
                            bp.set_barriers(f'noc_attn_{r}'),
                            bp.wait_barriers([f'sync_{r}']),
                            bp.set_barriers(f'noc_attn_{r}', 1, True),
                            bp.wait_barriers([f'sync_{r}'], True)
                        ], r))
                    job.scalar_wait(False, bp.wait_barriers([f'noc_attn_{r}']))
                    job.scalar_wait(True, bp.wait_barriers([f'noc_attn_{r}'], True))
                    job.scalar_set(bp.set_barriers(f'sync_{r+1}'))
                    job.scalar_set_inter_barrier(bp.set_barriers(f'sync_{r+1}', 1, True))

                job.scalar_wait(True, bp.wait_barriers([f'sync_{self.round_times[0] - 1}'], True))
                job.scalar_set(bp.set_barriers('force'))
                job._fn(
                    self.gen_store_kn(
                        tensor_gens, loc_map, norm_or_remain, True,
                        [bp.set_barriers('store'), bp.wait_barriers([f'sync_{self.round_times[0] - 1}', 'force'])]))

                job.scalar_wait(False, bp.wait_barriers(['store']))
                job.scalar_set([14])

            _foward(True)
        with job._if(tensor_gens.rc.remain_vars[0] != 0):
            _foward(False)
        job.scalar_wait(False, [14])
        return job

    def forward(self, tensor_gens, sch_info, var_limit, is_static):
        if sch_info.gen_tiling_mode() == Tiling.TINY:
            return self.tiny_forward(tensor_gens, sch_info.l2_attr['l2_alloc'])


class PrefillStandRoundMHAScheduler(PrefillMHAScheduler):

    def __init__(self, i_list, sbarrier, wbarrier, attrs, round_times, k_idx, v_idx) -> None:
        super().__init__(i_list, sbarrier, wbarrier, attrs, round_times, k_idx, v_idx)

    def static_tiny_forward(self, tensor_gens, loc_map):
        bm = BarrierManager(13)
        job = SHJob()
        load_q_tens = tensor_gens.gen_load_q_tens(loc_map['Q_addr'], True, False)
        load_q_kn = self.kp.gen_kernel('RDMA', load_q_tens, name='load_q')
        self.kp.set_barrier(load_q_kn, bm.gen_sb(), bm.gen_wb(times=-1), bm.gen_inter_sb(), addr_id=9)
        self.ka.set_addr_id(load_q_kn, 0)
        job._fn(load_q_kn)

        for i in range(self.round_times):
            noc_q_tens = tensor_gens.gen_noc_q_tens(loc_map, True, i)
            noc_q_kn = self.kp.gen_kernel('WDMA', noc_q_tens, name='noc_q')
            if i == 0:
                self.kp.set_barrier(noc_q_kn, bm.gen_sb(), bm.gen_wb(sbarrier_idx=-2), bm.gen_inter_sb(), bm.gen_inter_wb(sbarrier_idx=-2), addr_id=9)
            else:
                self.kp.set_barrier(noc_q_kn, bm.gen_sb(), [], bm.gen_inter_sb(), bm.gen_inter_wb(times=2), addr_id=9)
            self.ka.set_addr_id(noc_q_kn, 8)
            job._fn(noc_q_kn)
            job.scalar_wait(False, bm.gen_wb(times=1))
            job.scalar_set_inter_barrier(bm.gen_inter_sb())
            if i == self.round_times - 1:
                job.scalar_set(bm.gen_sb())

        mv_q_tens = tensor_gens.gen_mv_q_tens(loc_map, True)
        mv_q_kn = self.kp.gen_kernel('DLT', mv_q_tens, name='mv_q')
        self.kp.set_barrier(mv_q_kn, bm.gen_sb(), bm.gen_wb(sbarrier_idx=-2), bm.gen_inter_sb(times=-1), bm.gen_inter_wb(times=2), addr_id=0)
        job._fn(mv_q_kn)

        if 'page_prefill_enable' in self.attrs and self.attrs['page_prefill_enable'] == True:
            ld_k_idx_tens = tensor_gens.gen_ld_kv_idx(4, self.k_idx, tensor_gens.rc.var_list[1] // 16)
            load_k_idx_kn = self.kp.gen_kernel('RDMA', ld_k_idx_tens, name='load_k_idx')
            self.kp.set_kn_attrs(load_k_idx_kn, self.ka.gen_fill_param_attrs())
            self.kp.set_barrier(load_k_idx_kn, bm.gen_sb(), bm.gen_wb(times=-1))
            job._fn(load_k_idx_kn)

        load_k_tens = tensor_gens.gen_load_k_tens(loc_map['K_addr'], True, False)
        load_k_kn = self.kp.gen_kernel('RDMA', load_k_tens, name='load_k')
        if 'page_prefill_enable' in self.attrs and self.attrs['page_prefill_enable'] == True:
            self.kp.set_kn_attrs(load_k_kn, self.ka.gen_gather_attrs())
            self.kp.set_barrier(load_k_kn, bm.gen_sb(), bm.gen_wb(times=2), bm.gen_inter_sb(), addr_id=9)
        else:
            self.kp.set_barrier(load_k_kn, bm.gen_sb(), bm.gen_wb(times=1), bm.gen_inter_sb(), addr_id=9)
        self.kp.update_kernel_attribute(load_k_kn, self.ka.gen_kv_cache_attrs(self.attrs, 1))
        self.ka.set_addr_id(load_k_kn, 0)
        job._fn(load_k_kn)

        for i in range(self.round_times):
            noc_k_tens = tensor_gens.gen_noc_k_tens(loc_map, True, i)
            noc_k_kn = self.kp.gen_kernel('WDMA', noc_k_tens, name='noc_k')
            if i == 0:
                self.kp.set_barrier(noc_k_kn, bm.gen_sb(), bm.gen_wb(sbarrier_idx=-2), bm.gen_inter_sb(), bm.gen_inter_wb(sbarrier_idx=-2), addr_id=9)
            else:
                self.kp.set_barrier(noc_k_kn, bm.gen_sb(), [], bm.gen_inter_sb(), bm.gen_inter_wb(times=2), addr_id=9)
            self.ka.set_addr_id(noc_k_kn, 8)
            job._fn(noc_k_kn)
            job.scalar_wait(False, bm.gen_wb(times=1))
            job.scalar_set_inter_barrier(bm.gen_inter_sb())
            if i == self.round_times - 1:
                job.scalar_set(bm.gen_sb())

        mv_k_tens = tensor_gens.gen_mv_k_tens(loc_map, True)
        mv_k_kn = self.kp.gen_kernel('WDMA', mv_k_tens, name='mv_k')
        self.kp.set_barrier(mv_k_kn, bm.gen_sb(), bm.gen_wb(sbarrier_idx=-2), bm.gen_inter_sb(times=-1), bm.gen_inter_wb(times=2), addr_id=0)
        job._fn(mv_k_kn)

        matmul1_tens = tensor_gens.gen_mm1_tens(loc_map, [True, True], o_dtype=SHType.fp32)
        matmul1_kn = self.kp.gen_kernel(NodeType.Gemm, matmul1_tens, name='matmul1')
        self.kp.set_barrier(matmul1_kn, bm.gen_sb(times=2), bm.gen_wb(times=1))
        job._fn(matmul1_kn)

        if 'page_prefill_enable' in self.attrs and self.attrs['page_prefill_enable'] == True:
            mask_tens = tensor_gens.gen_load_mask_tens(loc_map['mask_addr'], True, False, False)
        else:
            mask_tens = tensor_gens.gen_load_mask_tens(loc_map['mask_addr'], True)
        load_mask_kn = self.kp.gen_kernel('RDMA', mask_tens, name='load_mask')
        if 'need_mask' in self.attrs and self.attrs['need_mask'] == False:
            job.scalar_wait(False, bm.gen_wb(sbarrier_idx=-2))
            job.scalar_set(bm.gen_sb())
        else:
            self.kp.set_barrier(load_mask_kn, bm.gen_sb(), bm.gen_wb(sbarrier_idx=-2))
            job._fn(load_mask_kn)

        if 'page_prefill_enable' in self.attrs and self.attrs['page_prefill_enable'] == True:
            softmax_tens = tensor_gens.gen_softmax_tens(loc_map,
                                                        SHType.fp32, [True, True],
                                                        scalar=1 / np.sqrt(tensor_gens.rc.head_dim),
                                                        dirt_mask=True)[0]
        else:
            if "need_mask" in self.attrs and self.attrs["need_mask"] == True:
                if "need_scale" in self.attrs and self.attrs["need_scale"] == True:
                    softmax_tens = tensor_gens.gen_softmax_tens(loc_map, SHType.
                        fp32, [True, True], scalar = self.attrs['scaling'], dirt_mask = True)[0]
                else:
                    softmax_tens = tensor_gens.gen_softmax_tens(loc_map, SHType.
                        fp32, [True, True])[0]
                softmax_kn = self.kp.gen_kernel(NodeType.SoftMax, softmax_tens,
                    name='softmax_fused')
            else:
                softmax_tens = tensor_gens.gen_no_softmax_tens(loc_map, SHType.
                    fp32, [True, True], scalar = self.attrs['scaling'])[0]
                softmax_kn = self.kp.gen_kernel(NodeType.SoftMax, softmax_tens,
                    name='softmax_fused', attrs={"scalar": self.attrs["scaling"]})

        softmax_kn = self.kp.gen_kernel(NodeType.SoftMax, softmax_tens, name='softmax_fused')
        self.kp.set_barrier(softmax_kn, bm.gen_sb(), bm.gen_wb(times=2))
        job._fn(softmax_kn)

        if 'page_prefill_enable' in self.attrs and self.attrs['page_prefill_enable'] == True:
            ld_v_idx_tens = tensor_gens.gen_ld_kv_idx(5, self.v_idx, tensor_gens.rc.var_list[1] // 16)
            load_v_idx_kn = self.kp.gen_kernel('RDMA', ld_v_idx_tens, name='load_v_idx')
            self.kp.set_kn_attrs(load_v_idx_kn, self.ka.gen_fill_param_attrs())
            self.kp.set_barrier(load_v_idx_kn, [14], bm.gen_wb(times=-1))
            job._fn(load_v_idx_kn)

        load_v_tens = tensor_gens.gen_load_v_tens(loc_map['V_addr'], True)
        load_v_kn = self.kp.gen_kernel('RDMA', load_v_tens, name='load_v')
        if 'page_prefill_enable' in self.attrs and self.attrs['page_prefill_enable'] == True:
            self.kp.set_kn_attrs(load_v_kn, self.ka.gen_gather_attrs())
            self.kp.set_barrier(load_v_kn, bm.gen_sb(), [14])
        else:
            self.kp.set_barrier(load_v_kn, bm.gen_sb(), bm.gen_wb(times=-1))
        self.kp.update_kernel_attribute(load_v_kn, self.ka.gen_kv_cache_attrs(self.attrs, 2))
        job._fn(load_v_kn)

        matmul2_tens = tensor_gens.gen_mm2_tens(loc_map, [True, True])[0]
        matmul2_kn = self.kp.gen_kernel(NodeType.Gemm, matmul2_tens, name='matmul2')
        self.kp.set_barrier(matmul2_kn, bm.gen_sb(), bm.gen_wb(times=2))
        self.kp.set_kn_attrs(matmul2_kn, self.ka.gen_matmul_2_attrs())
        job._fn(matmul2_kn)

        store_tens = tensor_gens.gen_store_tens(loc_map['store_i_addr'], True)
        store_kn = self.kp.gen_kernel('WDMA', store_tens, name='store')
        self.kp.set_barrier(store_kn, bm.gen_sb(), bm.gen_wb(times=1))
        job._fn(store_kn)

        job.scalar_wait(False, bm.gen_wb(times=1))
        return job

    def static_medium_forward(self, tensor_gens, loc_map):
        job = SHJob()
        self.load_lut(tensor_gens, job)
        for b in range(tensor_gens.rc.batch):
            load_q_tens = tensor_gens.gen_load_q_tens(loc_map['Q_addr'], True, True)
            load_q_tens[0].addr = tensor_gens.i_list[0].addr + b * tensor_gens.rc.var_list[0] * 16 * 2
            load_q_kn = self.kp.gen_kernel('RDMA', load_q_tens, name='load_q')
            self.kp.set_barrier(load_q_kn, [0], [], [0], addr_id=2)
            self.ka.set_addr_id(load_q_kn, 0)
            job._fn(load_q_kn)

            noc_q_tens = tensor_gens.gen_noc_q_tens(loc_map, True, 0)
            noc_q_kn = self.kp.gen_kernel('WDMA', noc_q_tens, name='noc_q')
            self.kp.set_barrier(noc_q_kn, [1], [0], [1], [0], addr_id=2)
            job._fn(noc_q_kn)

            mv_q_tens = tensor_gens.gen_mv_q_tens(loc_map, True)
            mv_q_kn = self.kp.gen_kernel('DLT', mv_q_tens, name='mv_q')
            self.kp.set_barrier(mv_q_kn, [2], [1], [], [1], addr_id=0)
            job._fn(mv_q_kn)

            load_k_tens = tensor_gens.gen_load_k_tens(loc_map['K_addr'], True, True)
            load_k_tens[0].addr = tensor_gens.i_list[1].addr + b * tensor_gens.rc.var_list[1] * 16 * 2
            len0 = load_k_tens[1].strides[0]
            str0 = load_k_tens[1].strides[1]
            load_k_kn = self.kp.gen_kernel('RDMA', load_k_tens, name='load_k')
            self.kp.set_barrier(load_k_kn, [3], [], [2], addr_id=2)
            self.ka.set_addr_id(load_k_kn, 0)
            job._fn(load_k_kn)

            noc_k_tens = tensor_gens.gen_noc_k_tens(loc_map, True, 0)
            noc_k_tens[0].strides = [len0, str0]
            noc_k_tens[1].strides = [len0, str0]
            noc_k_kn = self.kp.gen_kernel('WDMA', noc_k_tens, name='noc_k')
            self.kp.set_barrier(noc_k_kn, [4], [3], [3], [2], addr_id=2)
            job._fn(noc_k_kn)

            mv_k_tens = tensor_gens.gen_mv_wt_tens(loc_map, True)
            mv_k_kn = self.kp.gen_kernel('DLT', mv_k_tens, name='mv_k')
            self.kp.set_barrier(mv_k_kn, [5], [4], [], [3], addr_id=0)
            job._fn(mv_k_kn)

            matmul1_tens = tensor_gens.gen_mm1_tens(loc_map, [True, True], need_tiling=True, o_dtype=SHType.fp32, auto_weight=True)
            matmul1_tens[1].addr = 5 * L2.L2_GROUP_SIZE
            matmul1_tens[2].addr = 2 * L2.L2_GROUP_SIZE
            matmul1_kn = self.kp.gen_kernel(NodeType.Gemm, matmul1_tens, name='matmul1')
            self.kp.set_kn_attrs(matmul1_kn, self.ka.gen_matmul_1_attrs(False, True))
            self.kp.set_barrier(matmul1_kn, [6], [2, 5])
            job._fn(matmul1_kn)

            softmax_tens = tensor_gens.gen_softmax_tens(loc_map, SHType.fp32, [True, True])[0]
            new_softmax_tens = [0] * 2
            new_softmax_tens[0] = softmax_tens[0]
            new_softmax_tens[0].addr = 2 * L2.L2_GROUP_SIZE
            new_softmax_tens[0].strides = None
            new_softmax_tens[1] = softmax_tens[-1]
            softmax_kn = self.kp.gen_kernel(NodeType.SoftMax, new_softmax_tens, name='softmax_fused')
            self.kp.set_barrier(softmax_kn, [7], [6])
            job._fn(softmax_kn)

            load_v_tens = tensor_gens.gen_load_v_tens(loc_map['V_addr'], True, True)
            load_v_tens[0].addr = tensor_gens.i_list[2].addr + b * tensor_gens.rc.var_list[2] * 16 * 2
            load_v_kn = self.kp.gen_kernel('RDMA', load_v_tens, name='load_v')
            self.kp.set_barrier(load_v_kn, [8], [7])
            job._fn(load_v_kn)

            matmul2_tens = tensor_gens.gen_mm2_tens(loc_map, [True, True])[0]
            matmul2_kn = self.kp.gen_kernel(NodeType.Gemm, matmul2_tens, name='matmul2')
            self.kp.set_barrier(matmul2_kn, [9], [8])
            self.kp.set_kn_attrs(matmul2_kn, self.ka.gen_matmul_2_attrs())
            job._fn(matmul2_kn)

            store_tens = tensor_gens.gen_store_tens(loc_map['store_i_addr'], True, True)
            store_tens[1].addr = tensor_gens.o_list[0].addr + b * tensor_gens.rc.var_list[0] * 16 * 2
            store_kn = self.kp.gen_kernel('WDMA', store_tens, name='store')
            self.kp.set_barrier(store_kn, [10], [9])
            job._fn(store_kn)

            job.scalar_wait(False, [10])
        return job

    def large_forward(self, tensor_gens, loc_map):
        job = SHJob()
        job.set_addr_generator(tensor_gens.gen_addr_gens(0))
        job.set_addr_generator(tensor_gens.gen_addr_gens(3))
        job.set_addr_generator(tensor_gens.gen_addr_gens(-1))
        q_loop = Var('q_loop', dtype=SHType.int32)
        assert self.round_times <= 8, "it can't round more than 8 times"
        job.scalar_set([13])

        def _forward(norm_or_remain):
            job._fn(self.gen_load_q_kn(tensor_gens, loc_map, norm_or_remain, True, [[0], [13]]))
            job._fn(self.gen_load_idx_kn(tensor_gens, 4, self.k_idx, tensor_gens.rc.normal_vars[1] // 16, [[1], []]))
            job._fn(self.gen_load_k_kn(tensor_gens, loc_map, True, True, [[2], [1]]))
            job._fn(self.gen_mm1_kn(tensor_gens, loc_map, [1 - norm_or_remain, 0], [[3], [0, 2], [0], []]))

            for r in range(self.round_times):
                job._fn(
                    self.gen_noc_score_kn(tensor_gens, loc_map, [norm_or_remain, True], r,
                                          [[(2 * r + 4) % 15], [(2 * r + 3) % 15], [(2 * r + 1) % 15], [(2 * r) % 15]]))
                job._fn(
                    self.gen_noc_add_kn(tensor_gens, loc_map, [norm_or_remain, True], r,
                                        [[(2 * r + 5) % 15], [(2 * r + 4) % 15], [(2 * r + 2) % 15], [(2 * r + 1) % 15]]))

            job.scalar_wait(True, [(2 * self.round_times) % 15])
            job._fn(self.gen_load_idx_kn(tensor_gens, 5, self.v_idx, tensor_gens.rc.normal_vars[1] // 16, [[0], []]))
            job._fn(self.gen_load_mask_kn(tensor_gens, loc_map, norm_or_remain, True, [[7], [(2 * self.round_times + 3) % 15]]))
            job._fn(self.gen_softmax_kn(tensor_gens, loc_map, norm_or_remain, [[8], [7]]))
            job._fn(self.gen_load_v_kn(tensor_gens, loc_map, True, True, [[1], [0, 8]]))
            job._fn(self.gen_mm2_kn(tensor_gens, loc_map, [norm_or_remain, True], [[2], [1]]))
            job._fn(self.gen_store_kn(tensor_gens, loc_map, norm_or_remain, True, [[13], [2]]))

        with job._for(q_loop, 0, q_loop < tensor_gens.rc.loop_times_list[0], 1):
            _forward(True)

        with job._if(tensor_gens.rc.remain_vars[0] != 0):
            _forward(False)

        job.scalar_wait(False, [13])
        return job

    def huge_forward(self, tensor_gens, loc_map):
        job = SHJob()
        job.set_addr_generator(tensor_gens.gen_addr_gens(0))
        job.set_addr_generator(tensor_gens.gen_addr_gens(3))
        job.set_addr_generator(tensor_gens.gen_addr_gens(-1))
        q_loop = Var('q_loop', dtype=SHType.int32)
        assert self.round_times <= 8, "it can't round more than 8 times"
        job.scalar_set([13])
        pp_iter = Var('pp_iter', dtype=SHType.int32)

        def _forward(norm_or_remain):
            job._fn(self.gen_load_q_kn(tensor_gens, loc_map, norm_or_remain, True, [[0], [13]]))
            job._fn(self.gen_load_idx_kn(tensor_gens, 4, self.k_idx, tensor_gens.rc.normal_vars[1] // 16, [[1], []]))
            job._fn(self.gen_load_k_kn(tensor_gens, loc_map, True, True, [[2], [1]]))
            job._fn(self.gen_mm1_kn(tensor_gens, loc_map, [1 - norm_or_remain, 0], [[3], [0, 2], [0], []]))

            for r in range(self.round_times):
                job._fn(
                    self.gen_noc_score_kn(tensor_gens, loc_map, [norm_or_remain, True], r,
                                          [[(2 * r + 4) % 15], [(2 * r + 3) % 15], [(2 * r + 1) % 15], [(2 * r) % 15]]))
                job._fn(
                    self.gen_noc_add_kn(tensor_gens, loc_map, [norm_or_remain, True], r,
                                        [[(2 * r + 5) % 15], [(2 * r + 4) % 15], [(2 * r + 2) % 15], [(2 * r + 1) % 15]]))

            job.scalar_wait(True, [(2 * self.round_times) % 15])
            job._fn(self.gen_load_mask_kn(tensor_gens, loc_map, norm_or_remain, True, [[7], [(2 * self.round_times + 3) % 15]]))
            job._fn(self.gen_mulsadd_kn(tensor_gens, loc_map, norm_or_remain, [[8], [7]]))
            loop_times = (tensor_gens.rc.normal_vars[0] // L2.CORE_NUM) if norm_or_remain else (tensor_gens.rc.remain_vars[0] // L2.CORE_NUM)
            with job._for(pp_iter, 0, pp_iter < loop_times, 1):
                job._fn(self.gen_reducemax_kn(tensor_gens, loc_map, pp_iter, [[], [8]]))
                job._fn(self.gen_p1_kn(tensor_gens, loc_map, pp_iter, [[], []]))
                job._fn(self.gen_mul_kn(tensor_gens, loc_map, pp_iter, norm_or_remain, [[8], []]))

            job._fn(self.gen_load_idx_kn(tensor_gens, 5, self.v_idx, tensor_gens.rc.normal_vars[1] // 16, [[0], []]))
            job._fn(self.gen_load_v_kn(tensor_gens, loc_map, True, True, [[1], [0, 8]]))
            job._fn(self.gen_mm2_kn(tensor_gens, loc_map, [norm_or_remain, True], [[2], [1]]))
            job._fn(self.gen_store_kn(tensor_gens, loc_map, norm_or_remain, True, [[13], [2]]))

        with job._for(q_loop, 0, q_loop < tensor_gens.rc.loop_times_list[0], 1):
            _forward(True)

        with job._if(tensor_gens.rc.remain_vars[0] != 0):
            _forward(False)

        job.scalar_wait(False, [13])
        return job

    def forward(self, tensor_gens, sch_info, var_limit, is_static):
        if is_static and var_limit == None:
            if sch_info.tiling_mode == Tiling.MEDIUM or tensor_gens.rc.batch > 1:
                return self.static_medium_forward(tensor_gens, sch_info.l2_attr['l2_alloc'])
            else:
                return self.static_tiny_forward(tensor_gens, sch_info.l2_attr['l2_alloc'])
        else:
            if sch_info.tiling_mode == Tiling.TINY:
                return self.static_tiny_forward(tensor_gens, sch_info.l2_attr['l2_alloc'])
            elif sch_info.tiling_mode == Tiling.LARGE:
                return self.large_forward(tensor_gens, sch_info.l2_attr['l2_alloc'])
            elif sch_info.tiling_mode == Tiling.HUGE:
                return self.huge_forward(tensor_gens, sch_info.l2_attr['l2_alloc'])


class DecodeMHAScheduler(MHAScheduler):

    def __init__(self, i_list, sbarrier, wbarrier, attrs, round_times) -> None:
        super().__init__(i_list, sbarrier, wbarrier, attrs, round_times)

    def var_init(self, job, loop_no, batch_no, tensor_gens):
        k_idx = tensor_gens.i_list[4].addr + (4 * batch_no + loop_no)
        v_idx = tensor_gens.i_list[5].addr + (4 * batch_no + loop_no)
        valid_0 = Var(f'valid_{batch_no}', dtype=SHType.int32)
        valid_4 = Var(f'valid_{4 + batch_no}', dtype=SHType.int32)
        valid_8 = Var(f'valid_{8 + batch_no}', dtype=SHType.int32)
        valid_12 = Var(f'valid_{12 + batch_no}', dtype=SHType.int32)
        job._gen_ptr_assign(valid_0, tensor_gens.i_list[6].var, (batch_no + loop_no))
        job._gen_ptr_assign(valid_4, tensor_gens.i_list[6].var, (4 + batch_no + loop_no))
        job._gen_ptr_assign(valid_8, tensor_gens.i_list[6].var, (8 + batch_no + loop_no))
        job._gen_ptr_assign(valid_12, tensor_gens.i_list[6].var, (12 + batch_no + loop_no))
        # valid_0 = tensor_gens.i_list[6].addr + (batch_no + loop_no)
        # valid_4 = tensor_gens.i_list[6].addr + (4 + batch_no + loop_no)
        # valid_8 = tensor_gens.i_list[6].addr + (8 + batch_no + loop_no)
        # valid_12 = tensor_gens.i_list[6].addr + (12 + batch_no + loop_no)
        return k_idx, v_idx, valid_0, valid_4, valid_8, valid_12

    def lens_init(self, valids):
        lens = [(valid + 16) // 16 for valid in valids]
        lens_16 = [(valid + 16) // 16 * 16 for valid in valids]
        len_lefts = [0]
        len_rights = [(valids[0] + 1)]
        for i in range(1, len(lens)):
            len_lefts.append(len_lefts[i - 1] + lens_16[i - 1])
            len_rights.append(len_lefts[i] + valids[i] + 1)
        len_sum = lens[0] + lens[1] + lens[2] + lens[3]
        return len_lefts, len_rights, len_sum


class DecodeBatchMHAScheduler(DecodeMHAScheduler):

    def __init__(self, i_list, sbarrier, wbarrier, attrs, round_times) -> None:
        super().__init__(i_list, sbarrier, wbarrier, attrs, round_times)

    def gen_dlt_featutre_kn(self, tensor_gen, loc_map, barriers):
        dlt_f_tens = tensor_gen.gen_dlt_q_tens(loc_map, True)
        dlt_kn = self.kp.gen_kernel('DLT', dlt_f_tens, name=f'dlt_feature')
        self.kp.set_barrier(dlt_kn, barriers[0], barriers[1])
        return dlt_kn

    def gen_mask_kn(self, tensor_gen, loc_map, valid_len, past_len, barriers, core_id=0):
        mask_tens = tensor_gen.gen_mask(loc_map, past_len, core_id)
        mask_kn = self.kp.gen_kernel('TDMA', mask_tens, name=f'mask_{core_id}')
        self.kp.set_kn_attrs(mask_kn, self.ka.gen_mask_attrs(valid_len + 1, 0, valid_len + 1))
        self.kp.set_barrier(mask_kn, barriers[0], barriers[1])
        return mask_kn

    def gen_co_limit(self, tensor_gen):
        co_limit = Weight.WEI_BUF_SIZE // tensor_gen.rc.i_size[0] // tensor_gen.rc.head_dim
        return co_limit // 16


class DecodeGQAMultiBatchScheduler(DecodeBatchMHAScheduler):

    def __init__(self, i_list, sbarrier, wbarrier, attrs, round_times) -> None:
        super().__init__(i_list, sbarrier, wbarrier, attrs, round_times)

    def tiny_forward(self, tensor_gens, past_kv_len, l2_buffer, k_idx, v_idx, batch_no):
        job = SHJob()
        ld_k_idx_tens = tensor_gens.gen_ld_kv_idx(4, k_idx, past_kv_len)
        load_k_idx_kn = self.kp.gen_kernel('RDMA', ld_k_idx_tens, name='load_k_idx')
        self.kp.set_kn_attrs(load_k_idx_kn, self.ka.gen_fill_param_attrs())
        self.kp.set_barrier(load_k_idx_kn, [1], [])
        job._fn(load_k_idx_kn)

        load_k_tens = tensor_gens.gen_load_k_tens(l2_buffer['K_addr'], dynamic_len=past_kv_len * 16)
        load_k_kn = self.kp.gen_kernel('RDMA', load_k_tens, name='load_k')
        self.kp.set_kn_attrs(load_k_kn, self.ka.gen_gather_attrs())
        self.kp.set_barrier(load_k_kn, [2], [1])
        self.kp.update_kernel_attribute(load_k_kn, self.ka.gen_kv_cache_attrs(self.attrs, 1))
        job._fn(load_k_kn)

        mm1_tens = tensor_gens.gen_mm1_tens(l2_buffer, [True, True], dynamic_len=past_kv_len * 16)[0]
        mm1_kn = self.kp.gen_kernel(NodeType.Gemm, mm1_tens, name='mm1')
        self.kp.set_barrier(mm1_kn, [3], [0, 2])
        job._fn(mm1_kn)

        softmax_tens = tensor_gens.gen_softmax_tens(l2_buffer,
                                                    SHType.fp32, [True, True],
                                                    scalar=1 / np.sqrt(tensor_gens.rc.head_dim),
                                                    dynamic_len=past_kv_len * 16,
                                                    batch_no=batch_no)
        softmax_kn = self.kp.gen_kernel(NodeType.SoftMax, softmax_tens[0], name='softmax_fused')
        self.kp.set_barrier(softmax_kn, [4], [3])
        job._fn(softmax_kn)

        ld_v_idx_tens = tensor_gens.gen_ld_kv_idx(5, v_idx, past_kv_len * 16)
        load_v_idx_kn = self.kp.gen_kernel('RDMA', ld_v_idx_tens, name='load_v_idx')
        self.kp.set_kn_attrs(load_v_idx_kn, self.ka.gen_fill_param_attrs())
        self.kp.set_barrier(load_v_idx_kn, [5], [])
        job._fn(load_v_idx_kn)

        load_v_tens = tensor_gens.gen_load_v_tens(l2_buffer['V_addr'], dynamic_len=past_kv_len)
        load_v_kn = self.kp.gen_kernel('RDMA', load_v_tens, name='load_v')
        self.kp.set_kn_attrs(load_v_kn, self.ka.gen_gather_attrs())
        self.kp.set_barrier(load_v_kn, [6], [5])
        self.kp.update_kernel_attribute(load_v_kn, self.ka.gen_kv_cache_attrs(self.attrs, 2))
        job._fn(load_v_kn)

        with job._if(past_kv_len <= self.gen_co_limit(tensor_gens)):
            matmul2_tens = tensor_gens.gen_mm2_tens(l2_buffer, [True, True], dynamic_var=past_kv_len * 16, batch_no=batch_no)
            matmul2_kn = self.kp.gen_kernel(NodeType.Gemm, matmul2_tens, name='matmul2')
            self.kp.set_barrier(matmul2_kn, [7], [4, 6])
            self.kp.set_kn_attrs(matmul2_kn, self.ka.gen_matmul_2_attrs(False))
            job._fn(matmul2_kn)

        job.scalar_wait(False, [7])
        job.scalar_set([0])
        return job

    def forward(self, tensor_gens, sch_info, var_limit, is_static):
        job = SHJob()
        loop_no = Var("loop_no", dtype=SHType.int32)
        mini_batch = 16
        decode_batch = tensor_gens.i_list[0].shape[-2]
        with job._for(loop_no, 0, loop_no < decode_batch, 16):
            load_q_tens = tensor_gens.gen_load_q_tens(sch_info.l2_attr['l2_alloc']['Q_addr'], batch=decode_batch)
            load_q_kn = self.kp.gen_kernel('RDMA', load_q_tens, name='load_q')
            self.kp.set_barrier(load_q_kn, [0], [])
            job._fn(load_q_kn)
            addr_offset = 0
            for t in range(mini_batch // L2.CORE_NUM):
                vars = self.var_init(job, loop_no, t, tensor_gens)
                valids = vars[2:]
                lens_list = self.lens_init(valids)
                len_lefts, len_rights, len_sum = lens_list
                k_idx, v_idx = vars[:2]
                k_idx = tensor_gens.i_list[4].addr + addr_offset * 4
                v_idx = tensor_gens.i_list[5].addr + addr_offset * 4
                addr_offset = addr_offset + len_sum
                for core_id in range(L2.CORE_NUM):
                    mask_tens = tensor_gens.gen_mask(sch_info.l2_attr['l2_alloc'], len_sum, core_id)
                    mask_kn = self.kp.gen_kernel('TDMA', mask_tens, name=f'mask_{core_id}')
                    self.kp.set_kn_attrs(mask_kn, self.ka.gen_mask_attrs(valids[core_id] + 1, len_lefts[core_id], len_rights[core_id]))
                    self.kp.set_barrier(mask_kn, [], [])
                    job._fn(mask_kn)

                job._job(self.tiny_forward(tensor_gens, len_sum, sch_info.l2_attr['l2_alloc'], k_idx, v_idx, t))

            store_tens = tensor_gens.gen_store_tens(sch_info.l2_attr['l2_alloc']['store_i_addr'], True, batch=decode_batch)
            store_kn = self.kp.gen_kernel('WDMA', store_tens, name='store')
            self.kp.set_barrier(store_kn, [8], [0])
            job._fn(store_kn)

            job.scalar_wait(False, [8])
        return job


class DecodeRoundBatchMHAScheduler(DecodeBatchMHAScheduler):

    def __init__(self, i_list, sbarrier, wbarrier, attrs, round_times) -> None:
        super().__init__(i_list, sbarrier, wbarrier, attrs, round_times)

    def gen_mm1_kn(self, tensor_gens, loc_map, norm_or_remains, barriers, past_len=None, core_id=0, batch_no=None):
        mm1_tens = tensor_gens.gen_mm1_kn(loc_map, norm_or_remains, past_len, batch_no)
        mm1_kn = self.kp.gen_kernel('Gemm', mm1_tens, cores=1, name='mm1')
        mm1_kn.set_core_id([core_id])
        self.kp.set_kn_attrs(mm1_kn, self.ka.gen_matmul_1_attrs(False, False))
        self.kp.set_barrier(mm1_kn, barriers[0], barriers[1], barriers[2], barriers[3], addr_id=9)
        return mm1_kn

    def gen_noc_add_kn(self, tensor_gens, loc_map, norm_or_remains, pp, barriers, past_kv_len=None, core_id=0):
        noc_add_tens = tensor_gens.gen_noc_add_tens(loc_map, norm_or_remains, pp, past_kv_len)
        noc_add_kn = self.kp.gen_kernel('Add', noc_add_tens, name='noc_add')
        noc_add_kn.set_core_id([core_id])
        self.kp.set_barrier(noc_add_kn, barriers[0], barriers[1], barriers[2], barriers[3], addr_id=9)
        return noc_add_kn

    def gen_softmax_kn(self, tensor_gens, loc_map, norm_or_remain, barriers, dynamic_len=None, core_id=0):
        softmax_tens = tensor_gens.gen_softmax_kn(loc_map, norm_or_remain, dynamic_len=dynamic_len)
        softmax_kn = self.kp.gen_kernel('SoftMax', softmax_tens, name='softmax')
        softmax_kn.set_core_id([core_id])
        self.kp.set_barrier(softmax_kn, barriers[0], barriers[1])
        return softmax_kn

    def tiny_forward(self, tensor_gens, past_kv_len, loc_map, k_idx, v_idx, bp, core_id, batch_no):
        job = SHJob()
        job.scalar_set(bp.set_barriers('ld_q'))
        job._fn(self.gen_load_idx_kn(tensor_gens, 4, k_idx, past_kv_len, [bp.set_barriers('ld_k_idx'), []]))
        job._fn(self.gen_load_k_kn(tensor_gens, loc_map, True, False, [bp.set_barriers('ld_k'), bp.wait_barriers(['ld_k_idx'])], past_kv_len * 16))
        job._fn(
            self.gen_mm1_kn(tensor_gens, loc_map, [1, 0],
                            [bp.set_barriers('add_score_0'),
                             bp.wait_barriers(['ld_k', 'ld_q']),
                             bp.set_barriers('add_score_0', 1, True), []], past_kv_len * 16, core_id, batch_no))

        for r in range(self.round_times):
            job._fn(
                self.gen_noc_score_kn(tensor_gens, loc_map, [True, True], r, [
                    bp.set_barriers(f'noc_score_{r}'),
                    bp.wait_barriers([f'add_score_{r}']),
                    bp.set_barriers(f'noc_score_{r}', 1, True),
                    bp.wait_barriers([f'add_score_{r}'], True)
                ], past_kv_len * 16, core_id))
            job._fn(
                self.gen_noc_add_kn(tensor_gens, loc_map, [True, True], r, [
                    bp.set_barriers(f'add_score_{r + 1}'),
                    bp.wait_barriers([f'noc_score_{r}']),
                    bp.set_barriers(f'add_score_{r + 1}', 1, True),
                    bp.wait_barriers([f'noc_score_{r}'], True)
                ], past_kv_len * 16, core_id))

        job.scalar_wait(True, bp.wait_barriers([f'add_score_{self.round_times}'], True))
        fused_kernel_limit = 1024
        bp.save_context()
        with job._if(past_kv_len <= fused_kernel_limit // 16):
            job._fn(
                self.gen_softmax_kn(tensor_gens, loc_map, True, [[13], bp.wait_barriers([f'add_score_{self.round_times}'])], past_kv_len * 16,
                                    core_id))
        bp.exit_context()
        with job._else():
            job._fn(
                self.gen_mulsadd_kn(tensor_gens, loc_map, True,
                                    [bp.set_barriers('mulsadd'), bp.wait_barriers([f'add_score_{self.round_times}'])], past_kv_len * 16, core_id))

            job._fn(
                self.gen_reducemax_kn(tensor_gens, loc_map, None, [bp.set_barriers('rdm'), bp.wait_barriers([f'mulsadd'])], past_kv_len * 16,
                                      core_id))

            job._fn(self.gen_p1_kn(tensor_gens, loc_map, None, [bp.set_barriers('p1'), bp.wait_barriers([f'rdm'])], past_kv_len * 16, core_id))

            job._fn(self.gen_mul_kn(tensor_gens, loc_map, None, True, [[13], bp.wait_barriers([f'p1'])], past_kv_len * 16, core_id))

        job.scalar_wait(False, [13])
        job.scalar_set(bp.set_barriers('sync'))
        job._fn(self.gen_load_idx_kn(tensor_gens, 5, v_idx, past_kv_len, [bp.set_barriers('v_idx'), []]))
        job._fn(self.gen_load_v_kn(tensor_gens, loc_map, True, True, [bp.set_barriers('ld_v'), bp.wait_barriers([f'v_idx', 'sync'])], past_kv_len))

        job._fn(
            self.gen_mm2_kn(tensor_gens, loc_map, [True, True], [bp.set_barriers('mm2'), bp.wait_barriers([f'ld_v'])], past_kv_len * 16, batch_no,
                            core_id))

        job.scalar_wait(False, bp.wait_barriers(['mm2']))
        if batch_no == 3 and core_id == 3:
            job.scalar_set([14])
        return job

    def forward(self, tensor_gens, sch_info, var_limit, is_static):
        job = SHJob()
        loop_no = Var("loop_no", dtype=SHType.int32)
        mini_batch = 16
        decode_batch = tensor_gens.i_list[0].shape[-2]
        loc_map = sch_info.l2_attr['l2_alloc']
        with job._for(loop_no, 0, loop_no < decode_batch, 16):
            job._fn(self.gen_load_q_kn(tensor_gens, loc_map, True, True, [[14], []], decode_batch))
            job._fn(self.gen_dlt_featutre_kn(tensor_gens, loc_map, [[13], [14]]))
            job.scalar_wait(False, [13])
            addr_offset = 0
            for t in range(mini_batch // L2.CORE_NUM):
                vars = self.var_init(job, loop_no, t, tensor_gens)
                valids = vars[2:]
                k_idx, v_idx = vars[:2]
                lens = [(valid + 16) // 16 for valid in valids]
                offset = [0, lens[0], lens[1] + lens[0], lens[2] + lens[1] + lens[0]]
                k_idx = tensor_gens.i_list[4].addr + addr_offset * 4
                v_idx = tensor_gens.i_list[5].addr + addr_offset * 4
                addr_offset = addr_offset + lens[0] + lens[1] + lens[2] + lens[3]
                for core in range(L2.CORE_NUM):
                    cur_k_idx = k_idx + offset[core] * 4
                    cur_v_idx = v_idx + offset[core] * 4
                    bp = BarrierPool(12, 12)
                    job._fn(self.gen_mask_kn(tensor_gens, loc_map, valids[core], lens[core], [bp.set_barriers('mask'), []], core))
                    job.scalar_wait(False, bp.wait_barriers(['mask']))
                    job._job(self.tiny_forward(tensor_gens, lens[core], loc_map, cur_k_idx, cur_v_idx, bp, core, t))

            job._fn(self.gen_store_kn(tensor_gens, loc_map, True, True, [[13], [14]], decode_batch))
            job.scalar_wait(False, [13])
        return job


class DecodeGQARoundBatchScheduler(DecodeBatchMHAScheduler):

    def __init__(self, i_list, sbarrier, wbarrier, attrs, round_times) -> None:
        super().__init__(i_list, sbarrier, wbarrier, attrs, round_times)

    def gen_mm1_kn(self, tensor_gens, loc_map, norm_or_remains, pp, barriers, past_len=None, core_id=0, batch_no=None):
        mm1_tens = tensor_gens.gen_mm1_kn(loc_map, norm_or_remains, past_len, pp, batch_no)
        mm1_kn = self.kp.gen_kernel('Gemm', mm1_tens, cores=1, name='mm1')
        mm1_kn.set_core_id([core_id])
        self.kp.set_kn_attrs(mm1_kn, self.ka.gen_matmul_1_attrs(False, False))
        self.kp.set_barrier(mm1_kn, barriers[0], barriers[1], barriers[2], barriers[3], addr_id=9)
        return mm1_kn

    def gen_noc_k_kn(self, tensor_gens, loc_map, norm_or_remain, pp, barriers, past_len=None):
        noc_k_tens = tensor_gens.gen_noc_k_tens(loc_map, norm_or_remain, pp, past_len)
        noc_k_kn = self.kp.gen_kernel('WDMA', noc_k_tens, name='noc_k')
        self.kp.set_barrier(noc_k_kn, barriers[0], barriers[1], barriers[2], barriers[3], addr_id=8)
        self.ka.set_addr_id(noc_k_kn, 8)
        return noc_k_kn

    def gen_add_score_kn(self, tensor_gens, loc_map, norm_or_remains, pp, barriers, past_len=None, core_id=0):
        add_score_tens = tensor_gens.gen_add_score_kn(loc_map, norm_or_remains, pp, past_len)
        add_score_kn = self.kp.gen_kernel('Add', add_score_tens, cores=1, name='add')
        add_score_kn.set_core_id([core_id])
        self.kp.set_barrier(add_score_kn, barriers[0], barriers[1], barriers[2], barriers[3], addr_id=9)
        return add_score_kn

    def gen_noc_v_kn(self, tensor_gens, loc_map, norm_or_remain, pp, barriers, past_len=None):
        noc_v_tens = tensor_gens.gen_noc_v_tens(loc_map, norm_or_remain, pp, past_len)
        noc_v_kn = self.kp.gen_kernel('WDMA', noc_v_tens, name='noc_v')
        self.kp.set_barrier(noc_v_kn, barriers[0], barriers[1], barriers[2], barriers[3], addr_id=8)
        self.ka.set_addr_id(noc_v_kn, 8)
        return noc_v_kn

    def gen_mm2_kn(self, tensor_gens, loc_map, norm_or_remains, pp, barriers, past_kv_len=None, batch_no=None, core_id=0):
        mm2_tens = tensor_gens.gen_mm2_kn(loc_map, norm_or_remains, pp, past_kv_len, batch_no)
        mm2_kn = self.kp.gen_kernel('Gemm', mm2_tens, cores=1, name='mm2')
        mm2_kn.set_core_id([core_id])
        self.kp.set_kn_attrs(mm2_kn, self.ka.gen_matmul_2_attrs(False))
        self.kp.set_barrier(mm2_kn, barriers[0], barriers[1], barriers[2], barriers[3], addr_id=9)
        return mm2_kn

    def gen_softmax_kn(self, tensor_gens, loc_map, norm_or_remain, barriers, dynamic_len=None, core_id=0):
        softmax_tens = tensor_gens.gen_softmax_kn(loc_map, norm_or_remain, dynamic_len=dynamic_len)
        softmax_kn = self.kp.gen_kernel('SoftMax', softmax_tens, name='softmax')
        softmax_kn.set_core_id([core_id])
        self.kp.set_barrier(softmax_kn, barriers[0], barriers[1])
        return softmax_kn

    def tiny_forward(self, tensor_gens, past_kv_len, loc_map, k_idx, v_idx, bp, core_id, batch_no):
        job = SHJob()
        job.scalar_set(bp.set_barriers('ld_q'))
        job._fn(self.gen_load_idx_kn(tensor_gens, 4, k_idx, past_kv_len, [bp.set_barriers('ld_k_idx'), []]))
        job._fn(self.gen_load_k_kn(tensor_gens, loc_map, True, False, [bp.set_barriers('ld_k'), bp.wait_barriers(['ld_k_idx'])], past_kv_len * 16))
        job._fn(
            self.gen_mm1_kn(tensor_gens, loc_map, [1, 0], 0,
                            [bp.set_barriers('add_score_0'),
                             bp.wait_barriers(['ld_k', 'ld_q']),
                             bp.set_barriers('add_score_0', 1, True), []], past_kv_len * 16, core_id, batch_no))

        for r in range(self.round_times[1] - 1):
            job._fn(
                self.gen_noc_k_kn(tensor_gens, loc_map, True, r, [
                    bp.set_barriers(f'noc_k_{r}'),
                    bp.wait_barriers([f'add_score_{r}']),
                    bp.set_barriers(f'noc_k_{r}', 1, True),
                    bp.wait_barriers([f'add_score_{r}'], True)
                ], past_kv_len * 16))

            job._fn(
                self.gen_mm1_kn(tensor_gens, loc_map, [1, 0], r + 1,
                                [bp.set_barriers(f'mm1_{r}'),
                                 bp.wait_barriers([f'noc_k_{r}']), [],
                                 bp.wait_barriers([f'noc_k_{r}'], True)], past_kv_len * 16, core_id, batch_no))

            job._fn(
                self.gen_add_score_kn(
                    tensor_gens, loc_map, [1, True], r,
                    [bp.set_barriers(f'add_score_{r + 1}'),
                     bp.wait_barriers([f'mm1_{r}']),
                     bp.set_barriers(f'add_score_{r + 1}', 1, True), []], past_kv_len * 16, core_id))

        job.scalar_wait(True, bp.wait_barriers([f'add_score_{self.round_times[1] - 1}'], True))
        job._fn(
            self.gen_softmax_kn(tensor_gens,
                                loc_map,
                                True, [bp.set_barriers('sm'), bp.wait_barriers([f'add_score_{self.round_times[1] - 1}'])],
                                dynamic_len=past_kv_len * 16,
                                core_id=core_id))
        job._fn(self.gen_load_idx_kn(tensor_gens, 5, v_idx, past_kv_len, [bp.set_barriers('v_idx'), []]))
        job._fn(self.gen_load_v_kn(tensor_gens, loc_map, True, True, [bp.set_barriers('ld_v'), bp.wait_barriers([f'v_idx', 'sm'])], past_kv_len))

        job._fn(
            self.gen_mm2_kn(tensor_gens, loc_map, [True, True], 0,
                            [bp.set_barriers('mm2_0'), bp.wait_barriers([f'ld_v']),
                             bp.set_barriers('mm2_0', 1, True), []], past_kv_len * 16, batch_no, core_id))

        for r in range(self.round_times[1] - 1):
            job._fn(
                self.gen_noc_v_kn(tensor_gens, loc_map, True, r, [
                    bp.set_barriers(f'noc_v_{r}'),
                    bp.wait_barriers([f'mm2_{r}']),
                    bp.set_barriers(f'noc_v_{r}', 1, True),
                    bp.wait_barriers([f'mm2_{r}'], True)
                ], past_kv_len * 16))

            job._fn(
                self.gen_mm2_kn(tensor_gens, loc_map, [True, True], r + 1, [
                    bp.set_barriers(f'mm2_{r + 1}'),
                    bp.wait_barriers([f'noc_v_{r}']),
                    bp.set_barriers(f'mm2_{r + 1}', 1, True),
                    bp.wait_barriers([f'noc_v_{r}'], True)
                ], past_kv_len * 16, batch_no, core_id))

        job.scalar_wait(False, bp.wait_barriers([f'mm2_{self.round_times[1] - 1}']))
        job.scalar_wait(True, bp.wait_barriers([f'mm2_{self.round_times[1] - 1}'], True))
        if batch_no == 3 and core_id == 3:
            job.scalar_set([14])
        return job

    def forward(self, tensor_gens, sch_info, var_limit, is_static):
        job = SHJob()
        loop_no = Var("loop_no", dtype=SHType.int32)
        head_no = Var('head_no', dtype=SHType.int32)
        mini_batch = 16
        decode_batch = tensor_gens.i_list[0].shape[-2]
        loc_map = sch_info.l2_attr['l2_alloc']
        with job._for(loop_no, 0, loop_no < decode_batch, mini_batch):
            with job._for(head_no, 0, head_no < int(tensor_gens.rc.heads[0]), 1):
                job._fn(self.gen_load_q_kn(tensor_gens, loc_map, True, True, [[14], []], decode_batch))
                job._fn(self.gen_dlt_featutre_kn(tensor_gens, loc_map, [[13], [14]]))
                job.scalar_wait(False, [13])
                addr_offset = 0
                for t in range(mini_batch // L2.CORE_NUM):
                    vars = self.var_init(job, loop_no, t, tensor_gens)
                    valids = vars[2:]
                    k_idx, v_idx = vars[:2]
                    lens = [(valid + 16) // 16 for valid in valids]
                    offset = [0, lens[0], lens[1] + lens[0], lens[2] + lens[1] + lens[0]]
                    k_idx = tensor_gens.i_list[4].addr + addr_offset * 4
                    v_idx = tensor_gens.i_list[5].addr + addr_offset * 4
                    addr_offset = addr_offset + lens[0] + lens[1] + lens[2] + lens[3]
                    for core in range(L2.CORE_NUM):
                        cur_k_idx = k_idx + offset[core] * 4
                        cur_v_idx = v_idx + offset[core] * 4
                        bp = BarrierPool(12, 12)
                        job._fn(self.gen_mask_kn(tensor_gens, loc_map, valids[core], lens[core], [bp.set_barriers('mask'), []], core))
                        job.scalar_wait(False, bp.wait_barriers(['mask']))
                        job._job(self.tiny_forward(tensor_gens, lens[core], loc_map, cur_k_idx, cur_v_idx, bp, core, t))

                job._fn(self.gen_store_kn(tensor_gens, loc_map, True, True, [[13], [14]], decode_batch))
                job.scalar_wait(False, [13])
        return job


class DecodeGQAAllRoundBatchScheduler(DecodeGQARoundBatchScheduler):

    def __init__(self, i_list, sbarrier, wbarrier, attrs, round_times) -> None:
        super().__init__(i_list, sbarrier, wbarrier, attrs, round_times)

    def tiny_forward(self, tensor_gens, past_kv_len, loc_map, k_idx, v_idx, bp, core_id, batch_no):
        job = SHJob()
        job.scalar_set(bp.set_barriers('ld_q'))
        job._fn(self.gen_load_idx_kn(tensor_gens, 4, k_idx, past_kv_len, [bp.set_barriers('ld_k_idx'), []]))
        job._fn(self.gen_load_k_kn(tensor_gens, loc_map, True, False, [bp.set_barriers('ld_k'), bp.wait_barriers(['ld_k_idx'])], past_kv_len * 16))
        job._fn(
            self.gen_mm1_kn(tensor_gens, loc_map, [1, 0], 0,
                            [bp.set_barriers('add_score_0'),
                             bp.wait_barriers(['ld_k', 'ld_q']),
                             bp.set_barriers('add_score_0', 1, True), []], past_kv_len * 16, core_id, batch_no))

        for r in range(self.round_times[1] - 1):
            job._fn(
                self.gen_noc_k_kn(tensor_gens, loc_map, True, r, [
                    bp.set_barriers(f'noc_k_{r}'),
                    bp.wait_barriers([f'add_score_{r}']),
                    bp.set_barriers(f'noc_k_{r}', 1, True),
                    bp.wait_barriers([f'add_score_{r}'], True)
                ], past_kv_len * 16))

            job._fn(
                self.gen_mm1_kn(tensor_gens, loc_map, [1, 0], r + 1,
                                [bp.set_barriers(f'mm1_{r}'),
                                 bp.wait_barriers([f'noc_k_{r}']), [],
                                 bp.wait_barriers([f'noc_k_{r}'], True)], past_kv_len * 16, core_id, batch_no))

            job._fn(
                self.gen_add_score_kn(
                    tensor_gens, loc_map, [1, True], r,
                    [bp.set_barriers(f'add_score_{r + 1}'),
                     bp.wait_barriers([f'mm1_{r}']),
                     bp.set_barriers(f'add_score_{r + 1}', 1, True), []], past_kv_len * 16, core_id))

        job.scalar_wait(True, bp.wait_barriers([f'add_score_{self.round_times[1] - 1}'], True))
        job._fn(
            self.gen_softmax_kn(tensor_gens,
                                loc_map,
                                True, [bp.set_barriers('sm'), bp.wait_barriers([f'add_score_{self.round_times[1] - 1}'])],
                                dynamic_len=past_kv_len * 16,
                                core_id=core_id))
        job._fn(self.gen_load_idx_kn(tensor_gens, 5, v_idx, past_kv_len, [bp.set_barriers('v_idx'), []]))
        job._fn(self.gen_load_v_kn(tensor_gens, loc_map, True, True, [bp.set_barriers('ld_v'), bp.wait_barriers([f'v_idx', 'sm'])], past_kv_len))

        job._fn(
            self.gen_mm2_kn(tensor_gens, loc_map, [True, True], 0,
                            [bp.set_barriers('mm2_0'), bp.wait_barriers([f'ld_v']),
                             bp.set_barriers('mm2_0', 1, True), []], past_kv_len * 16, batch_no, core_id))

        for r in range(self.round_times[1] - 1):
            job._fn(
                self.gen_noc_v_kn(tensor_gens, loc_map, True, r, [
                    bp.set_barriers(f'noc_v_{r}'),
                    bp.wait_barriers([f'mm2_{r}']),
                    bp.set_barriers(f'noc_v_{r}', 1, True),
                    bp.wait_barriers([f'mm2_{r}'], True)
                ], past_kv_len * 16))

            job._fn(
                self.gen_mm2_kn(tensor_gens, loc_map, [True, True], r + 1, [
                    bp.set_barriers(f'mm2_{r + 1}'),
                    bp.wait_barriers([f'noc_v_{r}']),
                    bp.set_barriers(f'mm2_{r + 1}', 1, True),
                    bp.wait_barriers([f'noc_v_{r}'], True)
                ], past_kv_len * 16, batch_no, core_id))

        job.scalar_wait(False, bp.wait_barriers([f'mm2_{self.round_times[1] - 1}']))
        job.scalar_wait(True, bp.wait_barriers([f'mm2_{self.round_times[1] - 1}'], True))
        if batch_no == 3 and core_id == 3:
            job.scalar_set([13])
            job.set_scalar_addr_id(14)
            job.scalar_set_inter_barrier([13])
        return job

    def forward(self, tensor_gens, sch_info, var_limit, is_static):
        job = SHJob()
        loop_no = Var("loop_no", dtype=SHType.int32)
        mini_batch = 16
        decode_batch = tensor_gens.i_list[0].shape[-2]
        loc_map = sch_info.l2_attr['l2_alloc']
        job._re_group(self.round_times[0])
        with job._for(loop_no, 0, loop_no < decode_batch, mini_batch):
            q_bp = BarrierPool(13, 13)
            ld_q_kn = self.gen_load_q_kn(tensor_gens, loc_map, True, True, [[], []], decode_batch)
            self.kp.set_barrier(ld_q_kn, q_bp.set_barriers('noc_q_0'), [], q_bp.set_barriers('noc_q_0', 1, True), [], addr_id=14)
            job._fn(ld_q_kn)

            for r in range(self.round_times[0] - 1):
                job._fn(
                    self.gen_noc_q_kn(tensor_gens, loc_map, True, [
                        q_bp.set_barriers(f'noc_q_{r + 1}'),
                        q_bp.wait_barriers([f'noc_q_{r}']),
                        q_bp.set_barriers(f'noc_q_{r + 1}', 1, True),
                        q_bp.wait_barriers([f'noc_q_{r}'], True)
                    ], r))

            job._fn(
                self.gen_mv_feature_kn(tensor_gens, loc_map, True, [
                    q_bp.set_barriers('dlt_q'),
                    q_bp.wait_barriers([f'noc_q_{self.round_times[0] - 1}']), [],
                    q_bp.wait_barriers([f'noc_q_{self.round_times[0] - 1}'], True)
                ]))

            job._fn(self.gen_dlt_featutre_kn(tensor_gens, loc_map, [q_bp.set_barriers('dlt_feature'), q_bp.wait_barriers(['dlt_q'])]))
            job.scalar_wait(False, q_bp.wait_barriers(['dlt_feature']))

            job.sync_inter_barrier()

            lid = Var('lid', dtype=SHType.uint32)
            with job._if(lid < self.attrs['tile_used']):
                job._group_init(self.round_times[1])
                addr_offset = 0
                for t in range(4):  #mini_batch // L2.CORE_NUM
                    vars = self.var_init(job, loop_no, t, tensor_gens)
                    valids = vars[2:]
                    k_idx, v_idx = vars[:2]
                    lens = [(valid + 16) // 16 for valid in valids]
                    offset = [0, lens[0], lens[1] + lens[0], lens[2] + lens[1] + lens[0]]
                    k_idx = tensor_gens.i_list[4].addr + addr_offset * 4
                    v_idx = tensor_gens.i_list[5].addr + addr_offset * 4
                    addr_offset = addr_offset + lens[0] + lens[1] + lens[2] + lens[3]
                    for core in range(4):
                        cur_k_idx = k_idx + offset[core] * 4
                        cur_v_idx = v_idx + offset[core] * 4
                        bp = BarrierPool(13, 13)
                        job._fn(self.gen_mask_kn(tensor_gens, loc_map, valids[core], lens[core], [bp.set_barriers('mask'), []], core))
                        job.scalar_wait(False, bp.wait_barriers(['mask']))
                        job._job(self.tiny_forward(tensor_gens, lens[core], loc_map, cur_k_idx, cur_v_idx, bp, core, t))

                job._fn(
                    self.gen_noc_attn_o_kn(tensor_gens, loc_map, True,
                                           [q_bp.set_barriers(f'noc_attn_0'), [13],
                                            q_bp.set_barriers('noc_attn_0', 1, True), [13]], 0))

                for r in range(self.round_times[0] - 2):
                    job.scalar_wait(False, q_bp.wait_barriers([f'noc_attn_{r}']))
                    job.scalar_wait(True, q_bp.wait_barriers([f'noc_attn_{r}'], True))
                    job.scalar_set(q_bp.set_barriers(f'sync_{r}'))
                    job.scalar_set_inter_barrier(q_bp.set_barriers(f'sync_{r}', 1, True))

                    job._fn(
                        self.gen_noc_attn_o_kn(tensor_gens, loc_map, True, [
                            q_bp.set_barriers(f'noc_attn_{r + 1}'),
                            q_bp.wait_barriers([f'sync_{r}']),
                            q_bp.set_barriers(f'noc_attn_{r + 1}', 1, True),
                            q_bp.wait_barriers([f'sync_{r}'], True)
                        ], r + 1))

                job.scalar_wait(True, q_bp.wait_barriers([f'noc_attn_{self.round_times[0] - 2}'], True))
                job.scalar_set(q_bp.set_barriers('force'))
                job._fn(
                    self.gen_store_kn(
                        tensor_gens, loc_map, True, True,
                        [q_bp.set_barriers('store'), q_bp.wait_barriers([f'noc_attn_{self.round_times[0] - 2}', 'force'])], decode_batch))

                job.scalar_wait(False, q_bp.wait_barriers(['store']))
        return job


class CrossRoundScheduler(PrefillMHAScheduler):

    def __init__(self, i_list, sbarrier, wbarrier, attrs, round_times, k_idx, v_idx) -> None:
        super().__init__(i_list, sbarrier, wbarrier, attrs, round_times, k_idx, v_idx)

    def forward(self, tensor_gens, sch_info, var_limit, is_static):
        job = SHJob()
        job.set_addr_generator(tensor_gens.gen_addr_gens(0))
        job.set_addr_generator(tensor_gens.gen_addr_gens(1))
        job.set_addr_generator(tensor_gens.gen_addr_gens(2))
        job.set_addr_generator(tensor_gens.gen_addr_gens(3))
        i = Var('i', dtype=SHType.int32)
        l2_buffer = sch_info.l2_attr['l2_alloc']
        job.scalar_wait(False, self.wbarrier)
        self.load_lut(tensor_gens, job)
        for batch in range(tensor_gens.rc.batch):
            with job._for(i, 0, i < int(tensor_gens.rc.loop_times_list[0]), 1):
                load_q_tens = tensor_gens.gen_load_q_tens(l2_buffer['Q_addr'], True, True)
                load_q_kn = self.kp.gen_kernel('RDMA', load_q_tens, name='load_q')
                self.kp.set_barrier(load_q_kn, [0], [], [0], addr_id=2)
                self.ka.set_addr_id(load_q_kn, 0)
                job._fn(load_q_kn)

                noc_q_tens = tensor_gens.gen_noc_q_tens(l2_buffer, True, 0)
                noc_q_kn = self.kp.gen_kernel('WDMA', noc_q_tens, name='noc_q')
                self.kp.set_barrier(noc_q_kn, [1], [0], [1], [0], addr_id=2)
                job._fn(noc_q_kn)

                mv_q_tens = tensor_gens.gen_mv_q_tens(l2_buffer, True)
                mv_q_kn = self.kp.gen_kernel('DLT', mv_q_tens, name='mv_q')
                self.kp.set_barrier(mv_q_kn, [13], [1], [], [1], addr_id=0)
                job._fn(mv_q_kn)

                load_k_tens = tensor_gens.gen_load_k_tens(l2_buffer['K_addr'], True, True)
                load_k_kn = self.kp.gen_kernel('RDMA', load_k_tens, name='load_k')
                self.kp.set_barrier(load_k_kn, [2], [], [2], addr_id=2)
                self.ka.set_addr_id(load_k_kn, 0)
                job._fn(load_k_kn)

                noc_k_tens = tensor_gens.gen_noc_k_tens(l2_buffer, True, 0, True)
                noc_k_kn = self.kp.gen_kernel('WDMA', noc_k_tens, name='noc_k')
                self.kp.set_barrier(noc_k_kn, [3], [2], [3], [2], addr_id=2)
                job._fn(noc_k_kn)

                mv_k_tens = tensor_gens.gen_mv_k_tens(l2_buffer, True)
                mv_k_kn = self.kp.gen_kernel('WDMA', mv_k_tens, name='mv_k')
                self.kp.set_barrier(mv_k_kn, [4], [3], [], [3], addr_id=0)
                job._fn(mv_k_kn)

                o_dtype = tensor_gens.i_list[0].dtype
                matmul1_tens = tensor_gens.gen_mm1_tens(l2_buffer, [True, True], o_dtype=o_dtype, auto_weight=False)
                matmul1_tens[-1].strides = [[tensor_gens.rc.normal_vars[0] // L2.CORE_NUM, 1, 5, 1], [5, 0, 1, 0]]
                matmul1_kn = self.kp.gen_kernel(NodeType.Gemm, matmul1_tens, name='matmul1')
                self.kp.set_kn_attrs(matmul1_kn, self.ka.gen_matmul_1_attrs(False, True))
                self.kp.set_barrier(matmul1_kn, [5, 6], [13, 4])
                job._fn(matmul1_kn)

                load_v_tens = tensor_gens.gen_load_v_tens(l2_buffer['V_addr'], True, True)
                load_v_kn = self.kp.gen_kernel('RDMA', load_v_tens, name='load_v')
                self.kp.set_barrier(load_v_kn, [7], [5])
                job._fn(load_v_kn)

                depad_tens = tensor_gens.gen_pad_depad_tens(l2_buffer['depad_i'], l2_buffer['depad_o'], True, True, self.attrs['valid_length'])
                depad_kn = self.kp.gen_kernel('DLT', depad_tens, name='depad')
                self.kp.set_barrier(depad_kn, [], [6])
                self.kp.set_kn_attrs(depad_kn, self.ka.gen_depad_attrs())
                job._fn(depad_kn)

                pad_tens = tensor_gens.gen_pad_depad_tens(l2_buffer['pad_i'], l2_buffer['pad_o'], True, False, self.attrs['valid_length'])
                pad_kn = self.kp.gen_kernel('DLT', pad_tens, name='pad')
                self.kp.set_barrier(pad_kn, [8], [])
                self.kp.set_kn_attrs(pad_kn, self.ka.gen_pad_attrs(0xff80))
                job._fn(pad_kn)

                softmax_tens = tensor_gens.gen_softmax_tens(l2_buffer, SHType.fp32, [True, True], need_tiling=True)[0]
                softmax_kn = self.kp.gen_kernel(NodeType.SoftMax, softmax_tens, name='softmax')
                self.kp.set_barrier(softmax_kn, [10], [8])
                job._fn(softmax_kn)

                matmul2_tens = tensor_gens.gen_mm2_tens(l2_buffer, [True, True])
                matmul2_kn = self.kp.gen_kernel(NodeType.Gemm, matmul2_tens[0], name='matmul2')
                self.kp.set_barrier(matmul2_kn, [12], [7, 10])
                self.kp.set_kn_attrs(matmul2_kn, self.ka.gen_matmul_2_attrs())
                job._fn(matmul2_kn)

                store_tens = tensor_gens.gen_store_tens(l2_buffer['store_i_addr'], True, True)
                store_kn = self.kp.gen_kernel('WDMA', store_tens, name='store')
                self.kp.set_barrier(store_kn, [13], [12])
                job._fn(store_kn)

                job.scalar_wait(False, [13])
        job.scalar_set(self.sbarrier)
        return job


class MLAScheduler(object):

    def __init__(self, i_list, sbarrier, wbarrier, attrs) -> None:
        self.ka = KernelAdapter(i_list)
        self.kp = KernelPool(None)
        self.sbarrier = sbarrier
        self.wbarrier = wbarrier
        self.attrs = attrs

    def forward(self, tensor_gens, sch_info, var_limit):
        ...


class PrefillMLAScheduler(MLAScheduler):

    def __init__(self, i_list, sbarrier, wbarrier, attrs) -> None:
        super().__init__(i_list, sbarrier, wbarrier, attrs)

    def tiny_forward(self, tensor_gens, var_limit, loc_map, head_no):
        job = SHJob()
        M = tensor_gens.rc.var_list[0]
        lid = Var('lid', dtype=SHType.int32)
        with job._if(M <= var_limit):
            load_nope_q_kn = tensor_gens.gen_load_nope_q_kn(loc_map, SplitMode.NORMAL, head_no=head_no)
            self.kp.set_barrier(load_nope_q_kn, [0], [])
            job._fn(load_nope_q_kn)
            with job._if(lid == 0):
                prefill_kv_idx_addr = tensor_gens.i_list[5].addr

                ld_latent_idx_kn = tensor_gens.gen_load_kv_idx_kn(5, prefill_kv_idx_addr, tensor_gens.rc.normal_vars[0] // 16)
                self.kp.set_kn_attrs(ld_latent_idx_kn, self.ka.gen_fill_param_attrs())
                self.kp.set_barrier(ld_latent_idx_kn, [1], [])
                job._fn(ld_latent_idx_kn)

                load_latent_kv_kn = tensor_gens.gen_load_latent_kv_kn(loc_map, SplitMode.NORMAL)
                self.kp.set_kn_attrs(load_latent_kv_kn, self.ka.gen_gather_attrs())
                self.kp.set_barrier(load_latent_kv_kn, [2], [1])
                job._fn(load_latent_kv_kn)

                noc_latent_kv_kn = tensor_gens.gen_noc_latent_kv_kn(loc_map, SplitMode.NORMAL)
                self.kp.set_barrier(noc_latent_kv_kn, [3], [2], [8], [7], addr_id=6)
                job._fn(noc_latent_kv_kn)

                nope_mm1_kn = tensor_gens.gen_nope_mm1_kn(loc_map, SplitMode.NORMAL, SplitMode.NORMAL)
                self.kp.set_kn_attrs(nope_mm1_kn, self.ka.gen_matmul_1_attrs(False, False))
                self.kp.set_barrier(nope_mm1_kn, [4], [0, 3])
                job._fn(nope_mm1_kn)

            with job._else():
                job.set_scalar_addr_id(5)
                job.scalar_set_inter_barrier([7])

                nope_mm1_kn = tensor_gens.gen_nope_mm1_kn(loc_map, SplitMode.NORMAL, SplitMode.NORMAL)
                self.kp.set_kn_attrs(nope_mm1_kn, self.ka.gen_matmul_1_attrs(False, False))
                self.kp.set_barrier(nope_mm1_kn, [4], [0], [], [8], addr_id=0)
                job._fn(nope_mm1_kn)

            job.scalar_wait(False, [4])
            load_rope_q_kn = tensor_gens.gen_load_rope_q_kn(loc_map, SplitMode.NORMAL, head_no=head_no)
            self.kp.set_barrier(load_rope_q_kn, [5], [])
            job._fn(load_rope_q_kn)

            with job._if(lid == 0):
                prefill_pe_idx_addr = tensor_gens.i_list[6].addr

                load_rope_k_idx_kn = tensor_gens.gen_load_kv_idx_kn(6, prefill_pe_idx_addr, tensor_gens.rc.normal_vars[0] // 16)
                self.kp.set_kn_attrs(load_rope_k_idx_kn, self.ka.gen_fill_param_attrs())
                self.kp.set_barrier(load_rope_k_idx_kn, [6], [])
                job._fn(load_rope_k_idx_kn)

                load_rope_k_kn = tensor_gens.gen_load_rope_k_kn(loc_map, SplitMode.NORMAL)
                self.kp.set_kn_attrs(load_rope_k_kn, self.ka.gen_gather_attrs())
                self.kp.set_barrier(load_rope_k_kn, [7], [6])
                job._fn(load_rope_k_kn)

                noc_rope_k_kn = tensor_gens.gen_noc_rope_k_kn(loc_map, SplitMode.NORMAL)
                self.kp.set_barrier(noc_rope_k_kn, [8], [7], [10], [9], addr_id=6)
                job._fn(noc_rope_k_kn)

                rope_mm1_kn = tensor_gens.gen_rope_mm1_kn(loc_map, SplitMode.NORMAL, SplitMode.NORMAL)
                self.kp.set_kn_attrs(rope_mm1_kn, self.ka.gen_matmul_1_attrs(False, False))
                self.kp.set_barrier(rope_mm1_kn, [9], [5, 8])
                job._fn(rope_mm1_kn)

            with job._else():
                job.set_scalar_addr_id(5)
                job.scalar_set_inter_barrier([9])

                rope_mm1_kn = tensor_gens.gen_rope_mm1_kn(loc_map, SplitMode.NORMAL, SplitMode.NORMAL)

                self.kp.set_kn_attrs(rope_mm1_kn, self.ka.gen_matmul_1_attrs(False, False))
                self.kp.set_barrier(rope_mm1_kn, [9], [5], [], [10], addr_id=0)
                job._fn(rope_mm1_kn)

            job.scalar_wait(False, [9])
            add_score_kn = tensor_gens.gen_add_score_kn(loc_map, SplitMode.NORMAL, SplitMode.NORMAL)  #0
            self.kp.set_barrier(add_score_kn, [], [])
            job._fn(add_score_kn)

            muls_score_kn = tensor_gens.gen_muls_kn(loc_map, SplitMode.NORMAL, SplitMode.NORMAL, scale=self.attrs['softmax_scale'])  #1
            self.kp.set_barrier(muls_score_kn, [10], [])
            job._fn(muls_score_kn)

            load_mask_kn = tensor_gens.gen_load_mask_kn(loc_map, SplitMode.NORMAL, SplitMode.NORMAL)  #2
            self.kp.set_barrier(load_mask_kn, [11], [10])
            job._fn(load_mask_kn)

            add_mask_kn = tensor_gens.gen_add_mask_kn(loc_map, SplitMode.NORMAL, SplitMode.NORMAL)  #0
            self.kp.set_barrier(add_mask_kn, [], [11])
            job._fn(add_mask_kn)

            softmax_kn = tensor_gens.gen_softmax_kn(loc_map, SplitMode.NORMAL, SplitMode.NORMAL)  #1
            self.kp.set_barrier(softmax_kn, [12], [])
            job._fn(softmax_kn)

            tranpose_v_kn = tensor_gens.gen_tranpose_v_kn(loc_map, SplitMode.NORMAL)
            self.kp.set_barrier(tranpose_v_kn, [0], [12])
            job._fn(tranpose_v_kn)

            mm2_kn = tensor_gens.gen_mm2_kn(loc_map, SplitMode.NORMAL, SplitMode.NORMAL)
            self.kp.set_kn_attrs(mm2_kn, self.ka.gen_matmul_2_attrs(False))
            self.kp.set_barrier(mm2_kn, [14], [0])
            job._fn(mm2_kn)

            store_kn = tensor_gens.gen_store_kn(loc_map, SplitMode.NORMAL, head_no=head_no)
            self.kp.set_barrier(store_kn, [1], [14])
            job._fn(store_kn)

            job.scalar_wait(False, [1])

        return job

    def forward(self, tensor_gens, sch_info, var_limit):
        job = SHJob()
        head_no = Var('head_no', dtype=SHType.int32)
        lid = Var('lid', dtype=SHType.int32)
        times = (tensor_gens.i_list[0].shape[1] * tensor_gens.i_list[0].shape[-1]) // self.attrs['kv_lora_rank']
        with job._if(lid == 0):
            job.set_inter_barrier_semaphore(7, self.attrs['tile_num'] - 1)
            job.set_inter_barrier_semaphore(9, self.attrs['tile_num'] - 1)
        with job._for(head_no, 0, head_no < times, 1):
            if sch_info.tiling_mode == Tiling.TINY:
                job._job(self.tiny_forward(tensor_gens, var_limit, sch_info.l2_attr['l2_alloc'], head_no))
            else:
                raise NotImplementedError
        with job._if(lid == 0):
            job.set_inter_barrier_semaphore(7, 1)
            job.set_inter_barrier_semaphore(9, 1)
        return job


class DecodeMLAScheduler(MLAScheduler):

    def __init__(self, i_list, sbarrier, wbarrier, attrs) -> None:
        super().__init__(i_list, sbarrier, wbarrier, attrs)

    def var_init(self, job, loop_no, batch_no, tensor_gens):
        kv_idx = tensor_gens.i_list[5].addr + (4 * batch_no + loop_no) * 4
        pe_idx = tensor_gens.i_list[6].addr + (4 * batch_no + loop_no) * 4
        valid_0 = Var(f'valid_{batch_no}', dtype=SHType.int32)
        valid_4 = Var(f'valid_{4 + batch_no}', dtype=SHType.int32)
        valid_8 = Var(f'valid_{8 + batch_no}', dtype=SHType.int32)
        valid_12 = Var(f'valid_{12 + batch_no}', dtype=SHType.int32)
        job._gen_ptr_assign(valid_0, tensor_gens.i_list[7].var, (batch_no + loop_no))
        job._gen_ptr_assign(valid_4, tensor_gens.i_list[7].var, (4 + batch_no + loop_no))
        job._gen_ptr_assign(valid_8, tensor_gens.i_list[7].var, (8 + batch_no + loop_no))
        job._gen_ptr_assign(valid_12, tensor_gens.i_list[7].var, (12 + batch_no + loop_no))
        # valid_0 = tensor_gens.i_list[7].addr + (batch_no + loop_no)
        # valid_4 = tensor_gens.i_list[7].addr + (4 + batch_no + loop_no)
        # valid_8 = tensor_gens.i_list[7].addr + (8 + batch_no + loop_no)
        # valid_12 = tensor_gens.i_list[7].addr + (12 + batch_no + loop_no)
        return kv_idx, pe_idx, valid_0, valid_4, valid_8, valid_12

    def gen_mask_kn(self, tensor_gen, loc_map, valid_len, past_len, barriers, core_id=0):
        mask_tens = tensor_gen.gen_mask(loc_map, past_len, core_id)
        mask_kn = self.kp.gen_kernel('TDMA', mask_tens, name=f'mask_{core_id}')
        self.kp.set_kn_attrs(mask_kn, self.ka.gen_mask_attrs(valid_len + 1, 0, valid_len + 1))
        self.kp.set_barrier(mask_kn, barriers[0], barriers[1])
        return mask_kn

    def tiny_forward(self, tensor_gens, past_kv_len, loc_map, kv_idx, pe_idx, core, batch_no):
        job = SHJob()
        lid = Var('lid', dtype=SHType.int32)
        with job._if(lid == 0):
            ld_latent_idx_kn = tensor_gens.gen_load_kv_idx_kn(5, kv_idx, past_kv_len)
            self.kp.set_kn_attrs(ld_latent_idx_kn, self.ka.gen_fill_param_attrs())
            self.kp.set_barrier(ld_latent_idx_kn, [1], [3])
            job._fn(ld_latent_idx_kn)

            load_latent_kv_kn = tensor_gens.gen_load_latent_kv_kn(loc_map, SplitMode.NORMAL, past_kv_len)
            self.kp.set_kn_attrs(load_latent_kv_kn, self.ka.gen_gather_attrs())
            self.kp.set_barrier(load_latent_kv_kn, [2], [1])
            job._fn(load_latent_kv_kn)

            load_rope_k_idx_kn = tensor_gens.gen_load_kv_idx_kn(6, pe_idx, past_kv_len)
            self.kp.set_kn_attrs(load_rope_k_idx_kn, self.ka.gen_fill_param_attrs())
            self.kp.set_barrier(load_rope_k_idx_kn, [3], [])
            job._fn(load_rope_k_idx_kn)

            load_rope_k_kn = tensor_gens.gen_load_rope_k_kn(loc_map, SplitMode.NORMAL, past_kv_len)
            self.kp.set_kn_attrs(load_rope_k_kn, self.ka.gen_gather_attrs())
            self.kp.set_barrier(load_rope_k_kn, [4], [3])
            job._fn(load_rope_k_kn)

            noc_latent_kv_kn = tensor_gens.gen_noc_latent_kv_kn(loc_map, SplitMode.NORMAL, past_kv_len)
            self.kp.set_barrier(noc_latent_kv_kn, [5], [2], [8], [7], addr_id=6)
            job._fn(noc_latent_kv_kn)

            nope_mm1_kn = tensor_gens.gen_nope_mm1_kn(loc_map, SplitMode.NORMAL, SplitMode.NORMAL, core, past_kv_len, batch_no)
            self.kp.set_barrier(nope_mm1_kn, [], [5])
            self.kp.set_kn_attrs(nope_mm1_kn, self.ka.gen_matmul_1_attrs(False, False))
            job._fn(nope_mm1_kn)

            noc_rope_k_kn = tensor_gens.gen_noc_rope_k_kn(loc_map, SplitMode.NORMAL, past_kv_len)
            self.kp.set_barrier(noc_rope_k_kn, [6], [4], [10], [9], addr_id=6)
            job._fn(noc_rope_k_kn)

            rope_mm1_kn = tensor_gens.gen_rope_mm1_kn(loc_map, SplitMode.NORMAL, SplitMode.NORMAL, core, past_kv_len, batch_no)
            self.kp.set_kn_attrs(rope_mm1_kn, self.ka.gen_matmul_1_attrs(False, False))
            self.kp.set_barrier(rope_mm1_kn, [7], [6])
            job._fn(rope_mm1_kn)

        with job._else():
            job.set_scalar_addr_id(5)
            job.scalar_set_inter_barrier([7])

            nope_mm1_kn = tensor_gens.gen_nope_mm1_kn(loc_map, SplitMode.NORMAL, SplitMode.NORMAL, core, past_kv_len, batch_no)
            self.kp.set_kn_attrs(nope_mm1_kn, self.ka.gen_matmul_1_attrs(False, False))
            self.kp.set_barrier(nope_mm1_kn, [4], [3], [], [8], addr_id=0)
            job._fn(nope_mm1_kn)

            job.scalar_set_inter_barrier([9])

            rope_mm1_kn = tensor_gens.gen_rope_mm1_kn(loc_map, SplitMode.NORMAL, SplitMode.NORMAL, core, past_kv_len, batch_no)
            self.kp.set_kn_attrs(rope_mm1_kn, self.ka.gen_matmul_1_attrs(False, False))
            self.kp.set_barrier(rope_mm1_kn, [7], [4], [], [10], addr_id=0)
            job._fn(rope_mm1_kn)

        add_score_kn = tensor_gens.gen_add_score_kn(loc_map, SplitMode.NORMAL, SplitMode.NORMAL, core, past_kv_len)
        self.kp.set_barrier(add_score_kn, [], [7])
        job._fn(add_score_kn)

        muls_score_kn = tensor_gens.gen_muls_kn(loc_map, SplitMode.NORMAL, SplitMode.NORMAL, self.attrs['softmax_scale'], core, past_kv_len)
        self.kp.set_barrier(muls_score_kn, [9], [])
        job._fn(muls_score_kn)

        add_mask_kn = tensor_gens.gen_add_mask_kn(loc_map, SplitMode.NORMAL, SplitMode.NORMAL, core, past_kv_len)
        self.kp.set_barrier(add_mask_kn, [], [])
        job._fn(add_mask_kn)

        softmax_kn = tensor_gens.gen_softmax_kn(loc_map, SplitMode.NORMAL, SplitMode.NORMAL, core, past_kv_len)
        self.kp.set_barrier(softmax_kn, [8], [])
        job._fn(softmax_kn)

        tranpose_v_kn = tensor_gens.gen_tranpose_v_kn(loc_map, SplitMode.NORMAL, past_kv_len)
        self.kp.set_barrier(tranpose_v_kn, [10], [9])
        job._fn(tranpose_v_kn)

        mm2_kn = tensor_gens.gen_mm2_kn(loc_map, SplitMode.NORMAL, SplitMode.NORMAL, core, past_kv_len, batch_no)
        self.kp.set_kn_attrs(mm2_kn, self.ka.gen_matmul_2_attrs(False))
        self.kp.set_barrier(mm2_kn, [11], [8, 10])
        job._fn(mm2_kn)

        job.scalar_wait(False, [11])
        if batch_no == 3 and core == 3:
            job.scalar_set([14])
        return job

    def forward(self, tensor_gens, sch_info, var_limit):
        job = SHJob()
        loop_no = Var("loop_no", dtype=SHType.int32)
        head_no = Var('head_no', dtype=SHType.int32)
        lid = Var('lid', dtype=SHType.int32)
        mini_batch = 16
        decode_batch = tensor_gens.i_list[0].shape[-2]
        loc_map = sch_info.l2_attr['l2_alloc']
        with job._if(lid == 0):
            job.set_inter_barrier_semaphore(7, self.attrs['tile_num'] - 1)
            job.set_inter_barrier_semaphore(9, self.attrs['tile_num'] - 1)
        base_offset = Var('batch_offset', dtype=SHType.int32)
        job._var_init(base_offset.label, SHType.int32, 0)
        addr_offset = 0
        times = tensor_gens.i_list[0].shape[1] * tensor_gens.i_list[0].shape[-1] // self.attrs['kv_lora_rank']
        with job._for(loop_no, 0, loop_no < decode_batch, mini_batch):
            with job._for(head_no, 0, head_no < times, 1):
                load_nope_q_kn = tensor_gens.gen_load_nope_q_kn(loc_map, SplitMode.NORMAL, head_no=head_no)
                self.kp.set_barrier(load_nope_q_kn, [0], [])
                job._fn(load_nope_q_kn)

                dlt_nope_q_kn = tensor_gens.gen_dlt_feature_kn(loc_map['q_nope_addr'], loc_map['q_nope_real_addr'], 512)
                self.kp.set_barrier(dlt_nope_q_kn, [1], [0])
                job._fn(dlt_nope_q_kn)

                load_rope_q_kn = tensor_gens.gen_load_rope_q_kn(loc_map, SplitMode.NORMAL, head_no=head_no)
                self.kp.set_barrier(load_rope_q_kn, [2], [1])
                job._fn(load_rope_q_kn)

                rope_q_kn = tensor_gens.gen_dlt_feature_kn(loc_map['q_rope_addr'], loc_map['q_rope_real_addr'], 64)
                self.kp.set_barrier(rope_q_kn, [3], [2])
                job._fn(rope_q_kn)

                job.scalar_wait(False, [3])
                for t in range(mini_batch // L2.CORE_NUM):
                    # for t in range(1):
                    vars = self.var_init(job, loop_no, t, tensor_gens)
                    valids = vars[2:]
                    lens = [(valid + 16) // 16 for valid in valids]
                    offset = [0, lens[0], lens[1] + lens[0], lens[2] + lens[1] + lens[0]]
                    kv_idx, pe_idx = vars[:2]
                    kv_idx = tensor_gens.i_list[5].addr + (addr_offset * 4) + (base_offset)
                    pe_idx = tensor_gens.i_list[6].addr + (addr_offset * 4) + (base_offset)
                    addr_offset = addr_offset + lens[0] + lens[1] + lens[2] + lens[3]
                    for core in range(L2.CORE_NUM):
                        cur_kv_idx = kv_idx + offset[core] * 4
                        cur_pe_idx = pe_idx + offset[core] * 4
                        job._fn(self.gen_mask_kn(tensor_gens, loc_map, valids[core], lens[core], [[4], []], core))
                        job.scalar_wait(False, [4])
                        job.scalar_set([3])
                        job._job(self.tiny_forward(tensor_gens, lens[core], loc_map, cur_kv_idx, cur_pe_idx, core, t))

                store_kn = tensor_gens.gen_store_kn(loc_map, SplitMode.NORMAL, head_no=head_no)
                self.kp.set_barrier(store_kn, [13], [14])
                job._fn(store_kn)

                job.scalar_wait(False, [13])
                with job._if(head_no == (times - 1)):
                    job._var_assgin(base_offset.label, str(addr_offset * 4))

        with job._if(lid == 0):
            job.set_inter_barrier_semaphore(7, 1)
            job.set_inter_barrier_semaphore(9, 1)
        return job
