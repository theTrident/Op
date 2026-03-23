from AGOPS.operator_compiler.base import SHTask
from AGOPS.utility import SHTensor, L2, AddrGenerator, SHJob, SHType, Var, EngineName, Expr, BufferType
from AGOPS.config import USE_NNRTL
from AGOPS.operator_compiler.kernel import KlRDMA
from typing import List
from AGOPS.operator_compiler.task.tensor.gemm.gemm_elementary_task import GemmElemTask
from AGOPS.operator_compiler.task.tensor.gemm.full_collect_gemm_op import FullCollectGemmTask as LegacyFullCollectGemmTask
from AGOPS.operator_compiler.task.tensor.gemm.post_calculation_round_gemm_op import PostCalcRoundGemmTask

try:
    from AGOPS.operator_compiler.task.tensor_l.full_collect_gemm_op import (
        FullCollectGemmTask as NnrtLFullCollectGemmTask,
    )
except ImportError:
    NnrtLFullCollectGemmTask = None


class GemmTask(SHTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        if len(self.tensor_out_list[0].shape) == 5:
            self.tensor_in_list[0].shape = (self.tensor_in_list[0].shape[0], self.tensor_in_list[0].shape[1],
                                            self.tensor_in_list[0].shape[2] * self.tensor_in_list[0].shape[3], self.tensor_in_list[0].shape[4])
        if len(self.tensor_out_list[0].shape) == 5:
            self.tensor_out_list[0].shape = (self.tensor_out_list[0].shape[0], self.tensor_out_list[0].shape[1],
                                             self.tensor_out_list[0].shape[2] * self.tensor_out_list[0].shape[3], self.tensor_out_list[0].shape[4])
        if self.attrs["mode"] == "round":
            self.task = NocRoundGemmTask(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        elif self.attrs["mode"] == "full":
            if USE_NNRTL and NnrtLFullCollectGemmTask is not None:
                self.task = NnrtLFullCollectGemmTask(
                    name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address
                )
            else:
                self.task = LegacyFullCollectGemmTask(
                    name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address
                )
        elif self.attrs["mode"] == "out_round":
            self.task = PostCalcRoundGemmTask(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        else:
            assert False

    def lower(self):
        return self.task.lower()


class NocRoundGemmTask(SHTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)

    def lower(self):
        self.param_check()

        if "act_fn" in self.attrs:
            if 'use_lut' in self.attrs and self.attrs['use_lut'] == False:
                load_lut_kernel = None
            else:
                lut_tensor = self.tensor_in_list.pop(-1)
                shape = list(lut_tensor.shape[1:])
                lut_tensor = lut_tensor.clone(shape=shape, tile_map=None)
                lut_buffer_tensor = lut_tensor.clone(addr=0, loc=BufferType.LUT)
                load_lut_kernel = KlRDMA(f'load_lut_kernel_and_barrier_from_{self.wbarrier}_to_{self.sbarrier}')
                load_lut_kernel.construct([lut_tensor], [lut_buffer_tensor], {"rdma_mode": "broadcast"})
                load_lut_kernel.set_sbarrier(self.sbarrier)
        else:
            load_lut_kernel = None

        if "n_tile_len" in self.attrs:
            n_tile_len = self.attrs["n_tile_len"]
            n_tile_num = self.attrs["n_tile_num"]
        else:
            _, nh, _, _ = self.tensor_out_list[0].shape
            n_tile_num = 1
            if 'enable_gather_all' in self.attrs and self.attrs['enable_gather_all'] == True:
                n_tile_len = 1
            else:
                n_tile_len = nh

        m_tile_len, loop_times, m_odd_len = self.gen_tile_len(self.tensor_in_list[0], self.tensor_out_list[0], self.attrs, n_tile_len)
        elem_in_tensor, in_addr_generator = self.gen_elem_tensor(self.tensor_in_list[0], EngineName.rdma, 0, m_tile_len, tile_kh_num=n_tile_num)
        elem_out_tensor, out_addr_generator = self.gen_elem_tensor(self.tensor_out_list[0], EngineName.wdma, 0, m_tile_len, n_tile_len, n_tile_num)
        if 'enable_gather_all' in self.attrs and self.attrs['enable_gather_all'] == True:
            elem_out_tensor = elem_out_tensor.clone(shape=(self.tensor_out_list[0].shape[0], n_tile_num * n_tile_len, m_tile_len,
                                                           self.tensor_out_list[0].shape[-1]))
        tile_consts = self.tile_const(self.tensor_in_list[1:], self.attrs, n_tile_len, n_tile_num)
        elem_tasks = []
        for i in range(n_tile_num):
            elem_task = GemmElemTask(name=self.name + f"elem_{i}",
                                     tensor_in_list=[elem_in_tensor] + tile_consts[i],
                                     tensor_out_list=[elem_out_tensor],
                                     attrs=self.attrs,
                                     sbarrier=self.sbarrier,
                                     wbarrier=self.sbarrier)
            elem_tasks.append(elem_task)

        odd_in_tensor = self.gen_odd_tensor(self.tensor_in_list[0], in_addr_generator, m_odd_len)
        odd_out_tensor = self.gen_odd_tensor(self.tensor_out_list[0], out_addr_generator, m_odd_len, n_tile_len)
        if 'enable_gather_all' in self.attrs and self.attrs['enable_gather_all'] == True:
            odd_out_tensor = elem_out_tensor.clone(shape=(self.tensor_out_list[0].shape[0], n_tile_num * n_tile_len, m_odd_len,
                                                          self.tensor_out_list[0].shape[-1]))
        odd_tasks = []
        for i in range(n_tile_num):
            # odd_task = GemmElemTaskV2(name = self.name + "odd",
            odd_task = GemmElemTask(name=self.name + f"odd_{i}",
                                    tensor_in_list=[odd_in_tensor] + tile_consts[i],
                                    tensor_out_list=[odd_out_tensor],
                                    attrs=self.attrs,
                                    sbarrier=self.sbarrier,
                                    wbarrier=self.sbarrier)
            odd_tasks.append(odd_task)

        job = SHJob()
        job.scalar_wait(False, self.wbarrier)
        if load_lut_kernel:
            job._fn(load_lut_kernel)
        else:
            job.scalar_set(self.sbarrier)
        if self.vars_address:
            vars_list = self.search_vars()
            job.loading_variable(vars_list, self.vars_address)
        job.set_addr_generator(in_addr_generator)
        job.set_addr_generator(out_addr_generator)
        if 'enable_gather_all' in self.attrs and self.attrs['enable_gather_all'] == True:
            lid = Var('lid', dtype=SHType.int32)
            with job._if(lid == 0):
                job.set_inter_barrier_semaphore(14, 51)
        if isinstance(m_odd_len, Expr):
            i = Var("i", dtype=SHType.int32)
            with job._for(i, 0, i < loop_times, 1):
                for i in range(n_tile_num):
                    job._job(elem_tasks[i].lower())
            with job._if(m_odd_len > 0):
                for i in range(n_tile_num):
                    job._job(odd_tasks[i].lower())
        elif isinstance(m_odd_len, int):
            for _ in range(loop_times):
                for i in range(n_tile_num):
                    job._job(elem_tasks[i].lower())
            if m_odd_len > 0:
                for i in range(n_tile_num):
                    job._job(odd_tasks[i].lower())
        else:
            assert False
        if 'enable_gather_all' in self.attrs and self.attrs['enable_gather_all'] == True:
            with job._if(lid == 0):
                job.set_inter_barrier_semaphore(14, 1)
        return job

    def gen_elem_tensor(self, tensor: SHTensor, addr_generator_engine, addr_generator_id, elem_len=16, tile_kh_len=0, tile_kh_num=1):
        tile_num, kh, m, k16 = tensor.shape
        if tile_kh_num > 1:
            addr_length = [tile_kh_num, 65535]
            addr_stride = [tile_kh_len * m * k16 * tensor.ele_bytes, elem_len * k16 * tensor.ele_bytes]
            if tile_kh_len == 0:
                tile_kh_len = kh
        else:
            addr_length = [65535]
            addr_stride = [elem_len * k16 * tensor.ele_bytes]
            tile_kh_len = kh
        addr_generator = AddrGenerator(addr_generator_engine, addr_generator_id, tensor.addr, first_flag=1, length=addr_length, stride=addr_stride)
        elem_tensor = tensor.clone(name=tensor.name + '_elem',
                                   shape=(tile_num, tile_kh_len, elem_len, k16),
                                   addr=0,
                                   addr_generator=addr_generator,
                                   strides=[[elem_len * k16 * tensor.ele_bytes // L2.DMA_UNITS, tile_kh_len, 1, 1],
                                            [1, m * k16 * tensor.ele_bytes // L2.DMA_UNITS, 0, 0]])
        return elem_tensor, addr_generator

    def gen_odd_tensor(self, tensor, addr_generator, m_odd_len, tile_kh_len=0):
        tile_num, kh, m, k16 = tensor.shape
        if tile_kh_len == 0:
            tile_kh_len = kh
        if m_odd_len == m and (not isinstance(m, Expr)):
            strides = None
        else:
            strides = [[m_odd_len * k16 * tensor.ele_bytes // L2.DMA_UNITS, tile_kh_len, 1, 1], [1, m * k16 * tensor.ele_bytes // L2.DMA_UNITS, 0, 0]]
        odd_tensor = tensor.clone(name=tensor.name + '_elem',
                                  shape=(tile_num, tile_kh_len, m_odd_len, k16),
                                  addr=0,
                                  addr_generator=addr_generator,
                                  strides=strides)
        return odd_tensor

    def gen_tile_len(self, in_tensor: SHTensor, out_tensor: SHTensor, attrs, tile_n_len=0):
        tile_num, kh, m, kl = in_tensor.shape
        if isinstance(m, Expr):
            return 64, m // 64, m % 64
        _, nh, _, nl = out_tensor.shape
        if tile_n_len == 0:
            tile_n_len = nh
        m_tile_len = min(L2.L2_GROUP_SIZE * L2.CORE_NUM // (kh * kl * 2 * attrs['k_group']), L2.L2_GROUP_SIZE * L2.CORE_NUM // (tile_n_len * nl * 4))
        # n_tile_len = nh
        # n_tile_num = 1
        # if m_tile_len < 16:
        #     assert L2.L2_GROUP_SIZE * L2.CORE_NUM // (kh*kl*2*attrs['k_group']) >= 16
        #     while (L2.L2_GROUP_SIZE * L2.CORE_NUM  // (n_tile_len*nl*4)) < 16:
        #         assert n_tile_len % 2 == 0
        #         n_tile_len = n_tile_len // 2
        #         n_tile_num *= 2
        #         m_tile_len = min(L2.L2_GROUP_SIZE * L2.CORE_NUM // (kh*kl*2*attrs['k_group']), L2.L2_GROUP_SIZE * L2.CORE_NUM  // (n_tile_len*nl*4))
        m_tile_len = m_tile_len // 16 * 16
        loop_times = m // m_tile_len
        m_odd = m % m_tile_len
        return m_tile_len, loop_times, m_odd

    def tile_const(self, consts: List[SHTensor], attrs, n_tile_len, n_tile_num):
        tile_num, tile_k, nh, kh, n16, k16 = consts[0].shape
        assert tile_k % n_tile_num == 0
        tile_k = tile_k // n_tile_num
        tile_consts = []
        for i in range(n_tile_num):
            t_cons = []
            t_weight = consts[0].clone(shape=(tile_num, tile_k, n_tile_len, kh, n16, k16),
                                       addr=consts[0].addr + int(i * tile_k * n_tile_len * kh * n16 * k16 * consts[0].ele_bytes))
            t_cons.append(t_weight)
            if "bias" in attrs and attrs["bias"]:
                t_bias = consts[1].clone(shape=(tile_num, n_tile_len * n16), addr=consts[1].addr + i * n_tile_len * n16 * consts[1].ele_bytes)
                t_cons.append(t_bias)
            if "weight_quant_mode" in self.attrs and self.attrs["weight_quant_mode"]:
                t_param = consts[-1].clone(shape=(tile_num, tile_k, n_tile_len, kh),
                                           addr=consts[-1].addr + int(i * tile_k * n_tile_len * kh * consts[-1].ele_bytes))
                t_cons.append(t_param)
            tile_consts.append(t_cons)
        return tile_consts

    def param_check(self):
        if "weight_quant_mode" in self.attrs and self.attrs["weight_quant_mode"] == 1:
            assert self.tensor_in_list[1].dtype == SHType.int8 or self.tensor_in_list[1].dtype == SHType.int4, "Weight dtype error!"
        if "cast_type" in self.attrs:
            assert self.tensor_in_list[1].dtype == SHType.fp8
