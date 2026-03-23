from AGOPS.operator_compiler.base import SHTask
from AGOPS.utility import SHTensor, L2, SHJob, SHType, Var, EngineName, BufferType, Expr
from AGOPS.operator_compiler.kernel import KlRDMA
from AGOPS.operator_compiler.task.tensor.gemm.mlp_fused_elementary_task import MLPFusedElemTask
from AGOPS.operator_compiler.task.tensor.gemm.gemm_op import NocRoundGemmTask
from AGOPS.operator_compiler.task.tensor.gemm.full_collect_mlp_fused_gemm_op import FullCollectMlpFusedGemmTask


class MLPFusedGemmTask(SHTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        if self.attrs["mode"] == "round":
            self.task = NocRoundMLPFusedGemmTask(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        elif self.attrs["mode"] == "full":
            self.task = FullCollectMlpFusedGemmTask(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        else:
            assert False

    def lower(self):
        return self.task.lower()


class NocRoundMLPFusedGemmTask(NocRoundGemmTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)

    def lower(self):
        self.param_check()
        lut_tensor = self.tensor_in_list.pop(-1)
        lut_shape = list(lut_tensor.shape)
        lut_shape.pop(0)
        lut_tensor = lut_tensor.clone(shape=tuple(lut_shape), tile_map=None)
        lut_buffer_tensor = lut_tensor.clone(addr=0, loc=BufferType.LUT)
        load_lut_kernel = KlRDMA(f'load_lut_kernel_and_barrier_from_{self.wbarrier}_to_{self.sbarrier}')
        load_lut_kernel.construct([lut_tensor], [lut_buffer_tensor], {"rdma_mode": "broadcast"})
        ## TODO code gen add saclar wait barrier
        load_lut_kernel.set_sbarrier(self.sbarrier)

        if "n_tile_len" in self.attrs:
            n_tile_len = self.attrs["n_tile_len"]
            n_tile_num = self.attrs["n_tile_num"]
        else:
            _, nh, _, _ = self.tensor_out_list[0].shape
            n_tile_num = 1
            n_tile_len = nh

        m_tile_len, loop_times, m_odd_len = self.gen_tile_len(self.tensor_in_list[0], self.tensor_out_list[0], self.attrs, n_tile_len)
        elem_in_tensor, in_addr_generator = self.gen_elem_tensor(self.tensor_in_list[0], EngineName.rdma, 0, m_tile_len, tile_kh_num=n_tile_num)
        elem_out_tensor, out_addr_generator = self.gen_elem_tensor(self.tensor_out_list[0], EngineName.wdma, 0, m_tile_len, n_tile_len, n_tile_num)
        tile_consts = self.tile_const(self.tensor_in_list[1:], self.attrs, n_tile_len * 2, n_tile_num)
        elem_tasks = []
        for i in range(n_tile_num):
            elem_task = MLPFusedElemTask(name=self.name + "elem",
                                         tensor_in_list=[elem_in_tensor] + tile_consts[i],
                                         tensor_out_list=[elem_out_tensor],
                                         attrs=self.attrs,
                                         sbarrier=self.sbarrier,
                                         wbarrier=self.sbarrier)
            elem_tasks.append(elem_task)

        odd_in_tensor = self.gen_odd_tensor(self.tensor_in_list[0], in_addr_generator, m_odd_len)
        odd_out_tensor = self.gen_odd_tensor(self.tensor_out_list[0], out_addr_generator, m_odd_len, n_tile_len)
        odd_tasks = []
        for i in range(n_tile_num):
            odd_task = MLPFusedElemTask(name=self.name + "odd",
                                        tensor_in_list=[odd_in_tensor] + tile_consts[i],
                                        tensor_out_list=[odd_out_tensor],
                                        attrs=self.attrs,
                                        sbarrier=self.sbarrier,
                                        wbarrier=self.sbarrier)
            odd_tasks.append(odd_task)

        job = SHJob()
        job.scalar_wait(False, self.wbarrier)
        if self.vars_address:
            vars_list = self.search_vars()
            job.loading_variable(vars_list, self.vars_address)
        job.set_addr_generator(in_addr_generator)
        job.set_addr_generator(out_addr_generator)
        job._fn(load_lut_kernel)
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
        return job

    def gen_tile_len(self, in_tensor: SHTensor, out_tensor: SHTensor, attrs, tile_n_len=0):
        tile_num, kh, m, kl = in_tensor.shape
        _, nh, _, nl = out_tensor.shape
        if tile_n_len == 0:
            tile_n_len = nh
        m_tile_len = min(L2.L2_GROUP_SIZE * L2.CORE_NUM // (kh * kl * 2 * attrs['k_group']),
                         L2.L2_GROUP_SIZE * L2.CORE_NUM // (2 * tile_n_len * nl * 4))
        m_tile_len = m_tile_len // 16 * 16
        ####
        # m_tile_len = 16
        ####
        loop_times = m // m_tile_len
        m_odd = m % m_tile_len
        return m_tile_len, loop_times, m_odd
