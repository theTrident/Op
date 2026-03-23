from AGOPS.utility import SHTensor, L2, SHJob, SHType, Var, EngineName, Expr
from AGOPS.operator_compiler.kernel import SyncKernel
from AGOPS.operator_compiler.task.tensor.gemm.pertile_gemm_elementary_task import PerTileGemmElemTask
from AGOPS.operator_compiler.task.tensor.gemm.gemm_op import NocRoundGemmTask


class PerTileGemmTask(NocRoundGemmTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)

    def lower(self):
        self.param_check()

        sync_kernel = SyncKernel(f'sync_kernel_from_{self.wbarrier}_to_{self.sbarrier}')
        sync_kernel.construct([], [], {})
        sync_kernel.set_sbarrier(self.sbarrier)

        m_tile_len, loop_times, m_odd_len = self.gen_m_tile_len(self.tensor_in_list[0], self.tensor_out_list[0], self.attrs)
        elem_in_tensor, in_addr_generator = self.gen_elem_tensor(self.tensor_in_list[0], EngineName.rdma, 0, m_tile_len)
        elem_out_tensor, out_addr_generator = self.gen_elem_tensor(self.tensor_out_list[0], EngineName.wdma, 0, m_tile_len)
        elem_task = PerTileGemmElemTask(name=self.name + "elem",
                                        tensor_in_list=[elem_in_tensor] + self.tensor_in_list[1:],
                                        tensor_out_list=[elem_out_tensor],
                                        attrs=self.attrs,
                                        sbarrier=self.sbarrier,
                                        wbarrier=self.sbarrier)

        odd_in_tensor = self.gen_odd_tensor(self.tensor_in_list[0], in_addr_generator, m_odd_len)
        odd_out_tensor = self.gen_odd_tensor(self.tensor_out_list[0], out_addr_generator, m_odd_len)
        odd_task = PerTileGemmElemTask(name=self.name + "odd",
                                       tensor_in_list=[odd_in_tensor] + self.tensor_in_list[1:],
                                       tensor_out_list=[odd_out_tensor],
                                       attrs=self.attrs,
                                       sbarrier=self.sbarrier,
                                       wbarrier=self.sbarrier)

        job = SHJob()
        job.scalar_wait(False, self.wbarrier)
        job._fn(sync_kernel)
        if self.vars_address:
            vars_list = self.search_vars()
            job.loading_variable(vars_list, self.vars_address)
        job.set_addr_generator(in_addr_generator)
        job.set_addr_generator(out_addr_generator)
        if isinstance(m_odd_len, Expr):
            i = Var("i", dtype=SHType.int32)
            with job._for(i, 0, i < loop_times, 1):
                job._job(elem_task.lower())
            with job._if(m_odd_len > 0):
                job._job(odd_task.lower())
        elif isinstance(m_odd_len, int):
            # assert m_odd_len == 1
            for _ in range(loop_times):
                job._job(elem_task.lower())
            if m_odd_len > 0:
                job._job(odd_task.lower())
        else:
            assert False
        return job

    def gen_m_tile_len(self, in_tensor: SHTensor, out_tensor: SHTensor, attrs):
        tile_num, kh, m, kl = in_tensor.shape
        _, nh, _, nl = out_tensor.shape
        m_tile_len = min(L2.L2_GROUP_SIZE * L2.CORE_NUM // (kh * kl * 2), L2.L2_GROUP_SIZE * L2.CORE_NUM // (nh * nl * 4))
        assert m_tile_len > 16
        m_tile_len = m_tile_len // 16 * 16
        ####
        # m_tile_len = 16
        ####
        loop_times = m // m_tile_len
        m_odd = m % m_tile_len
        return m_tile_len, loop_times, m_odd
