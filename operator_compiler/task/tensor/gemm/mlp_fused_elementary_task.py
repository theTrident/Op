from AGOPS.utility import SHJob, Var, SHType, BracketExpr, SHTensor, ParallelDataMap, L2, BufferType, Expr
from AGOPS.operator_compiler.kernel import LutKernel, MulKernel, KlWDMA
from AGOPS.operator_compiler.task.tensor.tensor_base import BarrierManager
from AGOPS.operator_compiler.task.tensor.gemm.gemm_elementary_task import GemmElemTask
from AGOPS.operator_compiler.kernel import GemmKernel
from AGOPS.operator_compiler.task.tensor.gemm.schedule import GemmKernelManager, GemmL2BufferManager


class MLPFusedElemTask(GemmElemTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)

    def preprocess(self):
        ## gen_core_map
        m = list(self.tensor_in_list[0].shape)[-2]
        if isinstance(m, Expr):
            core_map = ParallelDataMap(-2, L2.CORE_NUM, list(range(L2.CORE_NUM)))
        elif m % 16 == 0:
            core_map = ParallelDataMap(-2, L2.CORE_NUM, list(range(L2.CORE_NUM)))
        else:
            core_map = ParallelDataMap(-2, 1, [0])
        self.tensor_in_list[0].core_map = core_map
        self.tensor_out_list[0].core_map = core_map

    def lower(self):
        each_tile_in_list, tile_num = self.reduce_tile_map(self.tensor_in_list)
        each_tile_out_list, _ = self.reduce_tile_map(self.tensor_out_list)
        each_tile_const_list, weight_addr_generator = self.gen_kernel_const(each_tile_in_list[1:])
        each_tile_mid_tile_tensor = self.gen_mid_buffer_tensor(each_tile_out_list[0])
        each_tile_in_list = [each_tile_in_list[0]] + each_tile_const_list
        barrier_manager = BarrierManager(self.sbarrier + self.wbarrier)
        buffer_manager = GemmL2BufferManager(self.attrs["k_group"])
        kernel_pool = GemmKernelManager(buffer_manager, barrier_manager, GemmKernel, self.attrs["k_group"])
        kernel_pool.construct(each_tile_in_list, [each_tile_mid_tile_tensor], self.attrs, self.sbarrier, [])
        # kernel_pool = KernelPool(each_tile_in_list, [each_tile_mid_tile_tensor], self.attrs, self.sbarrier, [])

        job = SHJob()
        job.scalar_wait(False, self.wbarrier)
        job.set_tensor_generator(weight_addr_generator)
        job._job(kernel_pool.get_load_job())
        job._fn(kernel_pool.get_first_write_kernel())
        job._fn(kernel_pool.get_write_kernel(2, False))
        job._fn(kernel_pool.get_first_tensor_kernel(False))
        job._fn(kernel_pool.get_write_kernel(3, True))
        job._fn(kernel_pool.get_tensor_kernel(1, True))

        j = Var("j", dtype=SHType.int32)
        # with job._for(j, 0, j < (tile_num // self.attrs["k_group"] - 4), 4):
        for i in range(0, tile_num // self.attrs["k_group"] - 4, 4):
            job._fn(kernel_pool.get_write_kernel(0, True))
            job._fn(kernel_pool.get_tensor_kernel(2, True))
            job._fn(kernel_pool.get_vector_kernel(1, False if i == 0 else True))

            job._fn(kernel_pool.get_write_kernel(1, True))
            job._fn(kernel_pool.get_tensor_kernel(3, True))
            job._fn(kernel_pool.get_vector_kernel(0, True))

            job._fn(kernel_pool.get_write_kernel(2, True))
            job._fn(kernel_pool.get_tensor_kernel(0, True))
            job._fn(kernel_pool.get_vector_kernel(1, True))

            job._fn(kernel_pool.get_write_kernel(3, True))
            job._fn(kernel_pool.get_tensor_kernel(1, True))
            job._fn(kernel_pool.get_vector_kernel(0, True))

        job._fn(kernel_pool.get_last_2_tensor_kernel(True))
        job._fn(kernel_pool.get_vector_kernel(1, True if tile_num > 4 else False))
        job._fn(kernel_pool.get_last_1_tensor_kernel(True))
        job._fn(kernel_pool.get_vector_kernel(0, True))
        job._fn(kernel_pool.get_last_vector_kernel(True))
        for ker in self.gen_last_kernels(each_tile_mid_tile_tensor, each_tile_out_list[0], self.sbarrier, self.sbarrier):
            job._fn(ker)
        return job

    def gen_mid_buffer_tensor(self, tensor: SHTensor):
        n, m, n16 = tensor.shape
        mid_tensor = tensor.clone(shape=(n * 2, m, n16), loc=BufferType.L2, strides=None)
        return mid_tensor

    def gen_last_kernels(self, in_tensor: SHTensor, out_tensor: SHTensor, sbarrier, wbarrier):
        lut_in_tensor = in_tensor.clone(shape=out_tensor.shape)
        lut_out_tensor = lut_in_tensor.clone(addr=lut_in_tensor.addr - L2.L2_GROUP_SIZE)
        lut_kernel = LutKernel("Swish_Kernel")
        lut_kernel.construct([lut_in_tensor], [lut_out_tensor], {})
        lut_kernel.set_sbarrier([1])
        lut_kernel.set_wbarrier(wbarrier)

        # TODO remove BracketExpr
        mul_in_tensor1 = in_tensor.clone(shape=out_tensor.shape, addr=BracketExpr(in_tensor.addr + out_tensor.size // out_tensor.core_map.tile_num))
        mul_out_tensor = lut_out_tensor.clone(addr=lut_out_tensor.addr - L2.L2_GROUP_SIZE, strides=None)
        mul_kernel = MulKernel("Mul_Kernel")
        mul_kernel.construct([mul_in_tensor1, lut_out_tensor], [mul_out_tensor], {})
        mul_kernel.set_sbarrier([2])
        mul_kernel.set_wbarrier([1])

        store_buffer_tensor = mul_out_tensor.clone(strides=[[L2.CORE_NUM, lut_out_tensor.size // L2.DMA_UNITS //
                                                             L2.CORE_NUM, 1, 1], [L2.CORE_STRIDE // L2.DMA_UNITS, 1, 0, 0]])
        store_kernel = KlWDMA("wdma_vec_write_1_to_tcm")
        store_kernel.construct([store_buffer_tensor], [out_tensor])
        store_kernel.set_wbarrier([2])
        store_kernel.set_sbarrier(sbarrier)

        return [lut_kernel, mul_kernel, store_kernel]
