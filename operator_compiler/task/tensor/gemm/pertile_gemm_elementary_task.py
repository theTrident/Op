from AGOPS.utility import SHJob, BufferType, L2
from AGOPS.operator_compiler.task.tensor.tensor_base import BarrierManager
from AGOPS.operator_compiler.kernel import KlRDMA, KlWDMA, GemmKernel
from AGOPS.operator_compiler.task.tensor.gemm.gemm_elementary_task import GemmElemTask


class PerTileGemmElemTask(GemmElemTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)

    def lower(self):
        each_tile_in_list, tile_num = self.reduce_tile_map(self.tensor_in_list)
        each_tile_out_list, _ = self.reduce_tile_map(self.tensor_out_list)
        barrier_manager = BarrierManager(self.sbarrier + self.wbarrier)

        tensor_in_tensor = self.gen_buffer_tensor(each_tile_in_list[0], 0)
        tensor_out_tensor = each_tile_out_list[0].clone(addr=L2.L2_ADDR + L2.L2_SIZE // 2, loc=BufferType.L2, addr_generator=None, strides=None)
        store_tensor = self.gen_buffer_tensor(each_tile_out_list[0], L2.L2_ADDR + L2.L2_SIZE // 2)

        load_kernel = KlRDMA("load_feature_tcm_to_l2")
        load_kernel.construct([each_tile_in_list[0]], [tensor_in_tensor])
        load_kernel.set_sbarrier(barrier_manager.aloc_inside_barrier(load_kernel.name))

        tensor_kernel = GemmKernel("gemm_compute")
        tensor_kernel.construct([tensor_in_tensor] + each_tile_in_list[1:], [tensor_out_tensor], self.attrs)
        tensor_kernel.set_wbarrier(barrier_manager.inquire_inside_barrier(load_kernel.name))
        tensor_kernel.set_sbarrier(barrier_manager.aloc_inside_barrier(tensor_kernel.name))

        store_kernel = KlWDMA("store_output_from_l2_to_tcm")
        store_kernel.construct([store_tensor], each_tile_out_list)
        store_kernel.set_wbarrier(barrier_manager.inquire_inside_barrier(tensor_kernel.name))
        store_kernel.set_sbarrier(self.sbarrier)

        job = SHJob()
        job.scalar_wait(False, self.wbarrier)
        job._fn(load_kernel)
        job._fn(tensor_kernel)
        job._fn(store_kernel)
        return job

    def gen_buffer_tensor(self, tensor, buffer_addr):
        stride = [[L2.CORE_NUM, tensor.size//L2.DMA_UNITS//L2.CORE_NUM, 1, 1], \
                [L2.CORE_STRIDE//L2.DMA_UNITS, 1, 0 ,0]]
        return tensor.clone(addr=buffer_addr, strides=stride, loc=BufferType.L2, addr_generator=None)
