from AGOPS.utility import SHJob, Var, SHType, BufferType, L2
from AGOPS.operator_compiler.task.tensor.tensor_base import BarrierManager
from AGOPS.operator_compiler.kernel import KlRDMA, KlWDMA, ConvKernel
from AGOPS.operator_compiler.task.tensor.conv.conv_elementary_task import ConvElemTask
import copy


class BroadcastConvElemTask(ConvElemTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)

    def lower(self):
        each_tile_in_list, _ = self.reduce_tile_map(self.tensor_in_list)
        each_tile_out_list, tile_num = self.reduce_tile_map(self.tensor_out_list)
        barrier_manager = BarrierManager(self.sbarrier + self.wbarrier)

        tensor_in_tensor = self.gen_buffer_tensor(each_tile_in_list[0], 0)
        tile0_tensor = tensor_in_tensor.clone(inter_addr_id=5)
        other_tile_tensor = tensor_in_tensor.clone(inter_addr_id=6, loc=BufferType.NOC_L2)
        tensor_out_tensor = each_tile_out_list[0].clone(addr=L2.L2_ADDR + L2.L2_SIZE // 2, loc=BufferType.L2, addr_generator=None)
        store_tensor = self.gen_buffer_tensor(each_tile_out_list[0], L2.L2_ADDR + L2.L2_SIZE // 2)

        tile0_load_kernel = KlRDMA("tile0_load_feature_tcm_to_l2")
        tile0_load_kernel.construct([each_tile_in_list[0]], [tensor_in_tensor])
        tile0_load_kernel.set_sbarrier(barrier_manager.aloc_inside_barrier(tile0_load_kernel.name))

        broadcast_kenel = KlWDMA("broadcast_feature_from_tile0_l2")
        broadcast_kenel.construct([tile0_tensor], [other_tile_tensor])
        broadcast_kenel.set_wbarrier(barrier_manager.inquire_inside_barrier(tile0_load_kernel.name))
        broadcast_kenel.set_sbarrier(barrier_manager.aloc_inside_barrier(broadcast_kenel.name))
        broadcast_kenel.set_head_addr_id(6)
        broadcast_kenel.set_inter_sbarrier(barrier_manager.aloc_inter_barrier(broadcast_kenel.name))

        tile0_tensor_kernel = ConvKernel("conv_compute")
        tile0_tensor_kernel.construct([tensor_in_tensor] + each_tile_in_list[1:], [tensor_out_tensor], self.attrs)
        tensor_kernel = copy.deepcopy(tile0_tensor_kernel)
        tile0_tensor_kernel.set_wbarrier(barrier_manager.inquire_inside_barrier(broadcast_kenel.name))
        tile0_tensor_kernel.set_sbarrier(barrier_manager.aloc_inside_barrier(tile0_tensor_kernel.name))

        tensor_kernel.set_inter_wbarrier(barrier_manager.inquire_inter_barrier(broadcast_kenel.name))
        tensor_kernel.set_sbarrier(barrier_manager.inquire_inside_barrier(tile0_tensor_kernel.name))
        tensor_kernel.set_head_addr_id(5)
        tensor_kernel.set_inter_sbarrier(barrier_manager.aloc_inter_barrier(tensor_kernel.name))

        store_kernel = KlWDMA("store_output_from_l2_to_tcm")
        store_kernel.construct([store_tensor], each_tile_out_list)
        store_kernel.set_wbarrier(barrier_manager.inquire_inside_barrier(tile0_tensor_kernel.name))
        store_kernel.set_sbarrier(self.sbarrier)

        job = SHJob()
        job.scalar_wait(False, self.wbarrier)
        lid = Var('lid', SHType.int32)
        with job._if(lid == 0):
            job._fn(tile0_load_kernel)
            job._fn(broadcast_kenel)
            job._fn(tile0_tensor_kernel)
            job.set_inter_barrier_semaphore(barrier_manager.inquire_inter_barrier(tensor_kernel.name)[0], tile_num - 1)
            job.scalar_wait(True, barrier_manager.inquire_inter_barrier(tensor_kernel.name))
            job.set_inter_barrier_semaphore(barrier_manager.inquire_inter_barrier(tensor_kernel.name)[0], 1)
        with job._else():
            job._fn(tensor_kernel)
        job._fn(store_kernel)
        return job

    def gen_buffer_tensor(self, tensor, buffer_addr):
        b, h, ch, w, c16 = tensor.shape
        if b == L2.CORE_NUM:
            stride = [[ch*w*c16*tensor.ele_bytes//L2.DMA_UNITS, h, b, 1],\
                [1, ch*w*c16*tensor.ele_bytes//L2.DMA_UNITS, L2.CORE_STRIDE//L2.DMA_UNITS, 0]]
        elif b == 1:
            if tensor.core_map.axis == -2:
                stride = [[w*c16*tensor.ele_bytes//L2.CORE_NUM//L2.DMA_UNITS, L2.CORE_NUM, ch*h*b, 1],\
                    [1,L2.CORE_STRIDE//L2.DMA_UNITS, w*c16*tensor.ele_bytes//L2.CORE_NUM//L2.DMA_UNITS, 0]]
            else:
                stride = None
        else:
            assert False
        return tensor.clone(addr=buffer_addr, strides=stride, loc=BufferType.L2, addr_generator=None)
