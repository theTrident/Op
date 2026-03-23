from AGOPS.operator_compiler.base import SHTask
from AGOPS.utility import SHTensor, L2, SHJob, SHType, Var, BufferType
from AGOPS.operator_compiler.kernel import KlTDMA, SyncKernel
from typing import List
from AGOPS.operator_compiler.task.tensor.tensor_base import reduce_tile_map


class AllToAllMergeTask(SHTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None, work_space_list=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address, work_space_list)
        self.preprocess()

    def preprocess(self):
        ## reduce tile map
        self.each_tile_in_list: List[SHTensor] = reduce_tile_map(self.tensor_in_list)
        self.each_tile_out_list: List[SHTensor] = reduce_tile_map(self.tensor_out_list)
        self.attrs["tmp_addr"] = self.each_tile_out_list[1].addr

    def lower(self):
        lid = Var("lid", SHType.int32)
        tile_num, t, kh, rh, rl, kl = self.tensor_in_list[0].shape
        assert t == 1
        cur_tcm_tensor = self.each_tile_in_list[0].clone(name="cur_tcm_tensor",
                                                         addr=self.attrs["tmp_addr"] + lid * self.each_tile_in_list[0].size,
                                                         loc=BufferType.TCM,
                                                         shape=(t, rh, kh, rl, kl),
                                                         tcm_region=self.each_tile_out_list[0].tcm_region,
                                                         strides=[[rl * kl * self.each_tile_in_list[0].ele_bytes // L2.DMA_UNITS, rh, kh, 1],
                                                                  [
                                                                      1, kh * rl * kl * self.each_tile_in_list[0].ele_bytes // L2.DMA_UNITS,
                                                                      rl * kl * self.each_tile_in_list[0].ele_bytes // L2.DMA_UNITS, 0
                                                                  ]])
        cur_tile_tdma = KlTDMA("cur_tile_tdma")
        cur_tile_tdma.construct([self.each_tile_in_list[0]], [cur_tcm_tensor])
        cur_tile_tdma.set_wbarrier(self.wbarrier)
        cur_tile_tdma.set_sbarrier([1])

        broadcast_tcm_tensor = cur_tcm_tensor.clone(name="broadcast_tcm_tensor", inter_addr_id=6, loc=BufferType.NOC_TCM, strides=None)
        broadcast_tdma = KlTDMA("broadcast_tdma")
        broadcast_tdma.construct([cur_tcm_tensor.clone(strides=None)], [broadcast_tcm_tensor])
        broadcast_tdma.set_wbarrier([1])
        broadcast_tdma.set_head_addr_id(6)
        broadcast_tdma.set_inter_sbarrier([15])
        broadcast_tdma.set_sbarrier([2])

        first_copy_tensor = self.each_tile_out_list[0].clone(
            name="first_copy_tensor",
            shape=(lid, rh, kh, rl, kl),
            addr=self.attrs["tmp_addr"],
            loc=BufferType.TCM,
        )
        first_out_tensor = first_copy_tensor.clone(name="first_out_tensor",
                                                   addr=self.tensor_out_list[0].addr + (tile_num - lid) * broadcast_tcm_tensor.size)
        first_copy_tdma = KlTDMA("first_copy_tdma")
        first_copy_tdma.construct([first_copy_tensor], [first_out_tensor], {})
        first_copy_tdma.set_wbarrier([2])
        first_copy_tdma.set_inter_wbarrier([15])
        first_copy_tdma.set_sbarrier([3])

        first_sync_kernel = SyncKernel("first_sync_kernel")
        first_sync_kernel.construct([], [], {})
        first_sync_kernel.set_wbarrier([2])
        first_sync_kernel.set_inter_wbarrier([15])
        first_sync_kernel.set_sbarrier([3])

        second_copy_tensor = self.each_tile_out_list[0].clone(
            name="second_copy_tensor",
            shape=(tile_num - lid, rh, kh, rl, kl),
            addr=self.attrs["tmp_addr"] + lid * broadcast_tcm_tensor.size,
            loc=BufferType.TCM,
        )
        second_out_tensor = second_copy_tensor.clone(name="second_out_tensor", addr=self.tensor_out_list[0].addr)
        second_copy_tdma = KlTDMA("second_copy_tdma")
        second_copy_tdma.construct([second_copy_tensor], [second_out_tensor], {})
        second_copy_tdma.set_wbarrier([3])
        second_copy_tdma.set_sbarrier(self.sbarrier)

        job = SHJob()
        if self.vars_address:
            vars_list = self.search_vars()
            job.loading_variable(vars_list, self.vars_address)
        job._fn(cur_tile_tdma)
        job._fn(broadcast_tdma)
        with job._if(lid == 0):
            job._fn(first_sync_kernel)
        with job._else():
            job._fn(first_copy_tdma)
        job._fn(second_copy_tdma)
        return job
