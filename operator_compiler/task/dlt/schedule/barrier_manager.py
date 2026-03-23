from AGOPS.operator_compiler.kernel import SyncKernel
from AGOPS.utility import KernelName as KN


class Barrier(object):
    # yapf: disable
    def __init__(self,
                 sbarrier : list = [],
                 wbarrier : list = []) -> None:
        self.set  : list = sbarrier
        self.wait : list = wbarrier
        self.id   : int  = -1
        self.idx  : int  = 0
        self.pool : list = [i for i in range(1,13)]

    def next(self):
        self.id += 1
        self.idx = self.id % len(self.pool)
        return self.pool[self.idx]

    def __str__(self) -> str:
        s = '\n'
        s += f"barrier_pool     : {self.pool} \n"
        s += f"current_barrier  : {self.pool[self.idx]}\n"
        s += f"id               : {self.id}\n"
        s += f"idx              : {self.idx}\n"
        return s
    # yapf: enable


class BarrierManager(object):

    def __init__(self, kernel_block, rest_block=None) -> None:
        self.kernel_block = kernel_block
        self.rest_block = rest_block

    def make(self):
        barrier = Barrier()
        kblock = self.kernel_block
        kblock.set_barrier(KN.Common.rdma_x, KN.Common.dlt, [barrier.next()])
        kblock.set_barrier(KN.Common.dlt, KN.Common.wdma, [barrier.next()])
        return kblock

    def set_sync(self, sbarrier, wbarrier):
        sync_kernel = SyncKernel(f'sync_kernel_from_{wbarrier}_to_{sbarrier}')
        sync_kernel.construct([], [], {})
        if sbarrier is not None:
            sync_kernel.set_sbarrier(sbarrier)
        if wbarrier is not None:
            sync_kernel.set_wbarrier(wbarrier)
        return sync_kernel

    def single_pipeline(self, sbarrier, wbarrier=None):
        loops_block = self.kernel_block
        rest_block = self.rest_block

        if sbarrier is None:
            assert False, "sbarrier is None !"
        else:
            loops_barrier = sbarrier

        loops_block.kernels[list(loops_block.kernels.keys())[-1]].sbarrier.extend(loops_barrier)
        loops_block.kernels[list(loops_block.kernels.keys())[0]].wbarrier.extend(loops_barrier)

        if rest_block is not None:
            rest_block.kernels[list(loops_block.kernels.keys())[-1]].sbarrier.extend(loops_barrier)
            rest_block.kernels[list(loops_block.kernels.keys())[0]].wbarrier.extend(loops_barrier)
        else:
            rest_block = loops_block

        sync_kernel = self.set_sync(sbarrier, wbarrier)

        return loops_block, rest_block, sync_kernel


class RopeQPrefBarriers(BarrierManager):

    def __init__(self, kernel_block, rest_block=None) -> None:
        super().__init__(kernel_block, rest_block)

    def make(self):
        barrier = Barrier()
        kblock = self.kernel_block
        dlt_cos_last = KN.Rope.dlt_cos
        for key in kblock.kernels.keys():
            if KN.Rope.rdma_x in key:
                rdma_x_last = key
            if KN.Rope.rdma_cos in key:
                rdma_cos_last = key
            if KN.Rope.rdma_sin in key:
                rdma_sin_last = key
            if KN.Rope.dlt_cos in key:
                dlt_cos_last = key
            if KN.Rope.dlt_sin in key:
                dlt_sin_last = key
        for key in kblock.kernels.keys():
            if KN.Rope.dlt_cos in key:
                dlt_cos_first = key
                break
        for key in kblock.kernels.keys():
            if KN.Rope.dlt_sin in key:
                dlt_sin_first = key
                break

        kblock.set_barrier(rdma_x_last, KN.Rope.dlt_x1, [barrier.next()])
        kblock.set_barrier(rdma_x_last, KN.Rope.dlt_x, [barrier.next()])
        if dlt_cos_last in kblock.kernels.keys():
            kblock.set_barrier(rdma_cos_last, dlt_cos_first, [barrier.next()])
            kblock.set_barrier(rdma_sin_last, dlt_sin_first, [barrier.next()])
            kblock.set_barrier(dlt_cos_last, KN.Rope.mul_l_1, [barrier.next()])
            kblock.set_barrier(dlt_sin_last, KN.Rope.mul_r_1, [barrier.next()])
            kblock.set_barrier(dlt_sin_last, KN.Rope.rope_compute, [barrier.next()])
        else:
            kblock.set_barrier(rdma_cos_last, KN.Rope.mul_l_1, [barrier.next()])
            kblock.set_barrier(rdma_sin_last, KN.Rope.mul_r_1, [barrier.next()])
            kblock.set_barrier(KN.Rope.dlt_x1, KN.Rope.mul_l_1, [barrier.next()])
            kblock.set_barrier(KN.Rope.dlt_x2, KN.Rope.mul_l_2, [barrier.next()])
            kblock.set_barrier(KN.Rope.dlt_x, KN.Rope.rope_compute, [barrier.next()])
            kblock.set_barrier(rdma_cos_last, KN.Rope.rope_compute, [barrier.next()])
            kblock.set_barrier(rdma_sin_last, KN.Rope.rope_compute, [barrier.next()])

        kblock.set_barrier(KN.Rope.rope_compute, KN.Rope.dlt_trans, [barrier.next()])
        kblock.set_barrier(KN.Rope.add, KN.Rope.dlt_trans, [barrier.next()])
        kblock.set_barrier(KN.Rope.dlt_trans, KN.Rope.wdma_x_pref, [barrier.next()])
        return kblock


class RopeQDcodBarriers(BarrierManager):

    def __init__(self, kernel_block, rest_block=None) -> None:
        super().__init__(kernel_block, rest_block)

    def make(self):
        barrier = Barrier()
        kblock = self.kernel_block
        for key in kblock.kernels.keys():
            if KN.Rope.rdma_x in key:
                rdma_x_last = key
            if KN.Rope.rdma_cos_core in key:
                rdma_cos_last = key
            if KN.Rope.rdma_sin_core in key:
                rdma_sin_last = key
        for key in kblock.kernels.keys():
            if KN.Rope.wdma_x in key:
                wdma_x_first = key
                break
        # M16
        kblock.set_barrier(rdma_x_last, KN.Rope.dlt_x, [barrier.next()])
        kblock.set_barrier(rdma_x_last, KN.Rope.dlt_x1, [barrier.next()])
        kblock.set_barrier(KN.Rope.add, KN.Rope.dlt_trans, [barrier.next()])
        kblock.set_barrier(KN.Rope.rope_compute, KN.Rope.dlt_trans, [barrier.next()])
        kblock.set_barrier(KN.Rope.dlt_trans, wdma_x_first, [barrier.next()])
        # M0
        kblock.set_barrier(KN.Rope.rdma_x1_core3, KN.Rope.mul_l_1, [barrier.next()])
        kblock.set_barrier(KN.Rope.rdma_x2_core3, KN.Rope.mul_l_2, [barrier.next()])
        # kblock.set_barrier(KN.Rope.dlt_trans, KN.Rope.wdma_x_core1,
        #                    [barrier.next()])
        # M2
        kblock.set_barrier(KN.Embed.rdma_ids, rdma_cos_last, [barrier.next()])
        kblock.set_barrier(KN.Embed.rdma_ids, rdma_sin_last, [barrier.next()])
        if KN.Rope.dlt_sin not in kblock.kernels.keys():
            kblock.set_barrier(rdma_cos_last, KN.Rope.rope_compute, [barrier.next()])
            kblock.set_barrier(rdma_sin_last, KN.Rope.rope_compute, [barrier.next()])
            kblock.set_barrier(rdma_cos_last, KN.Rope.mul_l_1, [barrier.next()])
            kblock.set_barrier(rdma_sin_last, KN.Rope.mul_r_1, [barrier.next()])
            kblock.set_barrier(KN.Rope.dlt_x, KN.Rope.rope_compute, [barrier.next()])
            kblock.set_barrier(KN.Rope.dlt_x1, KN.Rope.mul_l_1, [barrier.next()])
            kblock.set_barrier(KN.Rope.dlt_x2, KN.Rope.mul_l_2, [barrier.next()])
        else:  # M1 M6
            kblock.set_barrier(rdma_cos_last, KN.Rope.dlt_cos, [barrier.next()])
            kblock.set_barrier(rdma_sin_last, KN.Rope.dlt_sin, [barrier.next()])
            kblock.set_barrier(KN.Rope.dlt_cos, KN.Rope.mul_l_1, [barrier.next()])
            kblock.set_barrier(KN.Rope.dlt_sin, KN.Rope.mul_r_1, [barrier.next()])
            kblock.set_barrier(KN.Rope.dlt_sin, KN.Rope.rope_compute, [barrier.next()])
        return kblock


class RopeKTokenPrefBarriers(BarrierManager):

    def __init__(self, kernel_block, rest_block=None) -> None:
        super().__init__(kernel_block, rest_block)

    def make(self):
        barrier = Barrier()
        kblock = self.kernel_block
        for key in kblock.kernels.keys():
            if KN.Rope.dlt_cos in key:
                dlt_cos_first = key
                break
            else:
                dlt_cos_first = KN.Rope.dlt_cos
        for key in kblock.kernels.keys():
            if KN.Rope.dlt_sin in key:
                dlt_sin_first = key
                break
            else:
                dlt_sin_first = KN.Rope.dlt_sin
        for key in kblock.kernels.keys():
            if KN.Rope.rdma_cos in key:
                rdma_cos = key
                break
            else:
                key = KN.Rope.rdma_cos
        for key in kblock.kernels.keys():
            if KN.Rope.rdma_sin in key:
                rdma_sin = key
                break
            else:
                key = KN.Rope.rdma_sin

        kblock.set_barrier(KN.Embed.rdma_ids, rdma_cos, [barrier.next()])

        kblock.set_barrier(KN.Rope.rdma_x, KN.Rope.dlt_x1, [barrier.next()])
        kblock.set_barrier(KN.Rope.rdma_x, KN.Rope.dlt_x, [barrier.next()])
        if KN.Rope.dlt_cos in kblock.kernels.keys():
            kblock.set_barrier(rdma_cos, dlt_cos_first, [barrier.next()])
            kblock.set_barrier(rdma_sin, dlt_sin_first, [barrier.next()])
            kblock.set_barrier(KN.Rope.dlt_cos, KN.Rope.mul_l_1, [barrier.next()])
            kblock.set_barrier(KN.Rope.dlt_sin, KN.Rope.mul_r_1, [barrier.next()])
            kblock.set_barrier(KN.Rope.dlt_sin, KN.Rope.rope_compute, [barrier.next()])
        else:
            kblock.set_barrier(rdma_cos, KN.Rope.mul_l_1, [barrier.next()])
            kblock.set_barrier(rdma_sin, KN.Rope.mul_r_1, [barrier.next()])
            kblock.set_barrier(KN.Rope.dlt_x1, KN.Rope.mul_l_1, [barrier.next()])
            kblock.set_barrier(KN.Rope.dlt_x2, KN.Rope.mul_l_2, [barrier.next()])
            kblock.set_barrier(KN.Rope.dlt_x, KN.Rope.rope_compute, [barrier.next()])
            kblock.set_barrier(rdma_cos, KN.Rope.rope_compute, [barrier.next()])
            kblock.set_barrier(rdma_sin, KN.Rope.rope_compute, [barrier.next()])

        kblock.set_barrier(KN.Rope.rope_compute, KN.Rope.dlt_trans, [barrier.next()])
        kblock.set_barrier(KN.Rope.rope_compute, 'rdma_wids_old', [barrier.next()])
        kblock.set_barrier(KN.Rope.add, KN.Rope.dlt_trans, [barrier.next()])
        kblock.set_barrier('rdma_wids_old', KN.Rope.wdma_x, [barrier.next()])
        kblock.set_barrier(KN.Rope.dlt_trans, KN.Rope.wdma_x, [barrier.next()])

        return kblock


class RopeKBatchDcodBarriers(BarrierManager):

    def __init__(self, kernel_block, rest_block=None) -> None:
        super().__init__(kernel_block, rest_block)

    def make(self):
        barrier = Barrier()
        kblock = self.kernel_block
        for key in kblock.kernels.keys():
            if KN.Rope.rdma_x in key:
                rdma_x_last = key
            if KN.Rope.rdma_cos_core in key:
                rdma_cos_last = key
            if KN.Rope.rdma_sin_core in key:
                rdma_sin_last = key

        kblock.set_barrier(rdma_x_last, KN.Rope.dlt_x1, [barrier.next()])
        kblock.set_barrier(KN.Embed.rdma_ids, rdma_cos_last, [barrier.next()])
        kblock.set_barrier(rdma_cos_last, KN.Rope.dlt_cos, [barrier.next()])
        kblock.set_barrier(rdma_sin_last, KN.Rope.dlt_sin, [barrier.next()])
        kblock.set_barrier(KN.Rope.dlt_cos, KN.Rope.mul_l_1, [barrier.next()])
        kblock.set_barrier(KN.Rope.dlt_sin, KN.Rope.mul_r_1, [barrier.next()])

        kblock.set_barrier(KN.Rope.rdma_old_data, KN.Rope.dlt_concat, [barrier.next()])
        kblock.set_barrier(KN.Rope.pad_imm_0, KN.Rope.dlt_concat, [barrier.next()])
        kblock.set_barrier(KN.Rope.dlt_concat, KN.Rope.wdma_x, [barrier.next()])

        loops_barrier = barrier.next()
        kblock.set_barrier(KN.Rope.add, KN.Rope.rdma_old_data, [loops_barrier])
        kblock.set_barrier(KN.Rope.add, KN.Rope.pad_imm_0, [loops_barrier])
        kblock.kernels[KN.Rope.wdma_x].sbarrier.extend([loops_barrier])

        return kblock

    def make2(self):
        barrier = Barrier()
        kblock = self.kernel_block
        for key in kblock.kernels.keys():
            if KN.Rope.rdma_x in key:
                rdma_x_last = key
            if KN.Rope.rdma_cos_core in key:
                rdma_cos_last = key
            if KN.Rope.rdma_sin_core in key:
                rdma_sin_last = key
            if 'dlt_lut' in key:
                dlt_lut_last = key
        for key in kblock.kernels.keys():
            if KN.Rope.wdma_x in key:
                wdma_x_first = key
                break
        for key in kblock.kernels.keys():
            if 'dlt_lut' in key:
                dlt_lut_first = key
                break

        kblock.set_barrier(KN.Embed.rdma_ids, rdma_cos_last, [barrier.next()])

        kblock.set_barrier(rdma_x_last, KN.Rope.dlt_x1, [barrier.next()])
        kblock.set_barrier(rdma_x_last, KN.Rope.dlt_x, [barrier.next()])

        kblock.set_barrier(KN.Rope.dlt_x2, 'rdma_ids_dlt', [barrier.next()])

        kblock.set_barrier(KN.Rope.dlt_x, KN.Rope.rope_compute, [barrier.next()])

        if KN.Rope.dlt_sin not in kblock.kernels.keys():
            # kblock.set_barrier(KN.Rope.dlt_x, 'rdma_ids_dlt', [barrier.next()])
            kblock.set_barrier(rdma_cos_last, KN.Rope.rope_compute, [barrier.next()])
            kblock.set_barrier(rdma_sin_last, KN.Rope.rope_compute, [barrier.next()])
        else:
            kblock.set_barrier(rdma_cos_last, KN.Rope.dlt_cos, [barrier.next()])
            kblock.set_barrier(rdma_sin_last, KN.Rope.dlt_sin, [barrier.next()])
            kblock.set_barrier(KN.Rope.dlt_cos, KN.Rope.mul_l_1, [barrier.next()])
            kblock.set_barrier(KN.Rope.dlt_sin, KN.Rope.mul_r_1, [barrier.next()])
            kblock.set_barrier(KN.Rope.dlt_sin, KN.Rope.rope_compute, [barrier.next()])
            kblock.set_barrier(KN.Rope.dlt_sin, KN.Rope.rdma_old_data, [barrier.next()])

        kblock.set_barrier('rdma_ids_dlt_pad', KN.Rope.dlt_pad, [barrier.next()])
        tmp_barrier = barrier.next()
        if 'rdma_ids_dlt_pad' in kblock.kernels:
            kblock.kernels['rdma_ids_dlt_pad'].sbarrier.extend([tmp_barrier])
        kblock.set_barrier('rdma_ids_dlt', dlt_lut_first, [tmp_barrier])
        kblock.set_barrier(dlt_lut_first, KN.Rope.rdma_old_data, [barrier.next()])
        kblock.set_barrier('rdma_ids_old', KN.Rope.rdma_old_data, [barrier.next()])
        kblock.set_barrier('rdma_wids_old', wdma_x_first, [barrier.next()])
        kblock.set_barrier(KN.Rope.rdma_old_data, KN.Rope.dlt_concat, [barrier.next()])
        kblock.set_barrier(KN.Rope.add, KN.Rope.dlt_concat, [barrier.next()])
        kblock.set_barrier(KN.Rope.rope_compute, KN.Rope.dlt_concat, [barrier.next()])

        kblock.set_barrier(KN.Rope.dlt_concat, wdma_x_first, [barrier.next()])

        return kblock


class VTransTokenBarriers(BarrierManager):

    def __init__(self, kernel_block, rest_block=None) -> None:
        super().__init__(kernel_block, rest_block)

    def make(self):
        barrier = Barrier()
        kblock = self.kernel_block
        kblock.set_barrier(KN.Rope.rdma_x, KN.Rope.dlt_trans, [barrier.next()])
        kblock.set_barrier(KN.Rope.dlt_trans, KN.Rope.wdma_x, [barrier.next()])
        kblock.set_barrier(KN.Rope.rdma_x, 'rdma_wids_old', [barrier.next()])
        kblock.set_barrier('rdma_wids_old', KN.Rope.wdma_x, [barrier.next()])
        return kblock


class VConcatBarriers(BarrierManager):

    def __init__(self, kernel_block) -> None:
        super().__init__(kernel_block)

    def make(self):
        barrier = Barrier()
        kblock = self.kernel_block
        for key in kblock.kernels.keys():
            if KN.Rope.rdma_x in key:
                rdma_x_last = key

        kblock.set_barrier(KN.Rope.rdma_old_data, KN.Rope.dlt_concat, [barrier.next()])
        kblock.set_barrier(KN.Rope.rdma_x, KN.Rope.pad_imm_0, [barrier.next()])
        kblock.set_barrier(rdma_x_last, KN.Rope.pad_imm_0, [barrier.next()])
        kblock.set_barrier(KN.Rope.dlt_concat, KN.Rope.wdma_x, [barrier.next()])
        return kblock


class VBatchConcatBarriers(BarrierManager):

    def __init__(self, kernel_block, rest_block=None) -> None:
        super().__init__(kernel_block, rest_block)

    def make(self):
        barrier = Barrier()
        kblock = self.kernel_block
        for key in kblock.kernels.keys():
            if KN.Rope.rdma_x in key:
                rdma_x_last = key
        for key in kblock.kernels.keys():
            if KN.Rope.wdma_x in key:
                wdma_x_first = key
                break
        for key in kblock.kernels.keys():
            if 'dlt_lut' in key:
                dlt_lut_first = key
                break

        kblock.set_barrier(rdma_x_last, KN.Rope.dlt_concat, [barrier.next()])
        kblock.set_barrier('rdma_ids_dlt_pad', KN.Rope.dlt_pad, [barrier.next()])
        tmp_barrier = barrier.next()
        if 'rdma_ids_dlt_pad' in kblock.kernels:
            kblock.kernels['rdma_ids_dlt_pad'].sbarrier.extend([tmp_barrier])
        kblock.set_barrier('rdma_ids_dlt', dlt_lut_first, [tmp_barrier])
        kblock.set_barrier(dlt_lut_first, KN.Rope.rdma_old_data, [barrier.next()])
        kblock.set_barrier('rdma_ids_old', KN.Rope.rdma_old_data, [barrier.next()])
        kblock.set_barrier(KN.Rope.rdma_old_data, KN.Rope.dlt_concat, [barrier.next()])
        kblock.set_barrier('rdma_wids_old', wdma_x_first, [barrier.next()])
        kblock.set_barrier(KN.Rope.dlt_concat, wdma_x_first, [barrier.next()])
        return kblock


class EmbeddingBarriers(BarrierManager):

    def __init__(self, kernel_block, rest_block=None) -> None:
        super().__init__(kernel_block, rest_block)

    def make(self):
        barrier = Barrier()
        kblock = self.kernel_block
        kblock.set_barrier(KN.Embed.rdma_gather, KN.Embed.dlt, [barrier.next()])
        kblock.set_barrier(KN.Embed.dlt, KN.Embed.wdma, [barrier.next()])
        kblock.set_barrier(KN.Embed.rdma_ids, KN.Embed.rdma_gather, [barrier.next()])
        return kblock


class GatherBarriers(BarrierManager):

    def __init__(self, kernel_block, rest_block=None) -> None:
        super().__init__(kernel_block, rest_block)

    def make(self):
        barrier = Barrier()
        kblock = self.kernel_block
        kblock.set_barrier(KN.Gather.rdma_gather, KN.Gather.wdma, [barrier.next()])
        kblock.set_barrier(KN.Gather.rdma_ids, KN.Gather.rdma_gather, [barrier.next()])
        return kblock


class GatherDLTBarriers(BarrierManager):
    
    def __init__(self, kernel_block, rest_block=None) -> None:
        super().__init__(kernel_block, rest_block)

    def make(self):
        barrier = Barrier()
        kblock = self.kernel_block
        kblock.set_barrier(KN.Gather.rdma_ids, KN.Gather.dlt_ids, [barrier.next()])
        kblock.set_barrier(KN.Gather.dlt_ids, KN.Common.rdma_x, [barrier.next()])   # l2 conflict
        kblock.set_barrier(KN.Common.rdma_x, KN.Common.dlt, [barrier.next()])
        kblock.set_barrier(KN.Gather.dlt_ids, KN.Common.dlt, [barrier.next()])
        kblock.set_barrier(KN.Common.dlt, KN.Common.wdma, [barrier.next()])
        return kblock


class ConcatBarriers(BarrierManager):

    def __init__(self, kernel_block, rest_block=None) -> None:
        super().__init__(kernel_block, rest_block)

    def make(self):
        barrier = Barrier()
        kblock = self.kernel_block
        for i in range((len(kblock.kernels) - 1) // 2):  # TODO inputs num > 2
            kblock.set_barrier(KN.Common.rdma_x + str(i), KN.Common.dlt + str(i), [barrier.next()])
        kblock.set_barrier(KN.Common.dlt + str(i), KN.Common.wdma, [barrier.next()])
        return kblock


class ConcatPadBarriers(BarrierManager):

    def __init__(self, kernel_block, rest_block=None) -> None:
        super().__init__(kernel_block, rest_block)

    def make(self):
        barrier = Barrier()
        kblock = self.kernel_block
        for i in range(kblock.inputs_num):
            kblock.set_barrier(KN.Rope.pad_imm_0, KN.Common.rdma_x + str(i), [barrier.next()])
            kblock.set_barrier(KN.Common.rdma_x + str(i), KN.Common.dlt + str(i), [barrier.next()])
            kblock.set_barrier(KN.Common.rdma_x + str(i), KN.Common.rdma_x + str(i+1), [barrier.next()])
        kblock.set_barrier(KN.Common.rdma_x + str(kblock.inputs_num-1), KN.Common.dlt + str(0), [barrier.next()])   # group conflict
        kblock.set_barrier(KN.Common.dlt + str(i), KN.Common.wdma, [barrier.next()])
        return kblock


class ResizeBarriers(BarrierManager):

    def __init__(self, kernel_block, rest_block=None) -> None:
        super().__init__(kernel_block, rest_block)

    def make(self):
        barrier = Barrier()
        kblock = self.kernel_block
        kblock.set_barrier(KN.Common.rdma_x, KN.Common.dlt, [barrier.next()])
        kblock.set_barrier(KN.Common.dlt, KN.Common.wdma, [barrier.next()])
        return kblock


class PadBarriers(BarrierManager):

    def __init__(self, kernel_block, rest_block=None) -> None:
        super().__init__(kernel_block, rest_block)

    def make(self):
        barrier = Barrier()
        kblock = self.kernel_block
        # tiling x
        kblock.set_barrier(KN.Common.rdma_x, KN.Common.dlt, [barrier.next()])
        kblock.set_barrier(KN.Rope.pad_imm_0, KN.Common.wdma, [barrier.next()])
        # tiling y
        kblock.set_barrier(KN.Common.rdma_x, KN.Common.wdma, [barrier.next()])
        kblock.set_barrier(KN.Common.rdma_x, KN.Rope.pad_imm_0, [barrier.next()])
        return kblock


class DepadBarriers(BarrierManager):

    def __init__(self, kernel_block, rest_block=None) -> None:
        super().__init__(kernel_block, rest_block)


class TransBarriers(BarrierManager):

    def __init__(self, kernel_block, rest_block=None) -> None:
        super().__init__(kernel_block, rest_block)


class Trans0213Barriers(BarrierManager):

    def __init__(self, kernel_block, rest_block=None) -> None:
        super().__init__(kernel_block, rest_block)


class RopeBarriers(BarrierManager):
    """
    Barrier依赖关系：
        使用gather读取cos/sin: 需要先执行rdma_ids (fill_param)将position_id加载到param buffer，
        然后才能执行rdma_cos和rdma_sin (gather)根据position_id索引cos/sin值。
    """

    def __init__(self, kernel_block, rest_block=None) -> None:
        super().__init__(kernel_block, rest_block)

    def make(self):
        barrier = Barrier()
        kblock = self.kernel_block
        dlt_cos_last = KN.Rope.dlt_cos

        for key in kblock.kernels.keys():
            if KN.Rope.rdma_x in key:
                rdma_x_last = key
            if KN.Rope.rdma_cos in key:
                rdma_cos_last = key
            if KN.Rope.rdma_sin in key:
                rdma_sin_last = key
            if KN.Rope.dlt_cos in key:
                dlt_cos_last = key
            if KN.Rope.dlt_sin in key:
                dlt_sin_last = key
            if KN.Embed.rdma_ids in key:
                rdma_ids_key = key

        for key in kblock.kernels.keys():
            if KN.Rope.dlt_cos in key:
                dlt_cos_first = key
                break
        for key in kblock.kernels.keys():
            if KN.Rope.dlt_sin in key:
                dlt_sin_first = key
                break

        # 使用gather读取cos/sin，需要先完成rdma_ids再进行gather
        kblock.set_barrier(rdma_ids_key, rdma_cos_last, [barrier.next()])
        kblock.set_barrier(rdma_ids_key, rdma_sin_last, [barrier.next()])

        kblock.set_barrier(rdma_x_last, KN.Rope.dlt_x1, [barrier.next()])
        kblock.set_barrier(rdma_x_last, KN.Rope.dlt_x, [barrier.next()])
        if dlt_cos_last in kblock.kernels.keys():
            kblock.set_barrier(rdma_cos_last, dlt_cos_first, [barrier.next()])
            kblock.set_barrier(rdma_sin_last, dlt_sin_first, [barrier.next()])
            kblock.set_barrier(dlt_cos_last, KN.Rope.mul_l_1, [barrier.next()])
            kblock.set_barrier(dlt_sin_last, KN.Rope.mul_r_1, [barrier.next()])
            kblock.set_barrier(dlt_sin_last, KN.Rope.rope_compute, [barrier.next()])
        else:
            kblock.set_barrier(rdma_cos_last, KN.Rope.mul_l_1, [barrier.next()])
            kblock.set_barrier(rdma_sin_last, KN.Rope.mul_r_1, [barrier.next()])
            kblock.set_barrier(KN.Rope.dlt_x1, KN.Rope.mul_l_1, [barrier.next()])
            kblock.set_barrier(KN.Rope.dlt_x2, KN.Rope.mul_l_2, [barrier.next()])
            kblock.set_barrier(KN.Rope.dlt_x, KN.Rope.rope_compute, [barrier.next()])
            kblock.set_barrier(rdma_cos_last, KN.Rope.rope_compute, [barrier.next()])
            kblock.set_barrier(rdma_sin_last, KN.Rope.rope_compute, [barrier.next()])

        kblock.set_barrier(KN.Rope.rope_compute, KN.Rope.dlt_trans, [barrier.next()])
        kblock.set_barrier(KN.Rope.add, KN.Rope.dlt_trans, [barrier.next()])
        kblock.set_barrier(KN.Rope.dlt_trans, KN.Rope.wdma_x_pref, [barrier.next()])
        return kblock


class RopeOnlineBarriers(BarrierManager):
    """
    rope_online算子的Barrier管理器。
    与RopeBarriers的区别：
        1. 不需要rdma_ids -> rdma_cos/rdma_sin的依赖（因为不使用gather）
        2. cos/sin直接从RDMA加载，依赖关系更简单
    
    Barrier依赖关系：
        rdma_x -> dlt_x (输入数据加载后进行DLT变换)
        rdma_cos/rdma_sin -> rope_compute (cos/sin加载后进行rope计算)
        rope_compute -> dlt_trans (计算完成后进行输出变换)
        dlt_trans -> wdma_x_pref (变换完成后写回)
    """

    def __init__(self, kernel_block, rest_block=None) -> None:
        super().__init__(kernel_block, rest_block)

    def make(self):
        barrier = Barrier()
        kblock = self.kernel_block
        dlt_cos_last = KN.Rope.dlt_cos

        for key in kblock.kernels.keys():
            if KN.Rope.rdma_x in key:
                rdma_x_last = key
            if KN.Rope.rdma_cos in key:
                rdma_cos_last = key
            if KN.Rope.rdma_sin in key:
                rdma_sin_last = key
            if KN.Rope.dlt_cos in key:
                dlt_cos_last = key
            if KN.Rope.dlt_sin in key:
                dlt_sin_last = key

        for key in kblock.kernels.keys():
            if KN.Rope.dlt_cos in key:
                dlt_cos_first = key
                break
        for key in kblock.kernels.keys():
            if KN.Rope.dlt_sin in key:
                dlt_sin_first = key
                break

        # 输入数据x加载后进行DLT变换
        kblock.set_barrier(rdma_x_last, KN.Rope.dlt_x1, [barrier.next()])
        kblock.set_barrier(rdma_x_last, KN.Rope.dlt_x, [barrier.next()])
        
        # cos/sin直接加载（无需先fill_param），加载后进行计算
        if dlt_cos_last in kblock.kernels.keys():
            kblock.set_barrier(rdma_cos_last, dlt_cos_first, [barrier.next()])
            kblock.set_barrier(rdma_sin_last, dlt_sin_first, [barrier.next()])
            kblock.set_barrier(dlt_cos_last, KN.Rope.mul_l_1, [barrier.next()])
            kblock.set_barrier(dlt_sin_last, KN.Rope.mul_r_1, [barrier.next()])
            kblock.set_barrier(dlt_sin_last, KN.Rope.rope_compute, [barrier.next()])
        else:
            kblock.set_barrier(rdma_cos_last, KN.Rope.mul_l_1, [barrier.next()])
            kblock.set_barrier(rdma_sin_last, KN.Rope.mul_r_1, [barrier.next()])
            kblock.set_barrier(KN.Rope.dlt_x1, KN.Rope.mul_l_1, [barrier.next()])
            kblock.set_barrier(KN.Rope.dlt_x2, KN.Rope.mul_l_2, [barrier.next()])
            kblock.set_barrier(KN.Rope.dlt_x, KN.Rope.rope_compute, [barrier.next()])
            kblock.set_barrier(rdma_cos_last, KN.Rope.rope_compute, [barrier.next()])
            kblock.set_barrier(rdma_sin_last, KN.Rope.rope_compute, [barrier.next()])

        # 计算完成后进行输出变换和写回
        kblock.set_barrier(KN.Rope.rope_compute, KN.Rope.dlt_trans, [barrier.next()])
        kblock.set_barrier(KN.Rope.add, KN.Rope.dlt_trans, [barrier.next()])
        kblock.set_barrier(KN.Rope.dlt_trans, KN.Rope.wdma_x_pref, [barrier.next()])
        return kblock