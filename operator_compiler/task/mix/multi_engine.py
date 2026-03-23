from AGOPS.operator_compiler.base import SHTask
from AGOPS.utility import L2, ParallelDataMap, SHJob, SHType, Var, BufferType, SHTensor, SHType
from AGOPS.operator_compiler.kernel import KlRDMA, KlWDMA, SoftmaxKernel, GemmKernel, KlDLT


class MultiEngineTask(SHTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.param_check()
        self.pre_process()

    def tile_split(self):
        for t in [*self.tensor_in_list, *self.tensor_out_list]:
            if t.tile_map is not None:
                t.shape = list(t.shape)
                if len(t.shape) == 1:
                    continue
                t.shape[t.tile_map.axis] = t.shape[t.tile_map.axis] // t.tile_map.tile_num
                t.shape.pop(0)

    def pre_process(self):
        self.tile_split()

    def get_softmax_kernel(self):
        m, n = 256, 256
        core_map = ParallelDataMap(0, L2.CORE_NUM, [i for i in range(L2.CORE_NUM)])
        in_tensor = self.tensor_in_list[0]
        in_tensor = in_tensor.clone(addr=2 * L2.L2_GROUP_SIZE, loc=BufferType.L2, shape=(m, n), core_map=core_map)
        out_tensor = in_tensor.clone(addr=3 * L2.L2_GROUP_SIZE, loc=BufferType.L2, shape=(m, n), core_map=core_map)
        softmax_kernel = SoftmaxKernel(f'softmax')
        softmax_kernel.construct([in_tensor], [out_tensor], {})
        softmax_kernel.set_sbarrier([2])
        softmax_kernel.set_wbarrier([11])
        softmax_kernel.set_core_id([i for i in range(4)])
        return softmax_kernel

    def get_p1_Kernel(self):
        m, n = 256, 256
        core_map = ParallelDataMap(0, L2.CORE_NUM, [i for i in range(L2.CORE_NUM)])
        in_tensor = self.tensor_in_list[0]
        in_tensor = in_tensor.clone(addr=2 * L2.L2_GROUP_SIZE, loc=BufferType.L2, shape=(m, n), core_map=core_map)
        out_tensor = in_tensor.clone(addr=3 * L2.L2_GROUP_SIZE, loc=BufferType.L2, shape=(m, n), core_map=core_map)
        softmax_kernel = SoftmaxKernel(f'softmax')
        softmax_kernel.construct([in_tensor], [out_tensor], {})
        softmax_kernel.set_sbarrier([])
        softmax_kernel.set_wbarrier([2])
        softmax_kernel.set_core_id([i for i in range(4)])
        return softmax_kernel

    def get_tensor_kernel(self):
        i_feature_shape = (8, 256, 16)
        wt_shape = (16, 8, 16, 16)
        o_feature_shape = (16, 256, 16)
        core_map = ParallelDataMap(0, L2.CORE_NUM, [i for i in range(L2.CORE_NUM)])
        in_tensor = self.tensor_in_list[0]
        in_tensor = in_tensor.clone(addr=4 * L2.L2_GROUP_SIZE, loc=BufferType.L2, shape=i_feature_shape, core_map=core_map)
        wt = in_tensor.clone(addr=0, loc=BufferType.Weight, shape=wt_shape, core_map=core_map)
        out_tensor = in_tensor.clone(addr=5 * L2.L2_GROUP_SIZE, loc=BufferType.L2, shape=o_feature_shape, core_map=core_map)
        gemm_kernel = GemmKernel(f'gemm')
        gemm_kernel.construct([in_tensor, wt], [out_tensor], {})
        gemm_kernel.set_sbarrier([])
        gemm_kernel.set_wbarrier([])
        gemm_kernel.set_core_id([i for i in range(4)])
        return gemm_kernel

    def get_dlt_kernel(self):
        i_feature_shape = (64, 256)
        o_feature_shape = (64, 256)
        core_map = ParallelDataMap(0, L2.CORE_NUM, [i for i in range(L2.CORE_NUM)])
        in_tensor = self.tensor_in_list[0]
        in_tensor = in_tensor.clone(addr=6 * L2.L2_GROUP_SIZE, loc=BufferType.L2, shape=i_feature_shape, core_map=core_map)
        out_tensor = in_tensor.clone(addr=7 * L2.L2_GROUP_SIZE, loc=BufferType.L2, shape=o_feature_shape, core_map=core_map)
        dlt_kernel = KlDLT(f'dlt')
        src_strides = [[2, 16, 64, 1], [0, 128, 2, 0]]
        out_tensor.strides = src_strides
        dlt_kernel.construct([in_tensor], [out_tensor], {})
        dlt_kernel.set_sbarrier([4])
        dlt_kernel.set_wbarrier([9])
        dlt_kernel.set_core_id([i for i in range(4)])
        return dlt_kernel

    def get_rdma_kernel(self, sb, wb):
        m, n = self.tensor_in_list[0].shape
        core_strides = L2.L2_SIZE // L2.DMA_UNITS
        in_tensor = SHTensor(SHType.bf16, self.tensor_in_list[0].addr, BufferType.TCM, (m, n), None, name="in")
        len0 = m * n * 2 // L2.CORE_NUM // L2.DMA_UNITS
        l2_tensor = in_tensor.clone(addr=0, loc=BufferType.L2, strides=[[len0, L2.CORE_NUM, 1, 1], [0, core_strides, 0, 0]])
        load_kernel = KlRDMA(f'load')
        load_kernel.construct([in_tensor], [l2_tensor], {})
        load_kernel.set_sbarrier(sb)
        load_kernel.set_wbarrier(wb)

        return load_kernel

    def get_wdma_kernel(self, sb, wb):
        core_strides = L2.L2_SIZE // L2.DMA_UNITS
        store_kernel = KlWDMA(f'store')
        m, k = self.tensor_out_list[0].shape
        out_tensor = SHTensor(SHType.bf16, self.tensor_out_list[0].addr, BufferType.TCM, (m, k), None, name="output")

        o_len0 = m * k * 2 // L2.CORE_NUM // L2.DMA_UNITS
        sd_l2_tensor = out_tensor.clone(addr=1 * L2.L2_GROUP_SIZE, loc=BufferType.L2, strides=[[o_len0, L2.CORE_NUM, 1, 1], [0, core_strides, 0, 0]])
        store_kernel.construct([sd_l2_tensor], [out_tensor], {})
        store_kernel.set_sbarrier([])
        store_kernel.set_wbarrier([])

        return store_kernel

    def lower(self):
        job = SHJob()

        ld_kn0 = self.get_rdma_kernel([0], [])
        ld_kn1 = self.get_rdma_kernel([], [0])
        ld_kn2 = self.get_rdma_kernel([], [])
        ld_kn3 = self.get_rdma_kernel([], [])
        ld_kn4 = self.get_rdma_kernel([], [])
        ld_kn5 = self.get_rdma_kernel([], [])
        ld_kn6 = self.get_rdma_kernel([], [])

        store_kernel = self.get_wdma_kernel([], [])
        store_kernel1 = self.get_wdma_kernel([], [])
        store_kernel2 = self.get_wdma_kernel([], [])
        store_kernel3 = self.get_wdma_kernel([], [])
        store_kernel4 = self.get_wdma_kernel([], [])
        store_kernel5 = self.get_wdma_kernel([], [])
        store_kernel6 = self.get_wdma_kernel([], [])

        job.scalar_set([9, 11])
        i = Var('i', dtype=SHType.int32)
        j = Var('j', dtype=SHType.int32)
        vec_kernel = self.get_softmax_kernel()
        gemm_kernel0 = self.get_tensor_kernel()
        gemm_kernel1 = self.get_tensor_kernel()
        gemm_kernel2 = self.get_tensor_kernel()
        gemm_kernel3 = self.get_tensor_kernel()

        dlt_kernel = self.get_dlt_kernel()
        p1_kn = self.get_p1_Kernel()
        job._fn(store_kernel4)
        with job._for(i, 0, i < 1, 1):
            job._fn(ld_kn0)
            job._fn(store_kernel)
            job._fn(vec_kernel)
            job._fn(ld_kn1)
            job._fn(store_kernel1)
            job._fn(gemm_kernel0)
            job._fn(ld_kn2)
            job._fn(store_kernel2)
            job._fn(p1_kn)
            job._fn(gemm_kernel1)
            job._fn(ld_kn3)
            job._fn(gemm_kernel2)
            job._fn(ld_kn4)
            job._fn(gemm_kernel3)
            job._fn(store_kernel5)
            job._fn(ld_kn5)
            job._fn(ld_kn6)
            for j in range(4):
                job._fn(dlt_kernel)
                job.scalar_wait(False, [4])
                job.scalar_set([9])
            job.scalar_wait(False, [9])
            job.scalar_set([12, 13])
        job.scalar_wait(False, [12, 13])
        job.scalar_set(self.sbarrier)
        return job

    def param_check(self):
        ...
