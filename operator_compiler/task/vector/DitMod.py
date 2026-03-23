from AGOPS.operator_compiler.task.vector.vector_task import VecTask
from AGOPS.operator_compiler.task.vector.helper import VecSchedule, ConcatMode
from AGOPS.operator_compiler.task.vector.helper.typing import LayoutKind, SplitInfo

from AGOPS.utility import L2, SHType, Var
from AGOPS.utility.task.sh.sh_tensor import ParallelDataMap
from AGOPS.operator_compiler.kernel import (DitModKernel, DitModLoadKernel)


class DitModTask(VecTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)

    def alloc_l2(self):
        self.input_space = [i * L2.L2_GROUP_SIZE for i in range(4)]
        self.output_spcae = [(i + 4) * L2.L2_GROUP_SIZE for i in range(4)]

    def shape_norm(self):
        s = self.tensor_in_list[0].shape
        s1 = self.tensor_in_list[1].shape
        # Only supports in1 and in2 with the second to last dimension equal to 1 or 16
        # When shape[-2] == 16, use broadcast rule (reshape to 1) for first row only
        # This is a graph compilation convention
        assert self.tensor_in_list[1].shape[-2] == 1 or self.tensor_in_list[1].shape[-2] == 16, \
            f"Only support in1 with second last dimension == 1 or 16, got {self.tensor_in_list[1].shape[-2]}"
        assert self.tensor_in_list[2].shape[-2] == 1 or self.tensor_in_list[2].shape[-2] == 16, \
            f"Only support in2 with second last dimension == 1 or 16, got {self.tensor_in_list[2].shape[-2]}"
        # Generalized to support any c1 value (c1=1,2,3,4)
        self.tensor_in_list[0] = self.tensor_in_list[0].clone(name=None, shape=(1, s[1], s[2], s[3]))
        # hardcode: even if shape[-2] == 16, reshape to 1 for broadcast (use first row only)
        self.tensor_in_list[1] = self.tensor_in_list[1].clone(name=None, shape=(1, s1[1], s1[2], s1[3]))
        self.tensor_in_list[2] = self.tensor_in_list[2].clone(name=None, shape=self.tensor_in_list[1].shape)

    def __gen_kernel_exec__(self, t_in, out_addr, info_ld: SplitInfo, info_sv: SplitInfo, sch: VecSchedule):
        k_in1, t_in1 = sch.load_pattern(t_in, self.input_space[0], info_ld)

        # Get C1 value for correct core mapping
        C1 = self.tensor_in_list[0].shape[1]

        _width = self.tensor_in_list[1].ele_bytes  # 2 for fp16
        _c16 = self.tensor_in_list[1].shape[-1]
        _rows = self.tensor_in_list[1].shape[-2]
        _pad_dst_cols = 128 // _width  # 64 for fp16

        k_in2, t_in2_full = sch.load_pattern(self.tensor_in_list[1], self.output_spcae[2], SplitInfo(LayoutKind.K16))
        k_in3, t_in3_full = sch.load_pattern(self.tensor_in_list[2], self.output_spcae[3], SplitInfo(LayoutKind.K16))

        src_strides = [
            [_c16 * _width // 16, C1, 1, 1],       # len: [2, C1, 1, 1]
            [1, _rows * _c16 * _width // 16, 0, 0]  # str: [1, 32, 0, 0]
        ]

        t_src_2 = t_in2_full.clone(shape=(C1, _c16), strides=src_strides)
        t_src_3 = t_in3_full.clone(shape=(C1, _c16), strides=src_strides)

        pad_offset = (C1 * _rows * _c16 * _width + 127) // 128 * 128
        t_dst_2 = t_in2_full.clone(shape=(C1, _pad_dst_cols), addr=self.output_spcae[3] + pad_offset)
        t_dst_3 = t_in3_full.clone(shape=(C1, _pad_dst_cols), addr=self.output_spcae[2] + pad_offset)

        k_dlt_2 = sch.dlt(t_src_2, t_dst_2, attrs={'dlt_mode': 'pad_lax16'})
        k_dlt_3 = sch.dlt(t_src_3, t_dst_3, attrs={'dlt_mode': 'pad_lax16'})

        t_pad_2 = t_dst_2.clone(shape=(1, C1, 1, _pad_dst_cols))
        t_pad_3 = t_dst_3.clone(shape=(1, C1, 1, _pad_dst_cols))

        if C1 == 1:
            # ========== c1=1 special case: single core, no split/copy/concat needed ==========
            scale = sch.split(t_pad_2, 1, 1)
            shift = sch.split(t_pad_3, 1, 1)
            # Set core_map for single core case (DitModLoadKernel requires input tensor to have core_map)
            single_core_map = ParallelDataMap(1, 1, [0])  # axis=1, tile_num=1, core_list=[0]
            t_scale = scale[0].clone(core_map=single_core_map)
            t_shift = shift[0].clone(core_map=single_core_map)
            kt_cp_scale_list = []
            kt_cp_shift_list = []
        else:
            # ========== c1>1: multi-core distribution required ==========
            scale = sch.split(t_pad_2, 1, 1)
            shift = sch.split(t_pad_3, 1, 1)

            # All cores (0,1,2,3) need copy to ensure data is in same L2 region
            kt_cp_scale_list = []
            for i, t in enumerate(scale):  # scale[0], scale[1], scale[2], scale[3]
                kt_cp_scale_list.append(sch.copy(t, self.output_spcae[2], 0, i))  # dst_core = i

            kt_cp_shift_list = []
            for i, t in enumerate(shift):  # shift[0], shift[1], shift[2], shift[3]
                kt_cp_shift_list.append(sch.copy(t, self.output_spcae[3], 0, i))  # dst_core = i

            t_scale = sch.concat([t[1] for t in kt_cp_scale_list], 1, mode=ConcatMode.concat_core, core_num=C1)
            t_shift = sch.concat([t[1] for t in kt_cp_shift_list], 1, mode=ConcatMode.concat_core, core_num=C1)

        _, t_scale = sch.depad(t_scale, -1, self.tensor_in_list[1].shape[-1])
        _, t_shift = sch.depad(t_shift, -1, self.tensor_in_list[2].shape[-1])

        k_dit_load, _ = sch.compute(DitModLoadKernel, [t_scale, t_shift], self.output_spcae[0])
        k_ditmod, t_ditmod = sch.compute(DitModKernel, [t_in1, t_scale, t_shift], self.output_spcae[0])
        k_store, t_store = sch.store_pattern(t_ditmod, out_addr, info_sv)

        # c1=1 does not include copy kernels
        if C1 == 1:
            exec_pip = [k_in1, k_in2, k_in3, k_dlt_2, k_dlt_3, k_dit_load, k_ditmod, k_store]
        else:
            exec_pip = [
                k_in1, k_in2, k_in3, k_dlt_2, k_dlt_3, *[t[0] for t in kt_cp_scale_list], *[t[0] for t in kt_cp_shift_list], k_dit_load, k_ditmod, k_store
            ]
        for i, k in enumerate(exec_pip):
            k.set_wbarrier([i % 14])
            k.set_sbarrier([(i + 1) % 14])

        k_in1.set_wbarrier([14])
        k_store.set_sbarrier([14])

        return exec_pip

    def lower(self):
        self.job.loading_variable(self.search_vars(), self.vars_address)
        self.shape_norm()
        self.alloc_l2()
        sch = VecSchedule()
        _, C1, B, C2 = self.tensor_in_list[0].shape

        # Validate c1>4 case
        if C1 > 4:
            raise ValueError(f"DitMod does not support c1>4 (currently got c1={C1}). Will be supported later.")
        _width = self.tensor_in_list[0].ele_bytes
        max_batch = 32 * 1024 * 4 // (C2 * _width)
        # max_batch = 512
        core_list = [i for i in range(C1)]  # Use actual C1 for core mapping
        if max_batch < B:
            t_in, t_in_addr_gen = sch.tilling(self.tensor_in_list[0], 2, max_batch)
            t_out, t_out_addr_gen = sch.tilling(self.tensor_out_list[0], 2, max_batch)
            t_in = sch.c_map_remap(t_in, 2, C1, core_list)  # Fix: use C1 instead of hardcoded 4
            in1_info = SplitInfo(LayoutKind.K16, [1], addr_gen=t_in_addr_gen, out_tile_axis=2, before_tilling=B, core=core_list)
            out_info = SplitInfo(LayoutKind.K16, [1], addr_gen=t_out_addr_gen, out_tile_axis=2, before_tilling=B, core=core_list)
            # rem
            in1_rem_info = SplitInfo(LayoutKind.K16, [1], out_tile_axis=2, before_tilling=B, core=core_list)
            out_rem_info = SplitInfo(LayoutKind.K16, [1], out_tile_axis=2, before_tilling=B, core=core_list)
        else:
            t_in = self.tensor_in_list[0]
            t_out = self.tensor_out_list[0]
            in1_info = SplitInfo(LayoutKind.K16, [1], core=core_list)
            out_info = SplitInfo(LayoutKind.K16, [1], core=core_list)

            in1_rem_info = SplitInfo(LayoutKind.K16, [1], core=core_list)
            out_rem_info = SplitInfo(LayoutKind.K16, [1], core=core_list)
        out_info.tcm_region = self.tensor_out_list[0].tcm_region
        out_rem_info.tcm_region = self.tensor_out_list[0].tcm_region

        shape_rem = B % max_batch
        tcm_addr_offset = B // max_batch * max_batch * C2 * _width
        t_in_rem = t_in.clone(shape=(1, C1, shape_rem, C2), addr=t_in.addr + tcm_addr_offset)

        exec_id_loop = self.__gen_kernel_exec__(t_in, self.tensor_out_list[0].addr, in1_info, out_info, sch)

        if shape_rem != 0:
            out_res_addr = self.tensor_out_list[0].addr + tcm_addr_offset // t_in.ele_bytes * t_out.ele_bytes
            exec_id_rem = self.__gen_kernel_exec__(t_in_rem, out_res_addr, in1_rem_info, out_rem_info, sch)

        if max_batch < B:
            self.job.set_addr_generator(t_in_addr_gen)
            self.job.set_addr_generator(t_out_addr_gen)

        i = Var('i', dtype=SHType.int32)
        self.job.scalar_set([14])
        with self.job._for(i, 0, i < B // max_batch, 1):
            for k in exec_id_loop:
                self.job._fn(k)

        if shape_rem != 0:
            for k in exec_id_rem:
                self.job._fn(k)

        self.job.scalar_wait(False, [14])
        self.job.scalar_set(self.sbarrier)
        return self.job
