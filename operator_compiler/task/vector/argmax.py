from copy import deepcopy
from AGOPS.operator_compiler.kernel import KTop16, KlRDMA
from AGOPS.operator_compiler.task.vector.helper import VecSchedule
from AGOPS.operator_compiler.task.vector.helper.schedule import NocKind
from AGOPS.operator_compiler.task.vector.helper.typing import LayoutKind, SplitInfo
from AGOPS.operator_compiler.task.vector.vector_task import VecTask
from AGOPS.utility import L2, BufferType, SHType, Var, VectorAttrs


class ArgMaxTask(VecTask):
    def alloc_l2(self):
        self.block_0 = [0, L2.L2_GROUP_SIZE * 3]
        self.block_1 = [L2.L2_GROUP_SIZE * 3, L2.L2_GROUP_SIZE * 6]
        self.block_2 = [L2.L2_GROUP_SIZE * 6]
        self.block_7 = [L2.L2_GROUP_SIZE * 7]

    def shape_norm(self):
        axis = self.attrs.get("axis", -1)
        assert axis == -1, "[Task][ArgMax] only support axis=-1 now."
        shape = self.tensor_in_list[0].shape
        assert len(shape) == 4 and shape[-1] == 16, (
            "[Task][ArgMax] only support [tile, c1, m, 16]."
        )
        c1 = shape[1]
        assert isinstance(c1, int) and c1 > 0, "[Task][ArgMax] c1 must be static positive int."
        assert self.tensor_out_list[0].dtype == SHType.int32, (
            "[Task][ArgMax] output dtype must be int32."
        )
        self.tensor_out_list[0] = self.tensor_out_list[0].clone(
            shape=(shape[0], shape[2])
        )

    def lower(self):
        self.job.loading_variable(self.search_vars(), self.vars_address)
        self.shape_norm()
        self.alloc_l2()
        sch = VecSchedule()

        tensor_list = self.tile_parallel()
        t_in = tensor_list[0]
        row_num = t_in.shape[2]
        row_len = t_in.shape[1] * t_in.shape[3]
        assert isinstance(row_len, int) and row_len % 16 == 0, (
            "[Task][ArgMax] row_len must be 16-aligned."
        )

        row_stride = t_in.shape[3] * t_in.ele_bytes
        tile_num = self.tensor_in_list[0].shape[0]
        assert isinstance(tile_num, int), "[Task][ArgMax] tile_num must be static."

        lid = Var("lid", dtype=SHType.int32)
        i = Var("i", dtype=SHType.int32)
        k_load = None
        k_trans = None
        k_top = None
        k_load_even = None
        k_load_odd = None
        k_top_even = None
        k_top_odd = None
        c1 = t_in.shape[1]
        base_row_addr = t_in.addr + row_stride * i
        if isinstance(c1, int) and c1 > 1:
            stride_bytes = row_num * t_in.shape[3] * t_in.ele_bytes
            if isinstance(row_num, int):
                assert stride_bytes % 128 == 0, "[Task][ArgMax] c1>1 requires m*16*bytes aligned to 128B."
            stride_c1 = stride_bytes // 128
            base_row_addr_odd = t_in.addr + row_stride * (i - 1)
            t_row_src = t_in.clone(
                shape=(1, c1, 1, 32),
                addr=base_row_addr,
                strides=[[1, 1, c1, 1], [1, 0, stride_c1, 0]],
            )
            t_row_src_odd = t_in.clone(
                shape=(1, c1, 1, 32),
                addr=base_row_addr_odd,
                strides=[[1, 1, c1, 1], [1, 0, stride_c1, 0]],
            )
            t_row_dst = t_row_src.clone(loc=BufferType.L2, addr=self.block_0[0], strides=None)
            k_load_even = KlRDMA("load_argmax_row_even")
            k_load_even.construct([deepcopy(t_row_src)], [deepcopy(t_row_dst)], {})
            k_load_odd = KlRDMA("load_argmax_row_odd")
            k_load_odd.construct([deepcopy(t_row_src_odd)], [deepcopy(t_row_dst)], {})
            t_in_l2 = t_row_dst.clone(strides=None, addr_generator=None)
            t_trans_even = t_in_l2.clone(
                shape=(1, c1, 1, 16),
                addr=self.block_0[0],
                strides=[[2, 1, c1, 1], [1, 0, 4, 0]],
            )
            t_trans_odd = t_trans_even.clone(addr=self.block_0[0] + row_stride)
            top_out_addr = self.block_0[1] - L2.L2_GROUP_SIZE
            k_top_even, t_top = sch.compute(
                KTop16,
                [t_trans_even],
                top_out_addr,
                attrs={VectorAttrs.K: 16},
                dst_dtype=SHType.fp32,
                no_trans=False,
            )
            k_top_odd, _ = sch.compute(
                KTop16,
                [t_trans_odd],
                top_out_addr,
                attrs={VectorAttrs.K: 16},
                dst_dtype=SHType.fp32,
                no_trans=False,
            )
        else:
            t_row = t_in.clone(
                shape=(1, t_in.shape[1], 1, t_in.shape[3]),
                addr=base_row_addr,
            )
            k_load, t_in_l2 = sch.load_pattern(t_row, self.block_0[0], SplitInfo(LayoutKind.K16))
            if t_in_l2.core_map is None:
                k_trans = None
                t_trans = t_in_l2
            else:
                k_trans, t_trans = sch.trans(t_in_l2, self.block_1[0], [0, 2, 1, 3])
            top_out_addr = self.block_0[1] - L2.L2_GROUP_SIZE
            k_top, t_top = sch.compute(
                KTop16,
                [t_trans],
                top_out_addr,
                attrs={VectorAttrs.K: 16},
                dst_dtype=SHType.fp32,
            )
        t_top_out = t_top.clone(shape=(32,), addr=top_out_addr, dtype=SHType.fp32)
        k_gather, t_gather = sch.noc_write(
            t_top_out,
            self.block_2[0] + lid * 128,
            NocKind.noc_gather,
            strides=None,
        )

        value_strides = [[2, tile_num, 1, 1], [1, 4, 0, 0]]
        t_gather_values = t_gather.clone(
            shape=(tile_num, 16), addr=self.block_2[0], strides=value_strides
        )
        top2_offset = 0x2000
        top2_out_addr = top_out_addr + top2_offset
        k_top2, _ = sch.compute(
            KTop16,
            [t_gather_values],
            top2_out_addr,
            attrs={VectorAttrs.K: 1},
            dst_dtype=SHType.fp32,
            no_trans=False,
        )
        k_bcast, _ = sch.noc_write(
            t_gather.clone(shape=(32,), addr=self.block_2[0], strides=None),
            self.block_2[0],
            NocKind.noc_broadcast,
            strides=None,
        )

        t_pack = self.tensor_out_list[0].clone(
            loc=BufferType.L2, addr=self.block_7[0], shape=(row_num,)
        )
        k_store, _ = sch.store_pattern(
            t_pack, self.tensor_out_list[0].addr, SplitInfo(LayoutKind.ELEMENT_WISE)
        )

        if k_load_even is not None and k_load_odd is not None:
            k_load_even.set_wbarrier(self.wbarrier)
            k_load_even.set_sbarrier([2])
            k_load_odd.set_wbarrier(self.wbarrier)
            k_load_odd.set_sbarrier([2])
            k_top_even.set_wbarrier([2])
            k_top_even.set_sbarrier([3])
            k_top_odd.set_wbarrier([2])
            k_top_odd.set_sbarrier([3])
        else:
            k_load.set_wbarrier(self.wbarrier)
            if k_trans is None:
                k_load.set_sbarrier([2])
            else:
                k_load.set_sbarrier([1])
                k_trans.set_wbarrier([1])
                k_trans.set_sbarrier([2])

            k_top.set_wbarrier([2])
            k_top.set_sbarrier([3])
        k_gather.set_wbarrier([3])
        k_gather.set_sbarrier([4])
        k_top2.set_wbarrier([4])
        k_top2.set_sbarrier([5])
        k_bcast.set_sbarrier([8])
        k_store.set_sbarrier(self.sbarrier)

        base_g2_offset = L2.L2_ABS_ADDR + top_out_addr
        base_g6_offset = L2.L2_ABS_ADDR + L2.L2_GROUP_SIZE * 6
        in_addr_group_7_offset = L2.L2_ABS_ADDR + L2.L2_GROUP_SIZE * 7
        index_offset = 0x40
        with self.job._for(i, 0, i < row_num, 1):
            with self.job._if(lid == 0):
                self.job.set_inter_barrier_semaphore(6, tile_num - 1)
                self.job.set_inter_barrier_semaphore(7, 1)

            if k_load_even is not None and k_load_odd is not None:
                with self.job._if(i & 1 == 0):
                    self.job._fn(k_load_even)
                    self.job._fn(k_top_even)
                with self.job._else():
                    self.job._fn(k_load_odd)
                    self.job._fn(k_top_odd)
            else:
                self.job._fn(k_load)
                if k_trans is not None:
                    self.job._fn(k_trans)
                self.job._fn(k_top)

            with self.job._if(lid != 0):
                self.job._fn(k_gather)
                self.job.scalar_wait(False, [4])
                self.job.scalar_set_inter_barrier([6])
                self.job.scalar_wait(True, [7])
            with self.job._else():
                self.job.scalar_wait(True, [6])
                self.job.scalar_wait(False, [3])
                code = "{\n"
                code += "uint32_t v;\n"
                for idx in range(32):
                    code += f"    v = reg32({base_g2_offset + idx * 4});\n"
                    code += f"    reg32({base_g6_offset + idx * 4}) = v;\n"
                code += "}\n"
                self.job._fn(code)
                self.job.scalar_set([4])
                self.job._fn(k_top2)
                self.job.scalar_wait(False, [5])
                code = "{\n"
                code += "uint32_t global_rank;\n"
                code += "uint32_t tile_id;\n"
                code += "uint32_t rank;\n"
                code += "uint32_t local_idx;\n"
                code += "uint32_t global_idx;\n"
                code += f"    global_rank = reg32({base_g2_offset + top2_offset + index_offset});\n"
                code += "    tile_id = global_rank >> 4;\n"
                code += "    rank = global_rank & 0xF;\n"
                code += f"    local_idx = reg32({base_g6_offset} + tile_id * 128 + 0x40 + rank * 4);\n"
                code += f"    global_idx = tile_id * {row_len} + local_idx;\n"
                code += f"    reg32({base_g6_offset}) = global_idx;\n"
                code += "}\n"
                self.job._fn(code)
                self.job._fn(k_bcast)
                self.job.scalar_wait(False, [8])
                self.job.scalar_set_inter_barrier([7])

            code = "{\n"
            code += "uint32_t global_idx;\n"
            code += f"    global_idx = reg32({base_g6_offset});\n"
            code += f"    reg32({in_addr_group_7_offset} + 4*{i}) = global_idx;\n"
            code += "}\n"
            self.job._fn(code)

        self.job._fn(k_store)

        return self.job
