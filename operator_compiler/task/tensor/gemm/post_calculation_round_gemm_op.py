import copy
from AGOPS.operator_compiler.base import SHTask, SHKernel
from AGOPS.utility import (
    ParallelDataMap,
    SHTensor,
    L2,
    AddrGenerator,
    SHJob,
    SHType,
    TensorGenerator,
    EngineName,
    Expr,
    BufferType,
    Var,
)
from AGOPS.operator_compiler.kernel import KlRDMA, GemmKernel, KlWDMA, AddKernel
from typing import List


class PostCalcRoundGemmTask(SHTask):
    def __init__(
        self,
        name,
        tensor_in_list,
        tensor_out_list,
        attrs,
        sbarrier,
        wbarrier,
        vars_address=None,
    ):
        super().__init__(
            name,
            tensor_in_list,
            tensor_out_list,
            attrs,
            sbarrier,
            wbarrier,
            vars_address,
        )
        self.param_check()

    def param_check(self):
        if "weight_quant_mode" in self.attrs and self.attrs["weight_quant_mode"] == 1:
            assert (
                self.tensor_in_list[1].dtype == SHType.int8
                or self.tensor_in_list[1].dtype == SHType.int4
            ), "Weight dtype error!"
        if "cast_type" in self.attrs:
            assert self.tensor_in_list[1].dtype == SHType.fp8

    def lower(self):
        tile_num, n_tile_num, _, n_tile_len, _, _, _ = self.tensor_in_list[1].shape
        m_tile_len, loop_times, m_odd_len = self.tiling_m(
            self.tensor_in_list[0], self.tensor_out_list[0], n_tile_len
        )
        elem_in_tensor, in_addr_generator = self.gen_elem_tensor(
            self.tensor_in_list[0],
            EngineName.rdma,
            0,
            m_tile_len,
            tile_kh_num=n_tile_num,
        )
        elem_out_tensor, out_addr_generator = self.gen_elem_tensor(
            self.tensor_out_list[0],
            EngineName.wdma,
            0,
            m_tile_len,
            n_tile_len,
            n_tile_num,
        )
        tile_consts = self.tile_const(self.tensor_in_list[1:], self.attrs)
        elem_tasks = []
        for i in range(n_tile_num):
            elem_task = PostCalcRoundElemGemmTask(
                name=self.name + f"elem_{i}",
                tensor_in_list=[elem_in_tensor] + tile_consts[i],
                tensor_out_list=[elem_out_tensor],
                attrs=self.attrs,
                sbarrier=[14],
                wbarrier=[14],
            )
            elem_tasks.append(elem_task)

        odd_in_tensor = self.gen_odd_tensor(
            self.tensor_in_list[0], in_addr_generator, m_odd_len
        )
        odd_out_tensor = self.gen_odd_tensor(
            self.tensor_out_list[0], out_addr_generator, m_odd_len, n_tile_len
        )
        odd_tasks = []
        for i in range(n_tile_num):
            odd_task = PostCalcRoundElemGemmTask(
                name=self.name + f"odd_{i}",
                tensor_in_list=[odd_in_tensor] + tile_consts[i],
                tensor_out_list=[odd_out_tensor],
                attrs=self.attrs,
                sbarrier=[14],
                wbarrier=[14],
            )
            odd_tasks.append(odd_task)

        job = SHJob()
        job.scalar_wait(False, self.wbarrier)
        job.scalar_set([14])
        if self.vars_address:
            vars_list = self.search_vars()
            job.loading_variable(vars_list, self.vars_address)
        job.set_addr_generator(in_addr_generator)
        job.set_addr_generator(out_addr_generator)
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
        job.scalar_wait(False, [14])
        job.scalar_set(self.sbarrier)
        return job

    def tiling_m(self, in_tensor: SHTensor, out_tensor: SHTensor, tile_n_len=0):
        tile_num, kh, m, kl = in_tensor.shape
        _, nh, _, nl = out_tensor.shape
        if tile_n_len == 0:
            tile_n_len = nh
        m_tile_len = min(
            L2.L2_GROUP_SIZE * L2.CORE_NUM * 4 // (kh * kl * 2),
            L2.L2_GROUP_SIZE * L2.CORE_NUM // (tile_n_len * nl * 4),
        )
        m_tile_len = m_tile_len // 16 * 16
        loop_times = m // m_tile_len
        m_odd = m % m_tile_len
        return m_tile_len, loop_times, m_odd

    def gen_elem_tensor(
        self,
        tensor: SHTensor,
        addr_generator_engine,
        addr_generator_id,
        elem_len=16,
        tile_kh_len=0,
        tile_kh_num=1,
    ):
        tile_num, kh, m, k16 = tensor.shape
        if tile_kh_num > 1:
            addr_length = [tile_kh_num, 65535]
            addr_stride = [
                tile_kh_len * m * k16 * tensor.ele_bytes,
                elem_len * k16 * tensor.ele_bytes,
            ]
            if tile_kh_len == 0:
                tile_kh_len = kh
        else:
            addr_length = [65535]
            addr_stride = [elem_len * k16 * tensor.ele_bytes]
            tile_kh_len = kh
        addr_generator = AddrGenerator(
            addr_generator_engine,
            addr_generator_id,
            tensor.addr,
            first_flag=1,
            length=addr_length,
            stride=addr_stride,
        )
        elem_tensor = tensor.clone(
            name=tensor.name + "_elem",
            shape=(tile_num, tile_kh_len, elem_len, k16),
            addr=0,
            addr_generator=addr_generator,
            strides=[
                [elem_len * k16 * tensor.ele_bytes // L2.DMA_UNITS, tile_kh_len, 1, 1],
                [1, m * k16 * tensor.ele_bytes // L2.DMA_UNITS, 0, 0],
            ],
        )
        return elem_tensor, addr_generator

    def gen_odd_tensor(self, tensor, addr_generator, m_odd_len, tile_kh_len=0):
        tile_num, kh, m, k16 = tensor.shape
        if tile_kh_len == 0:
            tile_kh_len = kh
        if isinstance(m_odd_len, int) and m_odd_len == m:
            strides = None
        else:
            strides = [
                [m_odd_len * k16 * tensor.ele_bytes // L2.DMA_UNITS, tile_kh_len, 1, 1],
                [1, m * k16 * tensor.ele_bytes // L2.DMA_UNITS, 0, 0],
            ]
        odd_tensor = tensor.clone(
            name=tensor.name + "_elem",
            shape=(tile_num, tile_kh_len, m_odd_len, k16),
            addr=0,
            addr_generator=addr_generator,
            strides=strides,
        )
        return odd_tensor

    def tile_const(self, consts: List[SHTensor], attrs):
        tile_num, n_tile_num, _, nh, kh, n16, k16 = consts[0].shape
        tile_consts = []
        for i in range(n_tile_num):
            t_cons = []
            t_weight = consts[0].clone(
                shape=(tile_num, tile_num, nh, kh, n16, k16),
                addr=consts[0].addr + i * consts[0].size // tile_num // n_tile_num,
            )
            t_cons.append(t_weight)
            if "bias" in attrs and attrs["bias"]:
                t_bias = consts[1].clone(
                    shape=(tile_num, tile_num, nh * n16),
                    addr=consts[1].addr + i * consts[1].size // tile_num // n_tile_num,
                )
                t_cons.append(t_bias)
            if "weight_quant_mode" in self.attrs and self.attrs["weight_quant_mode"]:
                assert False, "TODO"
            tile_consts.append(t_cons)
        return tile_consts


class BufferAddr:
    load_addr = L2.L2_ADDR
    gemm_addr_ping = L2.L2_ADDR + 4 * L2.L2_GROUP_SIZE
    gemm_addr_pong = L2.L2_ADDR + 5 * L2.L2_GROUP_SIZE
    noc_addr = L2.L2_ADDR + 6 * L2.L2_GROUP_SIZE
    store_addr = L2.L2_ADDR + 7 * L2.L2_GROUP_SIZE


class Barrier:
    class inside:
        load2gemm = 0
        gemm2add_ping = 1
        gemm2add_pong = 2
        add2noc_ping = 3
        add2noc_pong = 4
        noc2gemm_ping = 5
        noc2gemm_pong = 6
        noc2add = 7

    class inter:
        noc2pertile = 0
        add2nexttile = 1


class PostCalcRoundElemGemmTask(SHTask):
    def __init__(
        self,
        name,
        tensor_in_list,
        tensor_out_list,
        attrs,
        sbarrier,
        wbarrier,
        vars_address=None,
    ):
        super().__init__(
            name,
            tensor_in_list,
            tensor_out_list,
            attrs,
            sbarrier,
            wbarrier,
            vars_address,
        )
        self.preprocess()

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
        each_tile_const_list, weight_addr_generator = self.gen_kernel_const(
            each_tile_in_list[1:]
        )
        each_tile_in_list = [each_tile_in_list[0]] + each_tile_const_list
        # mid_result_dtype = each_tile_out_list[0].dtype
        mid_result_dtype = SHType.fp32
        # gen kernel
        load_kernel = KlRDMA("load_kernel")
        load_kernel.construct(
            each_tile_in_list[:1],
            [
                self.gen_buffer_tensor(
                    each_tile_in_list[0],
                    BufferType.L2,
                    BufferAddr.load_addr,
                    enable_stride=True,
                )
            ],
        )
        tensor_kernel_first = GemmKernel("tensor_kernel_first")
        tensor_kernel_first.construct(
            [
                self.gen_buffer_tensor(
                    each_tile_in_list[0], BufferType.L2, BufferAddr.load_addr
                )
            ]
            + each_tile_const_list,
            [
                self.gen_buffer_tensor(
                    each_tile_out_list[0],
                    BufferType.L2,
                    addr=BufferAddr.store_addr,
                    dtype=mid_result_dtype,
                )
            ],
            self.attrs,
        )
        tensor_kernel_ping = GemmKernel("tensor_kernel_ping")
        tensor_kernel_ping.construct(
            [
                self.gen_buffer_tensor(
                    each_tile_in_list[0], BufferType.L2, BufferAddr.load_addr
                )
            ]
            + each_tile_const_list,
            [
                self.gen_buffer_tensor(
                    each_tile_out_list[0],
                    BufferType.L2,
                    addr=BufferAddr.gemm_addr_ping,
                    dtype=mid_result_dtype,
                )
            ],
            self.attrs,
        )
        tensor_kernel_pong = GemmKernel("tensor_kernel_pong")
        tensor_kernel_pong.construct(
            [
                self.gen_buffer_tensor(
                    each_tile_in_list[0], BufferType.L2, BufferAddr.load_addr
                )
            ]
            + each_tile_const_list,
            [
                self.gen_buffer_tensor(
                    each_tile_out_list[0],
                    BufferType.L2,
                    addr=BufferAddr.gemm_addr_pong,
                    dtype=mid_result_dtype,
                )
            ],
            self.attrs,
        )
        vector_kernel_ping = AddKernel("vector_kernel_ping")
        vector_kernel_ping.construct(
            [
                self.gen_buffer_tensor(
                    each_tile_out_list[0],
                    BufferType.L2,
                    addr=BufferAddr.gemm_addr_ping,
                    dtype=mid_result_dtype,
                ),
                self.gen_buffer_tensor(
                    each_tile_out_list[0],
                    BufferType.L2,
                    addr=BufferAddr.noc_addr,
                    dtype=mid_result_dtype,
                ),
            ],
            [
                self.gen_buffer_tensor(
                    each_tile_out_list[0],
                    BufferType.L2,
                    addr=BufferAddr.store_addr,
                    dtype=mid_result_dtype,
                )
            ],
        )
        vector_kernel_pong = AddKernel("vector_kernel_pong")
        vector_kernel_pong.construct(
            [
                self.gen_buffer_tensor(
                    each_tile_out_list[0],
                    BufferType.L2,
                    addr=BufferAddr.gemm_addr_pong,
                    dtype=mid_result_dtype,
                ),
                self.gen_buffer_tensor(
                    each_tile_out_list[0],
                    BufferType.L2,
                    addr=BufferAddr.noc_addr,
                    dtype=mid_result_dtype,
                ),
            ],
            [
                self.gen_buffer_tensor(
                    each_tile_out_list[0],
                    BufferType.L2,
                    addr=BufferAddr.store_addr,
                    dtype=mid_result_dtype,
                )
            ],
        )
        vector_kernel_last = AddKernel("vector_kernel_last")
        vector_kernel_last.construct(
            [
                self.gen_buffer_tensor(
                    each_tile_out_list[0],
                    BufferType.L2,
                    addr=BufferAddr.gemm_addr_pong,
                    dtype=mid_result_dtype,
                ),
                self.gen_buffer_tensor(
                    each_tile_out_list[0],
                    BufferType.L2,
                    addr=BufferAddr.noc_addr,
                    dtype=mid_result_dtype,
                ),
            ],
            [
                self.gen_buffer_tensor(
                    each_tile_out_list[0], BufferType.L2, addr=BufferAddr.store_addr
                )
            ],
        )
        noc_kernel = KlWDMA("noc_kernel")
        noc_kernel.construct(
            [
                self.gen_buffer_tensor(
                    each_tile_out_list[0],
                    BufferType.L2,
                    addr=BufferAddr.store_addr,
                    dtype=mid_result_dtype,
                    enable_stride=True,
                )
            ],
            [
                self.gen_buffer_tensor(
                    each_tile_out_list[0],
                    BufferType.NOC_L2,
                    addr=BufferAddr.noc_addr,
                    dtype=mid_result_dtype,
                    relative_tile_id=-1,
                    enable_stride=True,
                )
            ],
        )
        store_kernel = KlWDMA("store_kernel")
        store_kernel.construct(
            [
                self.gen_buffer_tensor(
                    each_tile_out_list[0],
                    BufferType.L2,
                    addr=BufferAddr.store_addr,
                    enable_stride=True,
                )
            ],
            each_tile_out_list[:1],
        )
        # gen task
        job = SHJob()
        job.scalar_wait(False, self.wbarrier)
        job.set_tensor_generator(weight_addr_generator)
        job._fn(
            self.set_kernel_barrier(load_kernel, sbarrier=[Barrier.inside.load2gemm])
        )
        job._fn(
            self.set_kernel_barrier(
                tensor_kernel_first,
                wbarrier=[Barrier.inside.load2gemm],
                sbarrier=[Barrier.inside.add2noc_ping, Barrier.inside.noc2gemm_ping],
                head_id=1,
                inter_sbarrier=[Barrier.inter.add2nexttile],
            )
        )
        job._fn(
            self.set_kernel_barrier(
                noc_kernel,
                wbarrier=[Barrier.inside.add2noc_ping],
                sbarrier=[Barrier.inside.noc2gemm_pong, Barrier.inside.noc2add],
                inter_wbarrier=[Barrier.inter.add2nexttile],
                head_id=-1,
                inter_sbarrier=[Barrier.inter.noc2pertile],
            )
        )
        for _ in range(0, tile_num - 2, 2):
            job._fn(
                self.set_kernel_barrier(
                    tensor_kernel_pong,
                    wbarrier=[Barrier.inside.noc2gemm_ping],
                    sbarrier=[Barrier.inside.gemm2add_pong],
                )
            )
            job._fn(
                self.set_kernel_barrier(
                    vector_kernel_pong,
                    wbarrier=[Barrier.inside.gemm2add_pong, Barrier.inside.noc2add],
                    sbarrier=[Barrier.inside.add2noc_pong],
                    inter_wbarrier=[Barrier.inter.noc2pertile],
                    head_id=1,
                    inter_sbarrier=[Barrier.inter.add2nexttile],
                )
            )
            job._fn(
                self.set_kernel_barrier(
                    noc_kernel,
                    wbarrier=[Barrier.inside.add2noc_pong],
                    sbarrier=[Barrier.inside.noc2gemm_ping, Barrier.inside.noc2add],
                    inter_wbarrier=[Barrier.inter.add2nexttile],
                    head_id=-1,
                    inter_sbarrier=[Barrier.inter.noc2pertile],
                )
            )

            job._fn(
                self.set_kernel_barrier(
                    tensor_kernel_ping,
                    wbarrier=[Barrier.inside.noc2gemm_pong],
                    sbarrier=[Barrier.inside.gemm2add_ping],
                )
            )
            job._fn(
                self.set_kernel_barrier(
                    vector_kernel_ping,
                    wbarrier=[Barrier.inside.gemm2add_ping, Barrier.inside.noc2add],
                    sbarrier=[Barrier.inside.add2noc_ping],
                    inter_wbarrier=[Barrier.inter.noc2pertile],
                    head_id=1,
                    inter_sbarrier=[Barrier.inter.add2nexttile],
                )
            )
            job._fn(
                self.set_kernel_barrier(
                    noc_kernel,
                    wbarrier=[Barrier.inside.add2noc_ping],
                    sbarrier=[Barrier.inside.noc2gemm_pong, Barrier.inside.noc2add],
                    inter_wbarrier=[Barrier.inter.add2nexttile],
                    head_id=-1,
                    inter_sbarrier=[Barrier.inter.noc2pertile],
                )
            )

        job._fn(
            self.set_kernel_barrier(
                tensor_kernel_pong,
                wbarrier=[Barrier.inside.noc2gemm_ping],
                sbarrier=[Barrier.inside.gemm2add_pong],
            )
        )
        job._fn(
            self.set_kernel_barrier(
                vector_kernel_last,
                wbarrier=[Barrier.inside.gemm2add_pong, Barrier.inside.noc2add],
                sbarrier=[Barrier.inside.add2noc_pong],
                inter_wbarrier=[Barrier.inter.noc2pertile],
            )
        )
        job._fn(
            self.set_kernel_barrier(
                store_kernel,
                wbarrier=[Barrier.inside.add2noc_pong, Barrier.inside.noc2gemm_pong],
                sbarrier=self.sbarrier,
            )
        )
        return job

    def reduce_tile_map(self, tensors):
        each_tile_tensors = []
        for ten in tensors:
            shape = list(ten.shape)
            tile_num = shape.pop(0)
            each_ten = ten.clone(shape=tuple(shape), tile_map=None)
            each_tile_tensors.append(each_ten)
        return each_tile_tensors, tile_num

    def gen_kernel_const(self, consts: List[SHTensor]):
        wt_shape = list(consts[0].shape)
        wt_num = wt_shape.pop(0)
        ker_consts = []
        wt_stride = consts[0].size // wt_num
        if "bias" in self.attrs and self.attrs["bias"]:
            bias_stride = consts[1].size // wt_num
        else:
            bias_stride = 0
        if "weight_quant_mode" in self.attrs and self.attrs["weight_quant_mode"]:
            cast_stride = consts[-1] // wt_num
        else:
            cast_stride = 0
        addr_generator = TensorGenerator(
            wt_stride=wt_stride, bias_stride=bias_stride, cast_stride=cast_stride
        )
        ker_consts.append(
            consts[0].clone(shape=wt_shape, addr_generator=addr_generator)
        )
        if "bias" in self.attrs and self.attrs["bias"]:
            bias_shape = list(consts[1].shape)
            bias_shape.pop(0)
            ker_consts.append(
                consts[1].clone(shape=bias_shape, addr_generator=addr_generator)
            )
        if "weight_quant_mode" in self.attrs and self.attrs["weight_quant_mode"]:
            assert False, "TODO"
        return ker_consts, addr_generator

    def gen_buffer_tensor(
        self,
        tensor: SHTensor,
        loc: BufferType,
        addr: int,
        relative_tile_id: int = None,
        dtype: SHType = None,
        enable_stride: bool = False,
    ):
        def gen_core_stride(tensor):
            dbyte = 2 if dtype == SHType.fp32 else 1
            if tensor.core_map.tile_num == L2.CORE_NUM:
                assert tensor.core_map.axis == -2
                stride = [
                    [
                        L2.CORE_NUM,
                        tensor.size * dbyte // L2.DMA_UNITS // L2.CORE_NUM,
                        1,
                        1,
                    ],
                    [L2.CORE_STRIDE // L2.DMA_UNITS, 1, 0, 0],
                ]
            elif tensor.core_map.tile_num == 1:
                assert tensor.core_map.axis == -2
                assert tensor.core_map.tile_id_list[0] == 0
                stride = None
            else:
                assert False
            return stride

        stride = gen_core_stride(tensor) if enable_stride else None
        return tensor.clone(
            loc=loc,
            addr=addr,
            dtype=dtype,
            strides=stride,
            addr_generator=None,
            inter_addr_id=relative_tile_id,
        )

    def set_kernel_barrier(
        self,
        kernel: SHKernel,
        sbarrier=None,
        wbarrier=None,
        inter_sbarrier=None,
        inter_wbarrier=None,
        head_id=None,
    ):
        kernel = copy.deepcopy(kernel)
        if sbarrier:
            kernel.set_sbarrier(sbarrier)
        if wbarrier:
            kernel.set_wbarrier(wbarrier)
        if head_id:
            kernel.set_head_addr_id(head_id)
        if inter_sbarrier:
            kernel.set_inter_sbarrier(inter_sbarrier)
            assert head_id is not None
        if inter_wbarrier:
            kernel.set_inter_wbarrier(inter_wbarrier)
        return kernel
