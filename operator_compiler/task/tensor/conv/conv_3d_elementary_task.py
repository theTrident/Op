import copy
from typing import List
from AGOPS.operator_compiler.base import SHTask
from AGOPS.operator_compiler.kernel import AddKernel, KlRDMA, KlWDMA, ConvKernel, KlDLT
from AGOPS.utility import SHJob, SHType, SHTensor, TensorGenerator, BufferType, ParallelDataMap, L2
from AGOPS.operator_compiler.kernel import ConvKernel
from AGOPS.operator_compiler.task.tensor.conv.schedule import calc_overlap


class Conv3dElemTask(SHTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.preprocess()

    def preprocess(self):
        ## gen_core_map
        tile_num, b, h, t, ch, w, c16 = self.tensor_in_list[0].shape
        _, _, oh, ot, och, ow, _ = self.tensor_out_list[0].shape
        if b == L2.CORE_NUM:
            core_map = ParallelDataMap(0, L2.CORE_NUM, list(range(L2.CORE_NUM)))
            self.tensor_in_list[0].core_map = core_map
            self.tensor_out_list[0].core_map = core_map
        elif b == 1:
            kt, kh, kw = self.attrs["kernel_shape"]
            st, sh, sw = self.attrs["strides"]
            w_overlap = calc_overlap(kw, sw, 1)
            # if self.attrs["pads"][0] + self.attrs["pads"][2] == 0 and w_overlap == 0 and ow % L2.CORE_NUM == 0:
            #     core_map = ParallelDataMap(-2, L2.CORE_NUM, list(range(L2.CORE_NUM)))
            # else:
            core_map = ParallelDataMap(0, 1, list(range(1)))
            self.tensor_in_list[0].core_map = core_map
            self.tensor_out_list[0].core_map = core_map
        else:
            assert False

    def lower(self):
        each_tile_in_list, tile_num = self.reduce_tile_map(self.tensor_in_list)
        each_tile_out_list, _ = self.reduce_tile_map(self.tensor_out_list)
        each_tile_const_list, weight_addr_generator = self.gen_kernel_const(each_tile_in_list[1:])
        each_tile_in_list = [each_tile_in_list[0]] + each_tile_const_list

        kernel_pool = Conv3dKernelManager()
        kernel_pool.construct(each_tile_in_list, each_tile_out_list, self.attrs, self.sbarrier, [])
        job = SHJob()
        job.scalar_wait(False, self.wbarrier)
        job.set_tensor_generator(weight_addr_generator)
        job._job(kernel_pool.get_load_job())
        job._fn(kernel_pool.get_first_write_kernel())
        job._fn(kernel_pool.get_write_kernel(2))
        job._fn(kernel_pool.get_first_tensor_kernel())
        job._fn(kernel_pool.get_write_kernel(3))
        job._fn(kernel_pool.get_tensor_kernel(1))

        for i in range(0, tile_num - 4, 4):
            job._fn(kernel_pool.get_write_kernel(0))
            job._fn(kernel_pool.get_tensor_kernel(2))
            job._fn(kernel_pool.get_vector_kernel(1))

            job._fn(kernel_pool.get_write_kernel(1))
            job._fn(kernel_pool.get_tensor_kernel(3))
            job._fn(kernel_pool.get_vector_kernel(0))

            job._fn(kernel_pool.get_write_kernel(2))
            job._fn(kernel_pool.get_tensor_kernel(0))
            job._fn(kernel_pool.get_vector_kernel(1))

            job._fn(kernel_pool.get_write_kernel(3))
            job._fn(kernel_pool.get_tensor_kernel(1))
            job._fn(kernel_pool.get_vector_kernel(0))

        job._fn(kernel_pool.get_last_2_tensor_kernel())
        job._fn(kernel_pool.get_vector_kernel(1))
        job._fn(kernel_pool.get_last_1_tensor_kernel())
        job._fn(kernel_pool.get_vector_kernel(0))
        job._fn(kernel_pool.get_last_vector_kernel())
        job._fn(kernel_pool.get_store_kernel())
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
        och, kt, ich, kh, kw, ocl, icl = wt_shape
        wt_shape = [och, kt * ich, kh, kw, ocl, icl]
        ker_consts = []
        if "weight_quant_mode" in self.attrs and self.attrs["weight_quant_mode"]:
            para_shape = list(consts[-1].shape)
            para_num = para_shape.pop(0)
            addr_generator = TensorGenerator(wt_stride=consts[0].size // wt_num, cast_stride=consts[-1].size // para_num)
            ker_consts.append(consts[0].clone(shape=wt_shape, addr_generator=addr_generator))
            ker_consts.append(consts[-1].clone(shape=para_shape, addr_generator=addr_generator))
        else:
            if consts[0].strides == None:
                addr_generator_stride = consts[0].size // wt_num
            else:
                assert consts[0].strides[0][1] == wt_num, f"consts[0].strides:{consts[0].strides}, wt_shape:{consts[0].shape} "
                addr_generator_stride = consts[0].strides[1][1] * L2.DMA_UNITS
            addr_generator = TensorGenerator(wt_stride=addr_generator_stride)
            ker_consts.append(consts[0].clone(shape=wt_shape, addr_generator=addr_generator))
            if "bias" in self.attrs and self.attrs["bias"]:
                ker_consts.append(consts[1])
        return ker_consts, addr_generator


class InsideBarrier:
    load_to_noc = 0
    noc_to_tensor_ping = 1
    noc_to_tensor_pong = 2
    tensor_to_vector_ping = 3
    tensor_to_vector_pong = 4
    vector_to_vector_ping = 5
    vector_to_vector_pong = 6
    tensor_to_noc_ping = 7
    tensor_to_noc_pong = 8
    vector_to_tensor_ping = 9
    vector_to_tensor_pong = 10
    free = 11


class InterBarrier:
    tensor_to_next_tile_ping = 0
    tensor_to_next_tile_pong = 1
    tensor_to_next_tile_ping2 = 10
    tensor_to_next_tile_pong2 = 11
    noc_to_pre_tile_ping = 2
    noc_to_pre_tile_pong = 3
    noc_to_pre_tile_ping2 = 5
    noc_to_pre_tile_pong2 = 6


class Conv3dKernelManager:

    def __init__(self) -> None:
        self.load_kernels = None
        self.first_write_kernel = None
        self.wdma_kernels = []
        self.tensor_kernels = []
        self.vector_kernels = []

    def construct(self, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier):
        tcm_in_ten = tensor_in_list[0]
        tcm_out_ten = tensor_out_list[0]
        hp, tp, lp, ep, bp, rp = attrs["pads"]

        load_kernel = KlRDMA("rdma_tcm_to_ten_read_0")
        load_kernel.construct([tcm_in_ten], [self.__gen_io_buffer_tensor(tcm_in_ten, 0, hp)])
        load_kernel.set_wbarrier(wbarrier)
        if hp > 0:
            pad_kernel = KlDLT("rdma_tcm_to_ten_read_0")
            pad_kernel.construct([self.__gen_pad_buffer_tensor(tcm_in_ten, 0, hp)], [self.__gen_pad_buffer_tensor(tcm_in_ten, 0, hp)], {
                'dlt_mode': 'imm_gen',
                'imm_value': 0
            })
            load_kernel.set_sbarrier([InsideBarrier.free])
            pad_kernel.set_wbarrier([InsideBarrier.free])
            pad_kernel.set_sbarrier([InsideBarrier.tensor_to_noc_ping, InsideBarrier.tensor_to_noc_pong])
            pad_kernel.set_head_addr_id(1)
            pad_kernel.set_inter_sbarrier([InterBarrier.tensor_to_next_tile_ping, InterBarrier.tensor_to_next_tile_pong])
        else:
            pad_kernel = None
            load_kernel.set_sbarrier([InsideBarrier.tensor_to_noc_ping, InsideBarrier.tensor_to_noc_pong])
            load_kernel.set_head_addr_id(1)
            load_kernel.set_inter_sbarrier([InterBarrier.tensor_to_next_tile_ping, InterBarrier.tensor_to_next_tile_pong])

        noc_kernel_0_to_1_first = KlWDMA("wdma_ten_read_0_to_pretile_ten_read_1_first")
        noc_kernel_0_to_1_first.construct([self.__gen_buffer_tensor(tcm_in_ten, BufferType.L2, 0, t_pad=hp)],
                                          [self.__gen_buffer_tensor(tcm_in_ten, BufferType.NOC_L2, 1, t_pad=hp)])
        noc_kernel_0_to_1_first.set_wbarrier([InsideBarrier.tensor_to_noc_ping])
        noc_kernel_0_to_1_first.set_sbarrier([InsideBarrier.noc_to_tensor_ping])
        noc_kernel_0_to_1_first.set_head_addr_id(-1)
        noc_kernel_0_to_1_first.set_inter_sbarrier([InterBarrier.noc_to_pre_tile_ping])

        noc_kernel_1_to_2 = KlWDMA("wdma_ten_read_1_to_pretile_ten_read_2")
        noc_kernel_1_to_2.construct([self.__gen_buffer_tensor(tcm_in_ten, BufferType.L2, 1, t_pad=hp)],
                                    [self.__gen_buffer_tensor(tcm_in_ten, BufferType.NOC_L2, 2, t_pad=hp)])
        noc_kernel_1_to_2.set_wbarrier([InsideBarrier.tensor_to_noc_pong])
        noc_kernel_1_to_2.set_sbarrier([InsideBarrier.noc_to_tensor_pong])
        noc_kernel_1_to_2.set_inter_wbarrier([InterBarrier.tensor_to_next_tile_ping, InterBarrier.noc_to_pre_tile_ping])
        noc_kernel_1_to_2.set_head_addr_id(-1)
        noc_kernel_1_to_2.set_inter_sbarrier([InterBarrier.noc_to_pre_tile_pong])

        noc_kernel_2_to_3 = KlWDMA("wdma_ten_read_2_to_pretile_ten_read_3")
        noc_kernel_2_to_3.construct([self.__gen_buffer_tensor(tcm_in_ten, BufferType.L2, 2, t_pad=hp)],
                                    [self.__gen_buffer_tensor(tcm_in_ten, BufferType.NOC_L2, 3, t_pad=hp)])
        noc_kernel_2_to_3.set_wbarrier([InsideBarrier.tensor_to_noc_ping])
        noc_kernel_2_to_3.set_sbarrier([InsideBarrier.noc_to_tensor_ping])
        noc_kernel_2_to_3.set_inter_wbarrier([InterBarrier.tensor_to_next_tile_pong, InterBarrier.noc_to_pre_tile_pong])
        noc_kernel_2_to_3.set_head_addr_id(-1)
        noc_kernel_2_to_3.set_inter_sbarrier([InterBarrier.noc_to_pre_tile_ping2])

        noc_kernel_3_to_0 = KlWDMA("wdma_ten_read_3_to_pretile_ten_read_0")
        noc_kernel_3_to_0.construct([self.__gen_buffer_tensor(tcm_in_ten, BufferType.L2, 3, t_pad=hp)],
                                    [self.__gen_buffer_tensor(tcm_in_ten, BufferType.NOC_L2, 0, t_pad=hp)])
        noc_kernel_3_to_0.set_wbarrier([InsideBarrier.tensor_to_noc_pong])
        noc_kernel_3_to_0.set_sbarrier([InsideBarrier.noc_to_tensor_pong])
        noc_kernel_3_to_0.set_inter_wbarrier([InterBarrier.tensor_to_next_tile_ping2, InterBarrier.noc_to_pre_tile_ping2])
        noc_kernel_3_to_0.set_head_addr_id(-1)
        noc_kernel_3_to_0.set_inter_sbarrier([InterBarrier.noc_to_pre_tile_pong2])

        noc_kernel_0_to_1 = KlWDMA("wdma_ten_read_0_to_pretile_ten_read_1")
        noc_kernel_0_to_1.construct([self.__gen_buffer_tensor(tcm_in_ten, BufferType.L2, 0, t_pad=hp)],
                                    [self.__gen_buffer_tensor(tcm_in_ten, BufferType.NOC_L2, 1, t_pad=hp)])
        noc_kernel_0_to_1.set_wbarrier([InsideBarrier.tensor_to_noc_ping])
        noc_kernel_0_to_1.set_sbarrier([InsideBarrier.noc_to_tensor_ping])
        noc_kernel_0_to_1.set_inter_wbarrier([InterBarrier.tensor_to_next_tile_pong2, InterBarrier.noc_to_pre_tile_pong2])
        noc_kernel_0_to_1.set_head_addr_id(-1)
        noc_kernel_0_to_1.set_inter_sbarrier([InterBarrier.noc_to_pre_tile_ping])

        bias_elem_attrs = self.__gen_elem_attrs(attrs)
        conv_kernel_0_to_6 = ConvKernel("tensor_ten_read_0_to_vec_write_6")
        conv_kernel_0_to_6.construct([self.__gen_buffer_tensor(tcm_in_ten, BufferType.L2, 0, t_pad=hp)] + tensor_in_list[1:],
                                     [self.__gen_buffer_tensor(tcm_out_ten, BufferType.L2, 6, dtype=SHType.fp32)], bias_elem_attrs)
        conv_kernel_0_to_6.set_wbarrier([InsideBarrier.noc_to_tensor_ping])
        conv_kernel_0_to_6.set_sbarrier([
            InsideBarrier.tensor_to_noc_ping, InsideBarrier.vector_to_vector_ping, InsideBarrier.vector_to_tensor_ping,
            InsideBarrier.vector_to_tensor_pong
        ])
        conv_kernel_0_to_6.set_head_addr_id(1)
        conv_kernel_0_to_6.set_inter_sbarrier([InterBarrier.tensor_to_next_tile_ping2])

        elem_attrs = self.__gen_elem_attrs(attrs)
        if "bias" in attrs and attrs["bias"]:
            elem_attrs["bias"] = False
        conv_kernel_1_to_5 = ConvKernel("tensor_ten_read_1_to_ten_write_5")
        conv_kernel_1_to_5.construct([self.__gen_buffer_tensor(tcm_in_ten, BufferType.L2, 1, t_pad=hp)] + tensor_in_list[1:],
                                     [self.__gen_buffer_tensor(tcm_out_ten, BufferType.L2, 5, dtype=SHType.fp32)], elem_attrs)
        conv_kernel_1_to_5.set_wbarrier([InsideBarrier.noc_to_tensor_pong, InsideBarrier.vector_to_tensor_ping])
        conv_kernel_1_to_5.set_sbarrier([InsideBarrier.tensor_to_vector_ping, InsideBarrier.tensor_to_noc_pong])
        conv_kernel_1_to_5.set_head_addr_id(1)
        conv_kernel_1_to_5.set_inter_sbarrier([InterBarrier.tensor_to_next_tile_pong2])

        conv_kernel_2_to_4 = ConvKernel("tensor_ten_read_2_to_ten_write_4")
        conv_kernel_2_to_4.construct([self.__gen_buffer_tensor(tcm_in_ten, BufferType.L2, 2, t_pad=hp)] + tensor_in_list[1:],
                                     [self.__gen_buffer_tensor(tcm_out_ten, BufferType.L2, 4, dtype=SHType.fp32)], elem_attrs)
        conv_kernel_2_to_4.set_wbarrier([InsideBarrier.noc_to_tensor_ping, InsideBarrier.vector_to_tensor_pong])
        conv_kernel_2_to_4.set_sbarrier([InsideBarrier.tensor_to_vector_pong, InsideBarrier.tensor_to_noc_ping])
        conv_kernel_2_to_4.set_head_addr_id(1)
        conv_kernel_2_to_4.set_inter_sbarrier([InterBarrier.tensor_to_next_tile_ping])

        conv_kernel_3_to_5 = ConvKernel("tensor_ten_read_3_to_ten_write_5")
        conv_kernel_3_to_5.construct([self.__gen_buffer_tensor(tcm_in_ten, BufferType.L2, 3, t_pad=hp)] + tensor_in_list[1:],
                                     [self.__gen_buffer_tensor(tcm_out_ten, BufferType.L2, 5, dtype=SHType.fp32)], elem_attrs)
        conv_kernel_3_to_5.set_wbarrier([InsideBarrier.noc_to_tensor_pong, InsideBarrier.vector_to_tensor_ping])
        conv_kernel_3_to_5.set_sbarrier([InsideBarrier.tensor_to_vector_ping, InsideBarrier.tensor_to_noc_pong])
        conv_kernel_3_to_5.set_head_addr_id(1)
        conv_kernel_3_to_5.set_inter_sbarrier([InterBarrier.tensor_to_next_tile_pong])

        conv_kernel_0_to_4 = ConvKernel("tensor_ten_read_0_to_ten_write_4")
        conv_kernel_0_to_4.construct([self.__gen_buffer_tensor(tcm_in_ten, BufferType.L2, 0, t_pad=hp)] + tensor_in_list[1:],
                                     [self.__gen_buffer_tensor(tcm_out_ten, BufferType.L2, 4, dtype=SHType.fp32)], elem_attrs)
        conv_kernel_0_to_4.set_wbarrier([InsideBarrier.noc_to_tensor_ping, InsideBarrier.vector_to_tensor_pong])
        conv_kernel_0_to_4.set_sbarrier([InsideBarrier.tensor_to_vector_pong, InsideBarrier.tensor_to_noc_ping])
        conv_kernel_0_to_4.set_head_addr_id(1)
        conv_kernel_0_to_4.set_inter_sbarrier([InterBarrier.tensor_to_next_tile_ping2])

        conv_kernel_2_to_4_last_2 = ConvKernel("tensor_ten_read_2_to_ten_write_4_last_2")
        conv_kernel_2_to_4_last_2.construct([self.__gen_buffer_tensor(tcm_in_ten, BufferType.L2, 2, t_pad=hp)] + tensor_in_list[1:],
                                            [self.__gen_buffer_tensor(tcm_out_ten, BufferType.L2, 4, dtype=SHType.fp32)], elem_attrs)
        conv_kernel_2_to_4_last_2.set_wbarrier(
            [InsideBarrier.noc_to_tensor_ping, InsideBarrier.tensor_to_noc_pong, InsideBarrier.vector_to_tensor_pong])
        conv_kernel_2_to_4_last_2.set_sbarrier([InsideBarrier.noc_to_tensor_pong, InsideBarrier.tensor_to_vector_pong])
        conv_kernel_2_to_4_last_2.set_inter_wbarrier([InterBarrier.noc_to_pre_tile_ping2, InterBarrier.tensor_to_next_tile_ping2])

        conv_kernel_3_to_5_last_1 = ConvKernel("tensor_ten_read_3_to_ten_write_5_last_1")
        conv_kernel_3_to_5_last_1.construct([self.__gen_buffer_tensor(tcm_in_ten, BufferType.L2, 3, t_pad=hp)] + tensor_in_list[1:],
                                            [self.__gen_buffer_tensor(tcm_out_ten, BufferType.L2, 5, dtype=SHType.fp32)], elem_attrs)
        conv_kernel_3_to_5_last_1.set_wbarrier([InsideBarrier.noc_to_tensor_pong, InsideBarrier.vector_to_tensor_ping])
        conv_kernel_3_to_5_last_1.set_sbarrier([InsideBarrier.tensor_to_vector_ping])
        conv_kernel_3_to_5_last_1.set_inter_wbarrier([InterBarrier.tensor_to_next_tile_pong2])

        add_kernel_56_to_7 = AddKernel("vector_ten_write_5_and_vec_write_6_to_vec_write_7")
        tmp = self.__gen_buffer_tensor(tcm_out_ten, BufferType.L2, 5, dtype=SHType.fp32)
        add_kernel_56_to_7.construct([tmp, self.__gen_buffer_tensor(tcm_out_ten, BufferType.L2, 6, dtype=SHType.fp32)]\
            , [self.__gen_buffer_tensor(tcm_out_ten, BufferType.L2, 7, dtype=SHType.fp32)])
        add_kernel_56_to_7.set_wbarrier([InsideBarrier.vector_to_vector_ping, InsideBarrier.tensor_to_vector_ping])
        add_kernel_56_to_7.set_sbarrier([InsideBarrier.vector_to_vector_pong, InsideBarrier.vector_to_tensor_ping])

        add_kernel_47_to_6 = AddKernel("vector_ten_write_4_and_vec_write_7_to_vec_write_6")
        add_kernel_47_to_6.construct([self.__gen_buffer_tensor(tcm_out_ten, BufferType.L2, 4, dtype=SHType.fp32), self.__gen_buffer_tensor(tcm_out_ten, BufferType.L2, 7, dtype=SHType.fp32)]\
            , [self.__gen_buffer_tensor(tcm_out_ten, BufferType.L2, 6, dtype=SHType.fp32)])
        add_kernel_47_to_6.set_wbarrier([InsideBarrier.vector_to_vector_pong, InsideBarrier.tensor_to_vector_pong])
        add_kernel_47_to_6.set_sbarrier([InsideBarrier.vector_to_vector_ping, InsideBarrier.vector_to_tensor_pong])

        add_kernel_56_to_7_last = AddKernel("vector_ten_write_5_and_vec_write_6_to_vec_write_7")
        add_kernel_56_to_7_last.construct([self.__gen_buffer_tensor(tcm_out_ten, BufferType.L2, 5, dtype=SHType.fp32), self.__gen_buffer_tensor(tcm_out_ten, BufferType.L2, 6, dtype=SHType.fp32)]\
            , [self.__gen_buffer_tensor(tcm_out_ten, BufferType.L2, 7)])
        add_kernel_56_to_7_last.set_wbarrier(
            [InsideBarrier.tensor_to_vector_ping, InsideBarrier.vector_to_tensor_pong, InsideBarrier.vector_to_vector_ping])
        add_kernel_56_to_7_last.set_sbarrier([InsideBarrier.tensor_to_vector_pong])

        store_kernel = KlWDMA("wdma_vec_write_7_to_tcm")
        store_kernel.construct([self.__gen_io_buffer_tensor(tcm_out_ten, 7)], [tcm_out_ten])
        store_kernel.set_wbarrier([InsideBarrier.tensor_to_vector_pong])
        store_kernel.set_sbarrier(sbarrier)

        self.load_kernels = [load_kernel, pad_kernel]
        self.first_write_kernel = noc_kernel_0_to_1_first
        self.wdma_kernels = [noc_kernel_3_to_0, noc_kernel_0_to_1, noc_kernel_1_to_2, noc_kernel_2_to_3, store_kernel]
        self.tensor_kernels = [
            conv_kernel_0_to_6, conv_kernel_0_to_4, conv_kernel_1_to_5, conv_kernel_2_to_4, conv_kernel_3_to_5, conv_kernel_2_to_4_last_2,
            conv_kernel_3_to_5_last_1
        ]
        self.vector_kernels = [add_kernel_47_to_6, add_kernel_56_to_7, add_kernel_56_to_7_last]

    def get_load_job(self):
        job = SHJob()
        job._fn(self.load_kernels[0])
        if self.load_kernels[1] is not None:
            job._fn(self.load_kernels[1])
        return job

    def get_write_kernel(self, idx, reuse=False):
        self.__check_idx(idx)
        kernel = copy.deepcopy(self.wdma_kernels[idx])
        if reuse:
            kernel.attrs["reuse"] = 1
        return kernel

    def get_first_write_kernel(self):
        return self.first_write_kernel

    def get_tensor_kernel(self, idx, reuse=False):
        self.__check_idx(idx)
        kernel = copy.deepcopy(self.tensor_kernels[1 + idx])
        if reuse:
            kernel.attrs["reuse"] = 1
        return kernel

    def get_first_tensor_kernel(self, reuse=False):
        kernel = copy.deepcopy(self.tensor_kernels[0])
        if reuse:
            kernel.attrs["reuse"] = 1
        return kernel

    def get_last_2_tensor_kernel(self, reuse=False):
        kernel = copy.deepcopy(self.tensor_kernels[-2])
        if reuse:
            kernel.attrs["reuse"] = 1
        return kernel

    def get_last_1_tensor_kernel(self, reuse=False):
        kernel = copy.deepcopy(self.tensor_kernels[-1])
        if reuse:
            kernel.attrs["reuse"] = 1
        return kernel

    def get_vector_kernel(self, idx, reuse=False):
        self.__check_idx(idx, 2)
        kernel = copy.deepcopy(copy.deepcopy(self.vector_kernels[idx]))
        if reuse:
            kernel.attrs["reuse"] = 1
        return kernel

    def get_last_vector_kernel(self, reuse=False):
        kernel = copy.deepcopy(self.vector_kernels[-1])
        if reuse:
            kernel.attrs["reuse"] = 1
        return kernel

    def get_store_kernel(self, reuse=False):
        assert len(self.wdma_kernels) == 5
        kernel = copy.deepcopy(self.wdma_kernels[-1])
        if reuse:
            kernel.attrs["reuse"] = 1
        return kernel

    def __check_idx(self, idx, ran=4):
        assert idx in [_ for _ in range(ran)]

    def __gen_elem_attrs(self, attrs):
        elem_attrs = copy.deepcopy(attrs)
        elem_attrs["pads"] = attrs["pads"][1:3] + attrs["pads"][4:6]
        elem_attrs["kernel_shape"] = attrs["kernel_shape"][1:]
        elem_attrs["strides"] = attrs["strides"][1:]
        return elem_attrs

    def __gen_io_buffer_tensor(self, tensor: SHTensor, addr_idx: int, t_pad: int = 0):
        b, h, t, ch, w, c16 = tensor.shape
        if b == 1:
            stride = None  ## TODO multi batch，if address isn't aligned, need many dma linear
        else:
            stride = [[ch * w * c16 * tensor.ele_bytes // L2.DMA_UNITS, h, t, b],
                      [
                          1, (t + t_pad) * ch * w * c16 * tensor.ele_bytes // L2.DMA_UNITS, ch * w * c16 * tensor.ele_bytes // L2.DMA_UNITS,
                          L2.CORE_STRIDE // L2.DMA_UNITS
                      ]]
        return tensor.clone(shape=[b, h, t * ch, w, c16],
                            loc=BufferType.L2,
                            addr=addr_idx * L2.L2_GROUP_SIZE + t_pad * ch * w * c16 * tensor.ele_bytes,
                            strides=stride,
                            addr_generator=None)

    def __gen_buffer_tensor(self, tensor: SHTensor, loc: BufferType, addr_idx: int, dtype: SHType = None, t_pad: int = 0):
        b, h, t, ch, w, c16 = tensor.shape
        shape = [b, h, (t + t_pad) * ch, w, c16]
        stride = None  ## TODO mutli batch
        return tensor.clone(shape=shape,
                            loc=loc,
                            addr=addr_idx * L2.L2_GROUP_SIZE,
                            dtype=dtype,
                            strides=stride,
                            addr_generator=None,
                            inter_addr_id=0 if loc == BufferType.L2 else -1)

    def __gen_pad_buffer_tensor(self, tensor: SHTensor, addr_idx: int, t_pad: int = 0):
        b, h, t, ch, w, c16 = tensor.shape
        stride = [[ch * w * c16 * tensor.ele_bytes // L2.DLT_UNITS, t_pad, h, b],
                  [
                      1, ch * w * c16 * tensor.ele_bytes // L2.DLT_UNITS,
                      (t + t_pad) * ch * w * c16 * tensor.ele_bytes // L2.DLT_UNITS, L2.CORE_STRIDE // L2.DLT_UNITS
                  ]]
        return tensor.clone(shape=[b, h, t_pad * ch, w, c16],
                            loc=BufferType.L2,
                            addr=addr_idx * L2.L2_GROUP_SIZE,
                            strides=stride,
                            addr_generator=None)

    def __str__(self) -> str:
        s = '\n'
        for t in self.load_kernels:
            s += f"{t}\n"
        for t in self.tensor_kernels:
            s += f"{t}\n"
        for t in self.vector_kernels:
            s += f"{t}\n"
        for t in self.wdma_kernels:
            s += f"{t}\n"
        return s
