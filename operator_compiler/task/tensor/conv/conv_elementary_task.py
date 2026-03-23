from typing import List
from AGOPS.operator_compiler.base import SHTask
from AGOPS.utility import SHJob, SHTensor, TensorGenerator, ParallelDataMap, L2
from AGOPS.operator_compiler.task.tensor.tensor_base import BarrierManager
from AGOPS.operator_compiler.kernel import ConvKernel
from AGOPS.operator_compiler.task.tensor.conv.schedule import ConvKernelManager, ConvL2BufferManager, calc_overlap


class ConvElemTask(SHTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.preprocess()

    def preprocess(self):
        ## gen_core_map
        tile_num, b, h, ch, w, c16 = self.tensor_in_list[0].shape
        if b == L2.CORE_NUM:
            core_map = ParallelDataMap(0, L2.CORE_NUM, list(range(L2.CORE_NUM)))
            self.tensor_in_list[0].core_map = core_map
            self.tensor_out_list[0].core_map = core_map
        elif b == 1:
            kh, kw = self.attrs["kernel_shape"]
            sh, sw = self.attrs["strides"]
            w_overlap = calc_overlap(kw, sw, 1)
            if self.attrs["pads"][0] + self.attrs["pads"][2] == 0 and w_overlap == 0:
                core_map = ParallelDataMap(-2, L2.CORE_NUM, list(range(L2.CORE_NUM)))
            else:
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
        barrier_manager = BarrierManager(self.sbarrier + self.wbarrier)
        buffer_manager = ConvL2BufferManager(self.attrs["k_group"])
        kernel_pool = ConvKernelManager(buffer_manager, barrier_manager, ConvKernel, self.attrs["k_group"])
        kernel_pool.construct(each_tile_in_list, each_tile_out_list, self.attrs, self.sbarrier, [])

        # logger.debug(kernel_pool)
        job = SHJob()
        job.scalar_wait(False, self.wbarrier)
        job.set_tensor_generator(weight_addr_generator)
        job._job(kernel_pool.get_load_job())
        job._fn(kernel_pool.get_first_write_kernel())
        job._fn(kernel_pool.get_write_kernel(2))
        job._fn(kernel_pool.get_first_tensor_kernel())
        job._fn(kernel_pool.get_write_kernel(3))
        job._fn(kernel_pool.get_tensor_kernel(1))

        # j = Var("j", dtype=SHType.int32)
        # with job._for(j, 0, j < (tile_num // self.attrs["k_group"] - 4), 4):
        for i in range(0, tile_num // self.attrs["k_group"] - 4, 4):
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
