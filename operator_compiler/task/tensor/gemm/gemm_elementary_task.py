from typing import List
from AGOPS.operator_compiler.base import SHTask
from AGOPS.utility import SHJob, Var, SHType, SHTensor, TensorGenerator, ParallelDataMap, L2, Expr, BufferType
from AGOPS.operator_compiler.kernel import GemmKernel, KlWDMA, SigmoidKernel
from AGOPS.operator_compiler.task.tensor.gemm.schedule import GemmKernelManager, GemmL2BufferManager
from AGOPS.operator_compiler.task.tensor.tensor_base import BarrierManager


class GemmElemTask(SHTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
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
        each_tile_const_list, weight_addr_generator = self.gen_kernel_const(each_tile_in_list[1:])
        each_tile_in_list = [each_tile_in_list[0]] + each_tile_const_list
        barrier_manager = BarrierManager(self.sbarrier + self.wbarrier)
        buffer_manager = GemmL2BufferManager(self.attrs["k_group"])
        kernel_pool = GemmKernelManager(buffer_manager, barrier_manager, GemmKernel, self.attrs["k_group"])
        kernel_pool.construct(each_tile_in_list, each_tile_out_list, self.attrs, self.sbarrier, [])

        job = SHJob()
        job.scalar_wait(False, self.wbarrier)
        job.set_tensor_generator(weight_addr_generator)
        # for ker in kernel_pool.get_load_kernel():
        #     job._fn(ker)
        job._job(kernel_pool.get_load_job())
        # for ker in kernel_pool.get_first_write_kernel():
        #     job._fn(ker)
        job._fn(kernel_pool.get_first_write_kernel())
        job._fn(kernel_pool.get_write_kernel(2))
        job._fn(kernel_pool.get_first_tensor_kernel())
        job._fn(kernel_pool.get_write_kernel(3))
        job._fn(kernel_pool.get_tensor_kernel(1))

        j = Var("j", dtype=SHType.int32)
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
        if "act_fn" in self.attrs:
            if 'use_lut' in self.attrs and self.attrs['use_lut'] == False:
                sigmoid_kernel = SigmoidKernel("sigmoid")
                attrs = self.attrs
                i_tensor = kernel_pool.lut_kernel.tensor_in_list[0].clone(strides=None)
                o_tensor = kernel_pool.lut_kernel.tensor_out_list[0].clone(strides=None)
                scalar = kernel_pool.lut_kernel.tensor_in_list[0].clone(scalar=-1, strides=None)
                sigmoid_kernel.construct([i_tensor, scalar], [o_tensor], attrs)
                sigmoid_kernel.sbarrier = kernel_pool.lut_kernel.sbarrier
                sigmoid_kernel.wbarrier = kernel_pool.lut_kernel.wbarrier
                job._fn(sigmoid_kernel)
            else:
                job._fn(kernel_pool.lut_kernel)

        if 'enable_gather_all' in self.attrs and self.attrs['enable_gather_all'] == True:
            store_kn = kernel_pool.get_store_kernel()
            wbarrier = store_kn.wbarrier
            i_ten = store_kn.tensor_in_list[0]
            o_ten = store_kn.tensor_out_list[0]
            in_buffer = i_ten.addr
            lid = Var('lid', dtype=SHType.int32)
            i_addr = in_buffer
            o_addr = in_buffer + lid * i_ten.shape[0] * i_ten.shape[1] * i_ten.shape[2] * i_ten.ele_bytes // L2.CORE_NUM
            job.scalar_wait(False, wbarrier)
            from copy import deepcopy
            i_tensor = i_ten.clone(addr=i_addr, strides=deepcopy(i_ten.strides))
            o_tensor = i_ten.clone(addr=o_addr, loc=BufferType.NOC_L2, strides=deepcopy(i_ten.strides))
            o_tensor.inter_addr_id = 5
            all2one_kernel = KlWDMA('all2one')
            all2one_kernel.construct([i_tensor], [o_tensor])
            all2one_kernel.head_addr_id = 5

            with job._if(lid == 0):
                job.set_scalar_addr_id(6)
                job.scalar_set_inter_barrier([13])
                job.scalar_wait(True, [14])
                job.scalar_set([0])
                store_i_ten = i_ten.clone(shape=(i_ten.shape[0] * self.attrs['tile_used'], i_ten.shape[1], i_ten.shape[2]))
                from copy import deepcopy
                store_i_ten.strides[0][1] *= self.attrs['tile_used']
                store_o_ten = o_ten.clone(shape=(o_ten.shape[0] * self.attrs['tile_used'], o_ten.shape[1], o_ten.shape[2]))
                store_o_ten.strides[0][0] = o_ten.shape[-2] * o_ten.shape[-1] * o_ten.ele_bytes // L2.DMA_UNITS
                store_kn.tensor_in_list = [store_i_ten]
                store_kn.tensor_out_list = [store_o_ten]
                store_kn.wbarrier = [0]
                job._fn(store_kn)

            with job._else():
                job.scalar_set([0])
                all2one_kernel.inter_wbarrier = [13]
                all2one_kernel.inter_sbarrier = [14]
                all2one_kernel.wbarrier = [0]
                all2one_kernel.sbarrier = store_kn.sbarrier
                job._fn(all2one_kernel)

        else:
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

        else:
            addr_generator = TensorGenerator(wt_stride=consts[0].size // wt_num)
        ker_consts.append(consts[0].clone(shape=wt_shape, addr_generator=addr_generator))
        if "bias" in self.attrs and self.attrs["bias"]:
            bias_shape = list(consts[1].shape)
            bias_shape.pop(0)
            ker_consts.append(consts[1].clone(shape=bias_shape))
        if "weight_quant_mode" in self.attrs and self.attrs["weight_quant_mode"] == 1:
            ker_consts.append(consts[-1].clone(shape=para_shape, addr_generator=addr_generator))
        return ker_consts, addr_generator
