from AGOPS.utility import SHJob, BufferType, ParallelDataMap, L2, SHType, Var
from AGOPS.operator_compiler.kernel import KlRDMA, KlWDMA, SyncKernel, SubKernel, LnKernel
from AGOPS.operator_compiler.task.vector.vector_task import VecTask
import copy


class RegInterruptTask(VecTask):

    def lower(self):
        # self.tile_split()
        t1 = self.tensor_in_list[0]
        t2 = self.tensor_in_list[1]
        t3 = self.tensor_out_list[0]

        shape1 = t1.shape[1]
        shape2 = t1.shape[2]

        t1_tile = t1.clone(name='t1_tile', shape=(shape1, shape2))
        t2_tile = t2.clone(name='t2_tile', shape=(shape1, shape2))
        t3_tile = t3.clone(name='t3_tile', shape=(shape1, shape2))

        t1_l2 = t1.clone(name='t1_l2', shape=(shape1, shape2), core_map=ParallelDataMap(0, 1, [0]), loc=BufferType.L2, addr=0, strides=None)

        t2_l2 = t2.clone(name='t2_l2',
                         shape=(shape1, shape2),
                         core_map=ParallelDataMap(0, 1, [0]),
                         loc=BufferType.L2,
                         addr=L2.L2_GROUP_SIZE,
                         strides=None)
        sub_result_l2 = t2.clone(name='t2_l2_2',
                                 shape=(shape1, shape2),
                                 core_map=ParallelDataMap(0, 1, [0]),
                                 loc=BufferType.L2,
                                 addr=L2.L2_GROUP_SIZE * 4,
                                 strides=None)
        job = SHJob()
        lid = Var('lid', SHType.int32)
        #enable float
        code_f = "void enable_float(){\n"
        code_f += "  asm volatile(\"addi t2, x0, 0x1\");\n"
        code_f += "  asm volatile(\"slli t2, t2, 13\");\n"
        code_f += "  asm volatile(\"csrrw t1, mstatus, x0\");\n"
        code_f += "  asm volatile(\"or t1, t1, t2\");\n"
        code_f += "  asm volatile(\"csrrs x0, mstatus, t1\");\n"
        code_f += "}\n"
        code_f += "enable_float();\n"
        job._fn(code_f)
        in_load_data = KlRDMA('read_data_t1')
        in_load_data.construct([t1_tile], [(t1_l2.clone())], {})
        in_load_data.set_sbarrier([1])
        job._fn(in_load_data)

        in_load_data = KlRDMA('read_data_t2')
        in_load_data.construct([t2_tile], [(t2_l2.clone())], {})
        in_load_data.set_wbarrier([1])
        in_load_data.set_sbarrier([2])
        job._fn(in_load_data)

        # sub_result_l2 = t2_l2.clone(addr=L2.L2_GROUP_SIZE *4)
        sub_kl = SubKernel("sub")
        sub_kl.construct([copy.deepcopy(t1_l2.clone()), copy.deepcopy(t2_l2.clone())], [copy.deepcopy(sub_result_l2.clone())], {})
        sub_kl.set_wbarrier([2])
        sub_kl.set_sbarrier([3, 14])
        job._fn(sub_kl)
        job.scalar_wait(False, [14])

        matrix_in_addr_group_4_offset = 0xf0420000
        with job._if(lid != -1):
            code = ""
            code += f"int32_t matrix_input_addr = {matrix_in_addr_group_4_offset};\n"
            code += "uint32_t reg = reg32(matrix_input_addr );\n"
            code += "float f = *(float*)(uint32_t*)&reg;\n"
            code += "float f_t = f - 1.0;\n"
            code += "uint32_t reg_t = *(uint32_t *)(float*)&f_t;\n"
            code += "reg32(matrix_input_addr) = reg_t;"
            job._fn(code)

        sync_kl = SyncKernel("sync")
        sync_kl.construct([], [], {'addr_id': 1})
        # sync_kl.construct([],[],{})
        sync_kl.set_wbarrier([3])
        sync_kl.set_sbarrier([5])
        job._fn(sync_kl)

        ln_kernel = LnKernel("ln")
        ln_kernel.construct([copy.deepcopy(sub_result_l2.clone())], [copy.deepcopy(t1_l2.clone())], {})
        ln_kernel.set_wbarrier([5])
        ln_kernel.set_sbarrier([6])
        job._fn(ln_kernel)

        job.scalar_wait(0, self.wbarrier)
        k_store_data = KlWDMA('store_data_t2')
        k_store_data.construct([t1_l2.clone()], [copy.deepcopy(t3_tile.clone())], {})
        k_store_data.set_wbarrier([6])
        k_store_data.set_sbarrier([15])
        job._fn(k_store_data)

        return job
