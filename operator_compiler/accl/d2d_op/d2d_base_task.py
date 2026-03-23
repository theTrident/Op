from typing import List
from AGOPS.operator_compiler.base.sh_task import SHTask
from AGOPS.utility import SHTensor
from AGOPS.utility import SHJob
from AGOPS.utility import SHTensor

from AGOPS.utility import SHJob, Var, SHType, SHTensor, BufferType
from AGOPS.operator_compiler.base import SHTask
from AGOPS.operator_compiler.kernel import KlWDMA, KlRDMA

REDUCE_TILE_ID = 0


class D2DBaseTask(SHTask):

    def parameter_check(self, tensor_in_list: List[SHTensor], tensor_out_list: List[SHTensor], attrs: dict):
        pass

    def load_args(self):
        pass

    def lower(self):

        self.parameter_check(self.tensor_in_list, self.tensor_out_list, self.attrs)

        in_tensor = self.tensor_in_list[0]

        out_tensor = self.tensor_out_list[0]

        dtype = in_tensor.dtype

        ###Gen L2 Buffer
        local_l2_tensor = SHTensor(name='send_l2_tensor_buffer',
                                   dtype=SHType.bf16,
                                   shape=in_tensor.shape,
                                   addr=0x0,
                                   location=BufferType.L2,
                                   strides=None)

        remote_l2_tensor = SHTensor(name='remote_l2_tensor',
                                    dtype=SHType.bf16,
                                    shape=in_tensor.shape,
                                    addr=0x0,
                                    location=BufferType.NOC_L2,
                                    strides=None,
                                    inter_addr_id=9)

        local_l2_new_tensor = SHTensor(name='local_l2_tensor',
                                       dtype=SHType.bf16,
                                       shape=in_tensor.shape,
                                       addr=0x8000,
                                       location=BufferType.L2,
                                       strides=None)

        ####Gen job
        all_reduce_job = SHJob()

        k_read_data = KlRDMA('read_data_from_tcm')
        k_read_data.construct([in_tensor], [local_l2_tensor], {})
        k_read_data.set_sbarrier([1])

        k_send_data = KlWDMA('write_data_to_other_die')
        k_send_data.construct([local_l2_tensor], [remote_l2_tensor], {})
        k_send_data.set_head_addr_id(9)
        k_send_data.set_wbarrier([1])
        k_send_data.set_inter_sbarrier([2])

        k_store_data = KlWDMA('write_data_to_local_die')
        k_store_data.construct([local_l2_new_tensor], [out_tensor], {})
        k_store_data.set_inter_wbarrier([2])
        k_store_data.set_sbarrier([15])

        die_id = Var('die_id', SHType.int32)
        lid = Var('lid', SHType.int32)

        all_reduce_job._fn(f"int32_t die_id = GET_DIE_ID();\n")

        with all_reduce_job._if(lid == REDUCE_TILE_ID):
            all_reduce_job._fn(f"SET_ADDR_ID(9, 0x38);\n")
            all_reduce_job._fn(f"SCALAR_SET_D2D_DST_TILE(1, ring_map[lid]);\n")
            all_reduce_job._fn(k_read_data)
            all_reduce_job._fn(k_send_data)
            all_reduce_job._fn(k_store_data)
        with all_reduce_job._if(lid != REDUCE_TILE_ID):
            all_reduce_job.scalar_set([15])

        return all_reduce_job
