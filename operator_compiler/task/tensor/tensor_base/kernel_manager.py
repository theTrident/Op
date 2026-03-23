import copy
from AGOPS.operator_compiler.kernel import AddKernel, KlRDMA, KlWDMA, TensorKernel, LutKernel
from AGOPS.operator_compiler.task.tensor.tensor_base.managers import MultiL2BufferManager, BarrierManager
from AGOPS.operator_compiler.base import SHKernel
from AGOPS.utility import BufferType, SHJob, Var, SHType


class MultiKernelManager():
    """Manage all kernels for elem gemm task."""

    def __init__(self, l2_buffer_manager, barrier_manager, tensor_kenel, k_group) -> None:
        self.lm: MultiL2BufferManager = l2_buffer_manager
        self.bm: BarrierManager = barrier_manager
        self.ten_ker: TensorKernel = tensor_kenel
        self.k_group: int = k_group
        self.group_k_load_job: SHJob = None
        self.first_write_kernel: SHKernel = None
        self.wdma_kernels = []
        self.tensor_kernels = []
        self.vector_kernels = []

    def construct(self, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier):
        tcm_in_ten = tensor_in_list[0]
        tcm_out_ten = tensor_out_list[0]

        # if self.k_group > 1:
        #     group_barriers = []
        #     for idx in range(self.k_group * 2 - 2):
        #         group_barriers.append(self.bm.aloc_inter_barrier(f'group_barrier_{idx}'))

        wt_buffer_barrier1 = self.bm.aloc_inside_barrier("wt_buffer_barrier1")
        wt_buffer_barrier2 = self.bm.aloc_inside_barrier("wt_buffer_barrier2")

        # # Load feature from TCM to L2 and group k 0 Kernel
        # group_k_kernels_0 = []
        # load_kernel = KlRDMA("rdma_tcm_to_ten_read_0")
        # load_kernel.construct([tcm_in_ten], [self.lm.gen_per_k_ten_in_tensor(tcm_in_ten, 0, 0)])
        # load_kernel.set_wbarrier(wbarrier)
        # load_kernel.set_sbarrier(self.bm.aloc_inside_barrier(load_kernel.name))
        # load_kernel.set_head_addr_id(self.k_group)
        # load_kernel.set_inter_sbarrier(self.bm.aloc_inter_barrier(load_kernel.name+"_1") + self.bm.aloc_inter_barrier(load_kernel.name+"_2"))
        # group_k_kernels_0.append(load_kernel)

        # for i in range(self.k_group - 1):
        #     w_kernel = KlWDMA(f"wdma_ten_read_0_to_pretile_ten_read_0_{i+1}")
        #     w_kernel.construct([self.lm.gen_per_k_ten_in_tensor(tcm_in_ten, 0, i)], [self.lm.gen_per_k_noc_tensor(tcm_in_ten, 0, i+1)])
        #     w_kernel.set_head_addr_id(-1)
        #     if i == 0:
        #         w_kernel.set_inter_sbarrier(group_barriers[i])
        #     else:
        #         w_kernel.set_inter_sbarrier(group_barriers[i])
        #         w_kernel.set_inter_wbarrier(group_barriers[i - 1])
        #     group_k_kernels_0.append(w_kernel)
        # if self.k_group > 1:
        #     group_k_kernels_0[1].set_wbarrier(self.bm.inquire_inside_barrier(load_kernel.name))

        # group_k_kernels_0[-1].set_sbarrier(group_k_kernels_0[-1].sbarrier + wt_buffer_barrier1 + wt_buffer_barrier2)

        # self.group_k_kernels_0 = group_k_kernels_0

        if self.k_group > 1:
            group_mid_inter_barrier = []
            for i in range((self.k_group - 1) * 2 - 1):
                group_mid_inter_barrier.append(self.bm.aloc_inter_barrier(f"group_mid_inter_barrier{i}"))
            backward_inter_barrier = []
            for i in range((self.k_group - 1) * 2 - 1):
                backward_inter_barrier.append(self.bm.aloc_inter_barrier(f"backward_inter_barrier{i}"))
            scalar_barrier = self.bm.aloc_inside_barrier("scalar_barrier")
            last_inter_barrier = self.bm.aloc_inter_barrier("last_inter_barrier")

        # Create Load feature from TCM to L2 and group k Job
        load_kernel = KlRDMA("rdma_tcm_to_ten_read_0")
        load_kernel.construct([tcm_in_ten], [self.lm.gen_per_k_ten_in_tensor(tcm_in_ten, 0, 0)])
        load_kernel.set_wbarrier(wbarrier)
        load_kernel.set_sbarrier(
            self.bm.aloc_inside_barrier(load_kernel.name) + wt_buffer_barrier1 + wt_buffer_barrier2 + self.bm.aloc_inside_barrier("all sync"))
        load_kernel.set_head_addr_id(self.k_group)
        load_kernel.set_inter_sbarrier(self.bm.aloc_inter_barrier(load_kernel.name + "_1") + self.bm.aloc_inter_barrier(load_kernel.name + "_2"))
        even_kernels = []
        odd_kernels = []
        for i in range(self.k_group - 1):
            if i == 0:
                w_kernel_even = KlWDMA(f"wdma_ten_read_0_to_pretile_ten_read_0_{i+1}_even_tile")
                w_kernel_even.construct([self.lm.gen_per_k_ten_in_tensor(tcm_in_ten, 0, i)], [self.lm.gen_per_k_noc_tensor(tcm_in_ten, 0, i + 1)])
                if i == self.k_group - 2:
                    w_kernel_even.set_sbarrier(sbarrier + scalar_barrier)
                else:
                    w_kernel_even.set_sbarrier(scalar_barrier)
                w_kernel_even.set_head_addr_id(-1)
                # w_kernel_even.set_wbarrier(self.bm.inquire_inside_barrier(load_kernel.name))
                w_kernel_even.set_inter_sbarrier(group_mid_inter_barrier[0])
                even_kernels.append(w_kernel_even)
                w_kernel_odd = KlWDMA(f"wdma_ten_read_0_to_pretile_ten_read_0_{i+1}_odd_tile")
                w_kernel_odd.construct([self.lm.gen_per_k_ten_in_tensor(tcm_in_ten, 0, i)], [self.lm.gen_per_k_noc_tensor(tcm_in_ten, 0, i + 1)])
                # w_kernel_odd.set_sbarrier(scalar_barrier)
                w_kernel_odd.set_head_addr_id(-1)
                # w_kernel_odd.set_wbarrier(self.bm.inquire_inside_barrier(load_kernel.name))
                w_kernel_odd.set_inter_wbarrier(group_mid_inter_barrier[0] + backward_inter_barrier[0])
                if i < self.k_group - 2:
                    w_kernel_odd.set_sbarrier(scalar_barrier)
                    w_kernel_odd.set_head_addr_id(-1)
                    w_kernel_odd.set_inter_sbarrier(group_mid_inter_barrier[2 * i + 1])
                else:
                    w_kernel_odd.set_head_addr_id(-1)
                    w_kernel_odd.set_inter_sbarrier(last_inter_barrier)
                odd_kernels.append(w_kernel_odd)
            else:
                w_kernel_even = KlWDMA(f"wdma_ten_read_0_to_pretile_ten_read_0_{i+1}_even_tile")
                w_kernel_even.construct([self.lm.gen_per_k_ten_in_tensor(tcm_in_ten, 0, i)], [self.lm.gen_per_k_noc_tensor(tcm_in_ten, 0, i + 1)])
                w_kernel_even.set_head_addr_id(-1)
                w_kernel_even.set_inter_wbarrier(group_mid_inter_barrier[2 * i - 1] + backward_inter_barrier[2 * i - 1])
                w_kernel_even.set_inter_sbarrier(group_mid_inter_barrier[2 * i])
                if i == self.k_group - 2:
                    w_kernel_even.set_sbarrier(sbarrier + scalar_barrier)
                else:
                    w_kernel_even.set_sbarrier(scalar_barrier)
                even_kernels.append(w_kernel_even)
                w_kernel_odd = KlWDMA(f"wdma_ten_read_0_to_pretile_ten_read_0_{i+1}_odd_tile")
                w_kernel_odd.construct([self.lm.gen_per_k_ten_in_tensor(tcm_in_ten, 0, i)], [self.lm.gen_per_k_noc_tensor(tcm_in_ten, 0, i + 1)])
                w_kernel_odd.set_inter_wbarrier(group_mid_inter_barrier[2 * i] + backward_inter_barrier[2 * i])
                if i < self.k_group - 2:
                    w_kernel_odd.set_sbarrier(scalar_barrier)
                    w_kernel_odd.set_head_addr_id(-1)
                    w_kernel_odd.set_inter_sbarrier(group_mid_inter_barrier[2 * i + 1])
                else:
                    w_kernel_odd.set_head_addr_id(-1)
                    w_kernel_odd.set_inter_sbarrier(last_inter_barrier)
                odd_kernels.append(w_kernel_odd)
        group_k_load_job = SHJob()
        group_k_load_job._fn(load_kernel)
        group_k_load_job.global_sync(self.bm.inquire_inside_barrier("all sync"))
        if len(even_kernels) > 0:
            group_k_load_job.sync_inter_barrier(self.bm.inquire_inside_barrier(load_kernel.name))
            lid = Var('lid', SHType.int32)
            with group_k_load_job._if(lid % 2 == 0):
                for idx, ker in enumerate(even_kernels):
                    group_k_load_job._fn(ker)
                    group_k_load_job.scalar_wait(False, scalar_barrier)
                    group_k_load_job.set_scalar_addr_id(1)
                    group_k_load_job.scalar_set_inter_barrier(backward_inter_barrier[2 * idx])
                group_k_load_job.scalar_wait(False, sbarrier)
                group_k_load_job.set_scalar_addr_id(-1)
                group_k_load_job.scalar_set_inter_barrier(last_inter_barrier)
            with group_k_load_job._if(lid % 2 == 1):
                for idx, ker in enumerate(odd_kernels):
                    group_k_load_job._fn(ker)
                    if idx < len(odd_kernels) - 1:
                        group_k_load_job.scalar_wait(False, scalar_barrier)
                        group_k_load_job.set_scalar_addr_id(1)
                        group_k_load_job.scalar_set_inter_barrier(backward_inter_barrier[2 * idx + 1])
            for b in backward_inter_barrier:
                self.bm.free_inter_barrier(b)  #free barrier
        self.group_k_load_job = group_k_load_job

        # first Write feature from NOC L2 to L2 Kernel
        write_kernel_first = KlWDMA("wdma_ten_read_0_to_pretile_ten_read_1_first")
        write_kernel_first.construct([self.lm.gen_ten_in_tensor(tcm_in_ten, 0)], [self.lm.gen_noc_tensor(tcm_in_ten, 1)])
        if self.k_group == 1:
            write_kernel_first.set_wbarrier(self.bm.inquire_inside_barrier(load_kernel.name) + wt_buffer_barrier1)
        else:
            write_kernel_first.set_wbarrier(wt_buffer_barrier1)
            write_kernel_first.set_inter_wbarrier(last_inter_barrier)
        write_kernel_first.set_sbarrier(self.bm.aloc_inside_barrier(write_kernel_first.name))
        write_kernel_first.set_head_addr_id(-self.k_group)
        write_kernel_first.set_inter_sbarrier(self.bm.aloc_inter_barrier(write_kernel_first.name))
        self.first_write_kernel = write_kernel_first

        # # Create feature group k 1 from NOC L2 to L2 job
        # group_k_kernel = KlWDMA(f"wdma_ten_read_0_to_pretile_ten_read_1_0")
        # group_k_kernel.construct([self.lm.gen_per_k_ten_in_tensor(tcm_in_ten, 0, self.k_group-1)], [self.lm.gen_per_k_noc_tensor(tcm_in_ten, 1, 0)])
        # if self.k_group == 1:
        #     group_k_kernel.set_wbarrier(self.bm.inquire_inside_barrier(load_kernel.name)+ wt_buffer_barrier1)
        #     group_k_kernel.set_sbarrier(self.bm.aloc_inside_barrier(group_k_kernel.name))
        #     group_k_kernel.set_head_addr_id(-self.k_group)
        #     group_k_kernel.set_inter_sbarrier(self.bm.aloc_inter_barrier(group_k_kernel.name))
        # else:
        #     group_k_kernel.set_head_addr_id(-1)
        #     group_k_kernel.set_wbarrier(wt_buffer_barrier1)
        #     group_k_kernel.set_inter_wbarrier(group_mid_inter_barrier2)
        #     group_k_kernel.set_inter_sbarrier(group_mid_inter_barrier1)
        # even_kernels = []
        # odd_kernels = []
        # for i in range(self.k_group - 1):
        #     if i == 0:
        #         w_kernel_even = KlWDMA(f"wdma_ten_read_0_to_pretile_ten_read_0_{i+1}_even_tile")
        #         w_kernel_even.construct([self.lm.gen_per_k_ten_in_tensor(tcm_in_ten, 1, i)], [self.lm.gen_per_k_noc_tensor(tcm_in_ten, 1, i+1)])
        #         w_kernel_even.set_head_addr_id(-1)
        #         w_kernel_even.set_inter_wbarrier(group_mid_inter_barrier1)
        #         w_kernel_even.set_inter_sbarrier(group_mid_inter_barrier2)
        #         even_kernels.append(w_kernel_even)
        #         w_kernel_odd = KlWDMA(f"wdma_ten_read_0_to_pretile_ten_read_0_{i+1}_odd_tile")
        #         w_kernel_odd.construct([self.lm.gen_per_k_ten_in_tensor(tcm_in_ten, 1, i)], [self.lm.gen_per_k_noc_tensor(tcm_in_ten, 1, i+1)])
        #         w_kernel_odd.set_head_addr_id(-1)
        #         w_kernel_odd.set_inter_wbarrier(group_mid_inter_barrier1 + group_mid_inter_barrier2)
        #         w_kernel_odd.set_inter_sbarrier(group_mid_inter_barrier1)
        #         odd_kernels.append(w_kernel_odd)
        #     else:
        #         w_kernel_even = KlWDMA(f"wdma_ten_read_0_to_pretile_ten_read_0_{i+1}_even_tile")
        #         w_kernel_even.construct([self.lm.gen_per_k_ten_in_tensor(tcm_in_ten, 1, i)], [self.lm.gen_per_k_noc_tensor(tcm_in_ten, 1, i+1)])
        #         w_kernel_even.set_head_addr_id(-1)
        #         w_kernel_even.set_inter_wbarrier(group_mid_inter_barrier1)
        #         w_kernel_even.set_inter_sbarrier(group_mid_inter_barrier2)
        #         if i == self.k_group - 2:
        #             w_kernel_even.set_sbarrier(self.bm.aloc_inside_barrier(group_k_kernel.name)+sbarrier)
        #         even_kernels.append(w_kernel_even)
        #         w_kernel_odd = KlWDMA(f"wdma_ten_read_0_to_pretile_ten_read_0_{i+1}_odd_tile")
        #         w_kernel_odd.construct([self.lm.gen_per_k_ten_in_tensor(tcm_in_ten, 1, i)], [self.lm.gen_per_k_noc_tensor(tcm_in_ten, 1, i+1)])
        #         w_kernel_odd.set_inter_wbarrier(group_mid_inter_barrier2)
        #         if i < self.k_group - 2:
        #             w_kernel_odd.set_head_addr_id(-1)
        #             w_kernel_odd.set_inter_sbarrier(group_mid_inter_barrier1)
        #         else:
        #             w_kernel_odd.set_sbarrier(self.bm.inquire_inside_barrier(group_k_kernel.name))
        #             w_kernel_odd.set_head_addr_id(-self.k_group)
        #             w_kernel_odd.set_inter_sbarrier(self.bm.aloc_inter_barrier(group_k_kernel.name))
        #         odd_kernels.append(w_kernel_odd)
        # group_k_write_job = SHJob()
        # group_k_write_job._fn(group_k_kernel)
        # if len(even_kernels) > 0:
        #     lid = Var('lid', SHType.int32)
        #     with group_k_write_job._if(lid % 2 == 0):
        #         for ker in even_kernels:
        #             group_k_write_job._fn(ker)
        #         group_k_write_job.scalar_wait(False, sbarrier)
        #         group_k_write_job.scalar_set_inter_barrier(-self.k_group, self.bm.inquire_inter_barrier(group_k_kernel.name))
        #         # scalar set self.bm.aloc_inter_barrier(group_k_kernel.name) to addr id - k_group
        #     with group_k_write_job._if(lid % 2 == 1):
        #         for ker in odd_kernels:
        #             group_k_write_job._fn(ker)
        # self.group_k_write_job = group_k_write_job

        # Write feature from NOC L2 to L2 Kernels
        write_kernel2 = KlWDMA("wdma_ten_read_1_to_pretile_ten_read_2")
        write_kernel2.construct([self.lm.gen_ten_in_tensor(tcm_in_ten, 1)], [self.lm.gen_noc_tensor(tcm_in_ten, 2)])
        write_kernel2.set_wbarrier(wt_buffer_barrier2)
        write_kernel2.set_inter_wbarrier(
            self.bm.inquire_inter_barrier(load_kernel.name + '_1') + self.bm.inquire_inter_barrier(write_kernel_first.name))
        write_kernel2.set_sbarrier(self.bm.aloc_inside_barrier(write_kernel2.name))
        write_kernel2.set_head_addr_id(-self.k_group)
        write_kernel2.set_inter_sbarrier(self.bm.aloc_inter_barrier(write_kernel2.name))

        write_kernel3 = KlWDMA("wdma_ten_read_2_to_pretile_ten_read_3")
        write_kernel3.construct([self.lm.gen_ten_in_tensor(tcm_in_ten, 2)], [self.lm.gen_noc_tensor(tcm_in_ten, 3)])
        write_kernel3.set_wbarrier(wt_buffer_barrier1)
        write_kernel3.set_inter_wbarrier(self.bm.inquire_inter_barrier(load_kernel.name + '_2') + self.bm.inquire_inter_barrier(write_kernel2.name))
        write_kernel3.set_sbarrier(self.bm.aloc_inside_barrier(write_kernel3.name))
        write_kernel3.set_head_addr_id(-self.k_group)
        write_kernel3.set_inter_sbarrier(self.bm.aloc_inter_barrier(write_kernel3.name))

        write_kernel0 = KlWDMA("wdma_ten_read_3_to_pretile_ten_read_0")
        write_kernel0.construct([self.lm.gen_ten_in_tensor(tcm_in_ten, 3)], [self.lm.gen_noc_tensor(tcm_in_ten, 0)])
        write_kernel0.set_wbarrier(wt_buffer_barrier2)
        write_kernel0.set_inter_wbarrier(self.bm.aloc_inter_barrier(write_kernel0.name) + self.bm.inquire_inter_barrier(write_kernel3.name))
        write_kernel0.set_sbarrier(self.bm.aloc_inside_barrier(write_kernel0.name))
        write_kernel0.set_head_addr_id(-self.k_group)
        write_kernel0.set_inter_sbarrier(self.bm.aloc_inter_barrier(write_kernel0.name + "_2"))

        write_kernel1 = KlWDMA("wdma_ten_read_0_to_pretile_ten_read_1")
        write_kernel1.construct([self.lm.gen_ten_in_tensor(tcm_in_ten, 0)], [self.lm.gen_noc_tensor(tcm_in_ten, 1)])
        write_kernel1.set_wbarrier(wt_buffer_barrier1)
        write_kernel1.set_inter_wbarrier(self.bm.aloc_inter_barrier(write_kernel1.name) + self.bm.inquire_inter_barrier(write_kernel0.name + "_2"))
        write_kernel1.set_sbarrier(self.bm.inquire_inside_barrier(write_kernel_first.name))
        write_kernel1.set_head_addr_id(-self.k_group)
        write_kernel1.set_inter_sbarrier(self.bm.inquire_inter_barrier(write_kernel_first.name))
        self.wdma_kernels = [write_kernel0, write_kernel1, write_kernel2, write_kernel3]

        tv_buffer_barrier1 = self.bm.aloc_inside_barrier("tv_buffer_barrier1")
        tv_buffer_barrier2 = self.bm.aloc_inside_barrier("tv_buffer_barrier2")
        # Tensor compute kernels
        tensor_kernel_first = self.ten_ker("tensor_ten_read_0_to_vec_write_0_first")
        tensor_kernel_first.construct([self.lm.gen_ten_in_tensor(tcm_in_ten, 0)] + tensor_in_list[1:], [self.lm.gen_vec_out_tensor(tcm_out_ten, 0)],
                                      attrs)
        tensor_kernel_first.set_wbarrier(self.bm.inquire_inside_barrier(write_kernel_first.name))
        tensor_kernel_first.set_sbarrier(
            self.bm.aloc_inside_barrier(tensor_kernel_first.name) + tv_buffer_barrier1 + tv_buffer_barrier2 + wt_buffer_barrier1)
        tensor_kernel_first.set_head_addr_id(self.k_group)
        tensor_kernel_first.set_inter_sbarrier(self.bm.inquire_inter_barrier(write_kernel0.name))

        ## TODO remove bias tensor and attr
        no_bias_attrs = copy.deepcopy(attrs)
        if "bias" in no_bias_attrs:
            del no_bias_attrs["bias"]
        tensor_kernel1 = self.ten_ker("tensor_ten_read_1_to_ten_write_1")
        tensor_kernel1.construct([self.lm.gen_ten_in_tensor(tcm_in_ten, 1)] + tensor_in_list[1:], [self.lm.gen_ten_out_tensor(tcm_out_ten, 1)],
                                 no_bias_attrs)
        tensor_kernel1.set_wbarrier(self.bm.inquire_inside_barrier(write_kernel2.name) + tv_buffer_barrier1)
        tensor_kernel1.set_sbarrier(self.bm.aloc_inside_barrier(tensor_kernel1.name) + wt_buffer_barrier2)
        tensor_kernel1.set_head_addr_id(self.k_group)
        tensor_kernel1.set_inter_sbarrier(self.bm.inquire_inter_barrier(write_kernel1.name))

        tensor_kernel2 = self.ten_ker("tensor_ten_read_2_to_ten_write_0")
        tensor_kernel2.construct([self.lm.gen_ten_in_tensor(tcm_in_ten, 2)] + tensor_in_list[1:], [self.lm.gen_ten_out_tensor(tcm_out_ten, 0)],
                                 no_bias_attrs)
        tensor_kernel2.set_wbarrier(self.bm.inquire_inside_barrier(write_kernel3.name) + tv_buffer_barrier2)
        tensor_kernel2.set_sbarrier(self.bm.aloc_inside_barrier(tensor_kernel2.name) + wt_buffer_barrier1)
        tensor_kernel2.set_head_addr_id(self.k_group)
        tensor_kernel2.set_inter_sbarrier(self.bm.inquire_inter_barrier(load_kernel.name + '_1'))

        tensor_kernel3 = self.ten_ker("tensor_ten_read_3_to_ten_write_1")
        tensor_kernel3.construct([self.lm.gen_ten_in_tensor(tcm_in_ten, 3)] + tensor_in_list[1:], [self.lm.gen_ten_out_tensor(tcm_out_ten, 1)],
                                 no_bias_attrs)
        tensor_kernel3.set_wbarrier(self.bm.inquire_inside_barrier(write_kernel0.name) + tv_buffer_barrier1)
        tensor_kernel3.set_sbarrier(self.bm.inquire_inside_barrier(tensor_kernel1.name) + wt_buffer_barrier2)
        tensor_kernel3.set_head_addr_id(self.k_group)
        tensor_kernel3.set_inter_sbarrier(self.bm.inquire_inter_barrier(load_kernel.name + '_2'))

        tensor_kernel0 = self.ten_ker("tensor_ten_read_0_to_ten_write_0")
        tensor_kernel0.construct([self.lm.gen_ten_in_tensor(tcm_in_ten, 0)] + tensor_in_list[1:], [self.lm.gen_ten_out_tensor(tcm_out_ten, 0)],
                                 no_bias_attrs)
        tensor_kernel0.set_wbarrier(self.bm.inquire_inside_barrier(write_kernel_first.name) + tv_buffer_barrier2)
        tensor_kernel0.set_sbarrier(self.bm.inquire_inside_barrier(tensor_kernel2.name) + wt_buffer_barrier1)
        tensor_kernel0.set_head_addr_id(self.k_group)
        tensor_kernel0.set_inter_sbarrier(self.bm.inquire_inter_barrier(write_kernel0.name))

        tensor_kernel_last_2 = self.ten_ker("tensor_ten_read_2_to_ten_write_0_last_2")
        tensor_kernel_last_2.construct([self.lm.gen_ten_in_tensor(tcm_in_ten, 2)] + tensor_in_list[1:], [self.lm.gen_ten_out_tensor(tcm_out_ten, 0)],
                                       no_bias_attrs)
        tensor_kernel_last_2.set_wbarrier(self.bm.inquire_inside_barrier(write_kernel3.name) + tv_buffer_barrier2 + wt_buffer_barrier2)
        tensor_kernel_last_2.set_sbarrier(self.bm.inquire_inside_barrier(write_kernel0.name) + self.bm.inquire_inside_barrier(tensor_kernel2.name))
        tensor_kernel_last_2.set_inter_wbarrier(self.bm.inquire_inter_barrier(write_kernel0.name) + self.bm.inquire_inter_barrier(write_kernel3.name))

        tensor_kernel_last_1 = self.ten_ker("tensor_ten_read_3_to_ten_write_1_last_1")
        tensor_kernel_last_1.construct([self.lm.gen_ten_in_tensor(tcm_in_ten, 3)] + tensor_in_list[1:], [self.lm.gen_ten_out_tensor(tcm_out_ten, 1)],
                                       no_bias_attrs)
        tensor_kernel_last_1.set_wbarrier(self.bm.inquire_inside_barrier(write_kernel0.name) + tv_buffer_barrier1)
        tensor_kernel_last_1.set_sbarrier(self.bm.inquire_inside_barrier(tensor_kernel1.name))
        tensor_kernel_last_1.set_inter_wbarrier(self.bm.inquire_inter_barrier(write_kernel1.name))
        self.tensor_kernels = [
            tensor_kernel_first, tensor_kernel0, tensor_kernel1, tensor_kernel2, tensor_kernel3, tensor_kernel_last_2, tensor_kernel_last_1
        ]

        # Vector compute kernels
        vector_kernel1 = AddKernel("vector_ten_write_1_and_vec_write_0_to_vec_write_1")
        vector_kernel1.construct(
            [self.lm.gen_ten_out_tensor(tcm_out_ten, 1), self.lm.gen_vec_out_tensor(tcm_out_ten, 0)], [self.lm.gen_vec_out_tensor(tcm_out_ten, 1)])
        vector_kernel1.set_wbarrier(self.bm.inquire_inside_barrier(tensor_kernel_first.name) + \
            self.bm.inquire_inside_barrier(tensor_kernel1.name))
        vector_kernel1.set_sbarrier(self.bm.aloc_inside_barrier(vector_kernel1.name) + tv_buffer_barrier1)

        vector_kernel0 = AddKernel("vector_ten_write_0_and_vec_write_1_to_vec_write_0")
        vector_kernel0.construct(
            [self.lm.gen_ten_out_tensor(tcm_out_ten, 0), self.lm.gen_vec_out_tensor(tcm_out_ten, 1)], [self.lm.gen_vec_out_tensor(tcm_out_ten, 0)])
        vector_kernel0.set_wbarrier(self.bm.inquire_inside_barrier(vector_kernel1.name) + \
            self.bm.inquire_inside_barrier(tensor_kernel2.name))
        vector_kernel0.set_sbarrier(self.bm.inquire_inside_barrier(tensor_kernel_first.name) + tv_buffer_barrier2)

        vector_kernel_last = AddKernel("vector_ten_write_1_and_vec_write_0_to_vec_write_1_last")
        vector_kernel_last.construct(
            [self.lm.gen_ten_out_tensor(tcm_out_ten, 1), self.lm.gen_vec_out_tensor(tcm_out_ten, 0)], [self.lm.gen_last_vec_out_tensor(tcm_out_ten)])
        vector_kernel_last.set_wbarrier(self.bm.inquire_inside_barrier(tensor_kernel_first.name) + \
            self.bm.inquire_inside_barrier(tensor_kernel1.name)+tv_buffer_barrier2)
        vector_kernel_last.set_sbarrier(self.bm.inquire_inside_barrier(vector_kernel1.name))
        self.vector_kernels = [vector_kernel0, vector_kernel1, vector_kernel_last]

        # Store output from L2 to TCM kernel
        if tensor_out_list[0].loc == BufferType.L2:
            self.vector_kernels[-1].set_sbarrier(sbarrier)
            tensor_out_list[0].addr = self.vector_kernels[-1].tensor_out_list[0].addr
        elif tensor_out_list[0].loc == BufferType.TCM:
            if "act_fn" in attrs:
                lut_kernel = LutKernel("lut")
                lut_kernel.construct([self.lm.gen_store_buffer_tensor(tcm_out_ten)], [self.lm.gen_ten_in_tensor(tcm_out_ten, 0)])
                lut_kernel.set_wbarrier(self.bm.inquire_inside_barrier(vector_kernel1.name))
                lut_kernel.set_sbarrier([10])
                self.lut_kernel = lut_kernel
                store_kernel = KlWDMA("wdma_vec_write_1_to_tcm")
                store_kernel.construct([self.lm.gen_ten_in_tensor(tcm_out_ten, 0)], [tensor_out_list[0]])
                store_kernel.set_wbarrier([10])
                store_kernel.set_sbarrier(sbarrier)
                self.wdma_kernels.append(store_kernel)
            else:
                store_kernel = KlWDMA("wdma_vec_write_1_to_tcm")
                store_kernel.construct([self.lm.gen_store_buffer_tensor(tcm_out_ten)], [tensor_out_list[0]])
                store_kernel.set_wbarrier(self.bm.inquire_inside_barrier(vector_kernel1.name))
                store_kernel.set_sbarrier(sbarrier)
                self.wdma_kernels.append(store_kernel)
            # store_kernel = KlWDMA("wdma_vec_write_1_to_tcm")
            # store_kernel.construct([self.lm.gen_store_buffer_tensor(tcm_out_ten)], [tensor_out_list[0]])
            # store_kernel.set_wbarrier(self.bm.inquire_inside_barrier(vector_kernel1.name))
            # store_kernel.set_sbarrier(sbarrier)
            # self.wdma_kernels.append(store_kernel)
        else:
            assert False

    def get_load_job(self):
        return self.group_k_load_job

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

    def __str__(self) -> str:
        s = '\n'
        for t in self.group_k_kernels_0:
            s += f"{t}\n"
        for t in self.group_k_kernels_1:
            s += f"{t}\n"
        for t in self.tensor_kernels:
            s += f"{t}\n"
        for t in self.vector_kernels:
            s += f"{t}\n"
        for t in self.wdma_kernels:
            s += f"{t}\n"
        return s
