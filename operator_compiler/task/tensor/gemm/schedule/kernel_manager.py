import copy
from AGOPS.operator_compiler.kernel import AddKernel, KlRDMA, KlWDMA, TensorKernel
from AGOPS.operator_compiler.task.tensor.tensor_base import MultiL2BufferManager, BarrierManager, MultiKernelManager
from AGOPS.utility import BufferType, SHJob


class GemmKernelManager(MultiKernelManager):

    def __init__(self, l2_buffer_manager, barrier_manager, tensor_kenel, k_group) -> None:
        super().__init__(l2_buffer_manager, barrier_manager, tensor_kenel, k_group)


class GemmKernelManagerV2():

    def __init__(self, l2_buffer_manager, barrier_manager, tensor_kenel, k_group) -> None:
        self.lm: MultiL2BufferManager = l2_buffer_manager
        self.bm: BarrierManager = barrier_manager
        self.ten_ker: TensorKernel = tensor_kenel
        self.k_group: int = k_group
        self.rdma_kernels = []
        self.noc_jobs = []
        self.wdma_kernels = []
        self.tensor_kenels = []
        self.vector_kernels = []

    def construct(self, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier):
        tcm_in_ten = tensor_in_list[0]
        tcm_out_ten = tensor_out_list[0]

        # Create Load feature from TCM to L2 kernel
        load_kernel = KlRDMA("rdma_tcm_to_ten_read_0")
        load_kernel.construct([tcm_in_ten], [self.lm.gen_per_k_ten_in_tensor(tcm_in_ten, 0, 0)])
        load_kernel.set_wbarrier(wbarrier)
        load_kernel.set_sbarrier(self.bm.get_inside_barrier("pre_nocjob_0"))
        load_kernel.set_head_addr_id(-1)
        load_kernel.set_inter_sbarrier(self.bm.get_inter_barrier("pre_nocjob_inter"))
        self.rdma_kernels.append(load_kernel)

        # Create per tile noc group k job 0

        noc_ping_kernels = []
        noc_pong_kernels = []
        for i in range(self.k_group - 1):
            w_kernel_noc_ping = KlWDMA(f"wdma_ten_read_0_to_pretile_ten_read_1_idx_{i}_even_tile")
            w_kernel_noc_ping.construct([self.lm.gen_per_k_ten_in_tensor(tcm_in_ten, 0, i)], [self.lm.gen_per_k_noc_tensor(tcm_in_ten, 1, i)])
            if i == 0:
                w_kernel_noc_ping.set_wbarrier(self.bm.get_inside_barrier("pre_nocjob_0"))
                w_kernel_noc_ping.set_inter_wbarrier(self.bm.get_inter_barrier("pre_nocjob_inter"))
            else:
                w_kernel_noc_ping.set_inter_wbarrier(
                    self.bm.get_inter_barrier(f"forward_noc_barrier_pong_{(i-1)%2}") +
                    self.bm.get_inter_barrier(f"backward_noc_barrier_pong_{(i-1)%2}"))
            w_kernel_noc_ping.set_sbarrier(self.bm.get_inside_barrier("noc_scalar_wait_ping"))
            w_kernel_noc_ping.set_head_addr_id(-1)
            w_kernel_noc_ping.set_inter_sbarrier(self.bm.get_inter_barrier(f"backward_noc_barrier_ping_{i%2}"))
            noc_ping_kernels.append(w_kernel_noc_ping)
            # group_k_noc_job_0._fn(w_kernel_noc_ping)
            # group_k_noc_job_0.scalar_wait(False, self.bm.get_inside_barrier("noc_scalar_wait_ping"))
            # group_k_noc_job_0.scalar_set_inter_barrier(1, self.bm.get_inter_barrier(f"forward_noc_barrier_ping_{i%2}"))

            w_kernel_noc_pong = KlWDMA(f"wdma_ten_read_1_to_pretile_ten_read_0_idx_{i}_even_tile")
            w_kernel_noc_pong.construct([self.lm.gen_per_k_ten_in_tensor(tcm_in_ten, 1, i)], [self.lm.gen_per_k_noc_tensor(tcm_in_ten, 0, i + 1)])
            w_kernel_noc_pong.set_inter_wbarrier(
                self.bm.get_inter_barrier(f"forward_noc_barrier_ping_{i%2}") + self.bm.get_inter_barrier(f"backward_noc_barrier_ping_{i%2}"))
            w_kernel_noc_pong.set_sbarrier(self.bm.get_inside_barrier("noc_scalar_wait_pong"))
            w_kernel_noc_pong.set_head_addr_id(-1)
            w_kernel_noc_pong.set_inter_sbarrier(self.bm.get_inter_barrier(f"backward_noc_barrier_pong_{i%2}"))
            noc_pong_kernels.append(w_kernel_noc_pong)
            # group_k_noc_job_0._fn(w_kernel_noc_pong)
            # group_k_noc_job_0.scalar_wait(False, self.bm.get_inside_barrier("noc_scalar_wait_pong"))
            # group_k_noc_job_0.scalar_set_inter_barrier(1, self.bm.get_inter_barrier(f"forward_noc_barrier_pong_{i%2}"))
        group_k_noc_job_0 = SHJob()
        assert len(noc_ping_kernels) > 1
        group_k_noc_job_0._fn(noc_ping_kernels[0])
        group_k_noc_job_0._fn(noc_pong_kernels[0])
        group_k_noc_job_0.set_scalar_addr_id(1)
        for i in range(self.k_group - 2):
            group_k_noc_job_0.scalar_wait(False, self.bm.get_inside_barrier("noc_scalar_wait_ping"))
            group_k_noc_job_0.scalar_set_inter_barrier(self.bm.get_inter_barrier(f"forward_noc_barrier_ping_{i%2}"))
            group_k_noc_job_0._fn(noc_ping_kernels[i + 1])
            group_k_noc_job_0.scalar_wait(False, self.bm.get_inside_barrier("noc_scalar_wait_pong"))
            group_k_noc_job_0.scalar_set_inter_barrier(self.bm.get_inter_barrier(f"forward_noc_barrier_pong_{i%2}"))
            group_k_noc_job_0._fn(noc_pong_kernels[i + 1])
        group_k_noc_job_0.scalar_wait(False, self.bm.get_inside_barrier("noc_scalar_wait_ping"))
        group_k_noc_job_0.scalar_set_inter_barrier(self.bm.get_inter_barrier(f"forward_noc_barrier_ping_{(self.k_group - 2)%2}"))
        group_k_noc_job_0.scalar_wait(False, self.bm.get_inside_barrier("noc_scalar_wait_pong"))
        group_k_noc_job_0.scalar_set_inter_barrier(self.bm.get_inter_barrier(f"forward_noc_barrier_pong_{(self.k_group - 2)%2}"))
        self.noc_jobs.append(group_k_noc_job_0)

        # Create per tile noc group k last kernel first time
        w_kernel_noc_last_first = KlWDMA(f"wdma_ten_read_0_to_pretile_ten_read_1_idx_{self.k_group - 1}_even_tile_first")
        w_kernel_noc_last_first.construct([self.lm.gen_per_k_ten_in_tensor(tcm_in_ten, 0, self.k_group - 1)],
                                          [self.lm.gen_per_k_noc_tensor(tcm_in_ten, 1, self.k_group - 1)])
        w_kernel_noc_last_first.set_inter_wbarrier(
            self.bm.get_inter_barrier(f"forward_noc_barrier_pong_{(self.k_group-2)%2}") +
            self.bm.get_inter_barrier(f"backward_noc_barrier_pong_{(self.k_group-2)%2}"))
        w_kernel_noc_last_first.set_sbarrier(
            self.bm.get_inside_barrier("pre_connect_barrier_1") + self.bm.get_inside_barrier("pre_nocjob_1") +
            self.bm.get_inside_barrier("pre_tensor_barrier_0"))
        w_kernel_noc_last_first.set_head_addr_id(-1)
        w_kernel_noc_last_first.set_inter_sbarrier(
            self.bm.get_inter_barrier("noc_connect_inter_barrier") + self.bm.get_inter_barrier("tensor_to_noc_0"))
        self.wdma_kernels.append(w_kernel_noc_last_first)

        # Create connect group noc ping pong kernel 0
        w_kernel_noc_connect_0 = KlWDMA(f"wdma_ten_read_1_to_pretile_ten_read_2_connect_next_job_0")
        w_kernel_noc_connect_0.construct([self.lm.gen_per_k_ten_in_tensor(tcm_in_ten, 1, self.k_group - 1)],
                                         [self.lm.gen_per_k_noc_tensor(tcm_in_ten, 2, 0)])
        w_kernel_noc_connect_0.set_wbarrier(self.bm.get_inside_barrier("pre_connect_barrier_1"))
        w_kernel_noc_connect_0.set_inter_wbarrier(
            self.bm.get_inter_barrier("noc_connect_inter_barrier") + self.bm.get_inter_barrier("tensor_to_noc_0"))
        w_kernel_noc_connect_0.set_sbarrier(self.bm.get_inside_barrier("pre_tensor_barrier_1"))
        w_kernel_noc_connect_0.set_head_addr_id(-1)
        w_kernel_noc_connect_0.set_inter_sbarrier(self.bm.get_inter_barrier("pre_nocjob_inter"))
        self.wdma_kernels.append(w_kernel_noc_connect_0)

        # Create per tile noc group k job 1
        # group_k_noc_job_1 = SHJob()
        noc_ping_kernels = []
        noc_pong_kernels = []
        for i in range(self.k_group - 1):
            w_kernel_noc_ping = KlWDMA(f"wdma_ten_read_2_to_pretile_ten_read_3_idx_{i}_even_tile")
            w_kernel_noc_ping.construct([self.lm.gen_per_k_ten_in_tensor(tcm_in_ten, 2, i)], [self.lm.gen_per_k_noc_tensor(tcm_in_ten, 3, i)])
            if i == 0:
                w_kernel_noc_ping.set_wbarrier(self.bm.get_inside_barrier("pre_nocjob_1"))
                w_kernel_noc_ping.set_inter_wbarrier(self.bm.get_inter_barrier("pre_nocjob_inter"))
            else:
                w_kernel_noc_ping.set_inter_wbarrier(
                    self.bm.get_inter_barrier(f"forward_noc_barrier_pong_{(i-1)%2}") +
                    self.bm.get_inter_barrier(f"backward_noc_barrier_pong_{(i-1)%2}"))
            w_kernel_noc_ping.set_sbarrier(self.bm.get_inside_barrier("noc_scalar_wait_ping"))
            w_kernel_noc_ping.set_head_addr_id(-1)
            w_kernel_noc_ping.set_inter_sbarrier(self.bm.get_inter_barrier(f"backward_noc_barrier_ping_{i%2}"))
            noc_ping_kernels.append(w_kernel_noc_ping)
            # group_k_noc_job_1._fn(w_kernel_noc_ping)
            # group_k_noc_job_1.scalar_wait(False, self.bm.get_inside_barrier("noc_scalar_wait_ping"))
            # group_k_noc_job_1.scalar_set_inter_barrier(1, self.bm.get_inter_barrier(f"forward_noc_barrier_ping_{i%2}"))

            w_kernel_noc_pong = KlWDMA(f"wdma_ten_read_3_to_pretile_ten_read_2_idx_{i}_even_tile")
            w_kernel_noc_pong.construct([self.lm.gen_per_k_ten_in_tensor(tcm_in_ten, 3, i)], [self.lm.gen_per_k_noc_tensor(tcm_in_ten, 2, i + 1)])
            w_kernel_noc_pong.set_inter_wbarrier(
                self.bm.get_inter_barrier(f"forward_noc_barrier_ping_{i%2}") + self.bm.get_inter_barrier(f"backward_noc_barrier_ping_{i%2}"))
            w_kernel_noc_pong.set_sbarrier(self.bm.get_inside_barrier("noc_scalar_wait_pong"))
            w_kernel_noc_pong.set_head_addr_id(-1)
            w_kernel_noc_pong.set_inter_sbarrier(self.bm.get_inter_barrier(f"backward_noc_barrier_pong_{i%2}"))
            noc_pong_kernels.append(w_kernel_noc_pong)
            # group_k_noc_job_1._fn(w_kernel_noc_pong)
            # group_k_noc_job_1.scalar_wait(False, self.bm.get_inside_barrier("noc_scalar_wait_pong"))
            # group_k_noc_job_1.scalar_set_inter_barrier(1, self.bm.get_inter_barrier(f"forward_noc_barrier_pong_{i%2}"))
        group_k_noc_job_1 = SHJob()
        assert len(noc_ping_kernels) > 1
        group_k_noc_job_1._fn(noc_ping_kernels[0])
        group_k_noc_job_1._fn(noc_pong_kernels[0])
        for i in range(self.k_group - 2):
            group_k_noc_job_1.scalar_wait(False, self.bm.get_inside_barrier("noc_scalar_wait_ping"))
            group_k_noc_job_1.scalar_set_inter_barrier(self.bm.get_inter_barrier(f"forward_noc_barrier_ping_{i%2}"))
            group_k_noc_job_1._fn(noc_ping_kernels[i + 1])
            group_k_noc_job_1.scalar_wait(False, self.bm.get_inside_barrier("noc_scalar_wait_pong"))
            group_k_noc_job_1.scalar_set_inter_barrier(self.bm.get_inter_barrier(f"forward_noc_barrier_pong_{i%2}"))
            group_k_noc_job_1._fn(noc_pong_kernels[i + 1])
        group_k_noc_job_1.scalar_wait(False, self.bm.get_inside_barrier("noc_scalar_wait_ping"))
        group_k_noc_job_1.scalar_set_inter_barrier(self.bm.get_inter_barrier(f"forward_noc_barrier_ping_{(self.k_group - 2)%2}"))
        group_k_noc_job_1.scalar_wait(False, self.bm.get_inside_barrier("noc_scalar_wait_pong"))
        group_k_noc_job_1.scalar_set_inter_barrier(self.bm.get_inter_barrier(f"forward_noc_barrier_pong_{(self.k_group - 2)%2}"))
        self.noc_jobs.append(group_k_noc_job_1)

        # Create per tile noc group k last kernel 1
        w_kernel_noc_last_1 = KlWDMA(f"wdma_ten_read_2_to_pretile_ten_read_3_idx_{self.k_group - 1}_even_tile_1")
        w_kernel_noc_last_1.construct([self.lm.gen_per_k_ten_in_tensor(tcm_in_ten, 2, self.k_group - 1)],
                                      [self.lm.gen_per_k_noc_tensor(tcm_in_ten, 3, self.k_group - 1)])
        w_kernel_noc_last_1.set_inter_wbarrier(
            self.bm.get_inter_barrier(f"forward_noc_barrier_pong_{(self.k_group-2)%2}") +
            self.bm.get_inter_barrier(f"backward_noc_barrier_pong_{(self.k_group-2)%2}"))
        w_kernel_noc_last_1.set_sbarrier(self.bm.get_inside_barrier("pre_tensor_barrier_0"))
        w_kernel_noc_last_1.set_head_addr_id(-1)
        w_kernel_noc_last_1.set_inter_sbarrier(self.bm.get_inter_barrier("noc_connect_inter_barrier"))
        self.wdma_kernels.append(w_kernel_noc_last_1)

        # Create connect group noc ping pong kernel 1
        w_kernel_noc_connect_1 = KlWDMA(f"wdma_ten_read_3_to_pretile_ten_read_0_connect_next_job_1")
        w_kernel_noc_connect_1.construct([self.lm.gen_per_k_ten_in_tensor(tcm_in_ten, 3, self.k_group - 1)],
                                         [self.lm.gen_per_k_noc_tensor(tcm_in_ten, 0, 0)])
        w_kernel_noc_connect_1.set_wbarrier(self.bm.get_inside_barrier("pre_connect_barrier_0"))
        w_kernel_noc_connect_1.set_inter_wbarrier(
            self.bm.get_inter_barrier("noc_connect_inter_barrier") + self.bm.get_inter_barrier("tensor_to_noc_1"))
        w_kernel_noc_connect_1.set_sbarrier(self.bm.get_inside_barrier("pre_tensor_barrier_1"))
        w_kernel_noc_connect_1.set_head_addr_id(-1)
        w_kernel_noc_connect_1.set_inter_sbarrier(self.bm.get_inter_barrier("pre_nocjob_inter"))
        self.wdma_kernels.append(w_kernel_noc_connect_1)

        # Create per tile noc group k last kernel 0
        w_kernel_noc_last_0 = KlWDMA(f"wdma_ten_read_0_to_pretile_ten_read_1_idx_{self.k_group - 1}_even_tile_0")
        w_kernel_noc_last_0.construct([self.lm.gen_per_k_ten_in_tensor(tcm_in_ten, 0, self.k_group - 1)],
                                      [self.lm.gen_per_k_noc_tensor(tcm_in_ten, 1, self.k_group - 1)])
        w_kernel_noc_last_0.set_inter_wbarrier(
            self.bm.get_inter_barrier(f"forward_noc_barrier_pong_{(self.k_group-2)%2}") +
            self.bm.get_inter_barrier(f"backward_noc_barrier_pong_{(self.k_group-2)%2}"))
        w_kernel_noc_last_0.set_sbarrier(self.bm.get_inside_barrier("pre_tensor_barrier_0"))
        w_kernel_noc_last_0.set_head_addr_id(-1)
        w_kernel_noc_last_0.set_inter_sbarrier(self.bm.get_inter_barrier("noc_connect_inter_barrier"))
        self.wdma_kernels.append(w_kernel_noc_last_0)

        # Tensor compute kernels
        tensor_kernel_first = self.ten_ker("tensor_ten_read_0_to_vec_write_0_first")
        tensor_kernel_first.construct([self.lm.gen_ten_in_tensor(tcm_in_ten, 0)] + tensor_in_list[1:], [self.lm.gen_vec_out_tensor(tcm_out_ten, 0)],
                                      attrs)
        tensor_kernel_first.set_wbarrier(self.bm.get_inside_barrier("pre_tensor_barrier_0"))
        tensor_kernel_first.set_sbarrier(self.bm.get_inside_barrier("vec_to_vec_barrier_0") + self.bm.get_inside_barrier("vec_to_ten_barrier_0") + \
            self.bm.get_inside_barrier("vec_to_ten_barrier_1") + self.bm.get_inside_barrier("pre_connect_barrier_0"))
        tensor_kernel_first.set_head_addr_id(1)
        tensor_kernel_first.set_inter_sbarrier(self.bm.get_inter_barrier("tensor_to_noc_1"))

        ## TODO remove bias tensor and attr
        tensor_kernel1 = self.ten_ker("tensor_ten_read_1_to_ten_write_1")
        tensor_kernel1.construct([self.lm.gen_ten_in_tensor(tcm_in_ten, 1)] + tensor_in_list[1:], [self.lm.gen_ten_out_tensor(tcm_out_ten, 1)], attrs)
        tensor_kernel1.set_wbarrier(self.bm.get_inside_barrier("pre_tensor_barrier_1") + self.bm.get_inside_barrier("vec_to_ten_barrier_1"))
        tensor_kernel1.set_sbarrier(self.bm.get_inside_barrier("ten_to_vec_barrier_1") + self.bm.get_inside_barrier("pre_nocjob_0"))

        tensor_kernel2 = self.ten_ker("tensor_ten_read_2_to_ten_write_0")
        tensor_kernel2.construct([self.lm.gen_ten_in_tensor(tcm_in_ten, 2)] + tensor_in_list[1:], [self.lm.gen_ten_out_tensor(tcm_out_ten, 0)], attrs)
        tensor_kernel2.set_wbarrier(self.bm.get_inside_barrier("pre_tensor_barrier_0") + self.bm.get_inside_barrier("vec_to_ten_barrier_0"))
        tensor_kernel2.set_sbarrier(self.bm.get_inside_barrier("ten_to_vec_barrier_0") + self.bm.get_inside_barrier("pre_connect_barrier_1"))
        tensor_kernel2.set_head_addr_id(1)
        tensor_kernel2.set_inter_sbarrier(self.bm.get_inter_barrier("tensor_to_noc_0"))

        tensor_kernel3 = self.ten_ker("tensor_ten_read_3_to_ten_write_1")
        tensor_kernel3.construct([self.lm.gen_ten_in_tensor(tcm_in_ten, 3)] + tensor_in_list[1:], [self.lm.gen_ten_out_tensor(tcm_out_ten, 1)], attrs)
        tensor_kernel3.set_wbarrier(self.bm.get_inside_barrier("pre_tensor_barrier_1") + self.bm.get_inside_barrier("vec_to_ten_barrier_1"))
        tensor_kernel3.set_sbarrier(self.bm.get_inside_barrier("ten_to_vec_barrier_1") + self.bm.get_inside_barrier("pre_nocjob_1"))

        tensor_kernel0 = self.ten_ker("tensor_ten_read_0_to_ten_write_0")
        tensor_kernel0.construct([self.lm.gen_ten_in_tensor(tcm_in_ten, 0)] + tensor_in_list[1:], [self.lm.gen_ten_out_tensor(tcm_out_ten, 0)], attrs)
        tensor_kernel0.set_wbarrier(self.bm.get_inside_barrier("pre_tensor_barrier_0") + self.bm.get_inside_barrier("vec_to_ten_barrier_0"))
        tensor_kernel0.set_sbarrier(self.bm.get_inside_barrier("ten_to_vec_barrier_0") + self.bm.get_inside_barrier("pre_connect_barrier_0"))
        tensor_kernel0.set_head_addr_id(1)
        tensor_kernel0.set_inter_sbarrier(self.bm.get_inter_barrier("tensor_to_noc_1"))

        tensor_kernel_last = self.ten_ker("tensor_ten_read_3_to_ten_write_1_last")
        tensor_kernel_last.construct([self.lm.gen_ten_in_tensor(tcm_in_ten, 3)] + tensor_in_list[1:], [self.lm.gen_ten_out_tensor(tcm_out_ten, 1)],
                                     attrs)
        tensor_kernel_last.set_wbarrier(self.bm.get_inside_barrier("pre_connect_barrier_1") + self.bm.get_inside_barrier("vec_to_ten_barrier_1") \
                                        + self.bm.get_inside_barrier("pre_connect_barrier_0") + self.bm.get_inside_barrier("pre_nocjob_0"))
        tensor_kernel_last.set_inter_wbarrier(
            self.bm.get_inter_barrier("tensor_to_noc_0") + self.bm.get_inter_barrier("tensor_to_noc_1") +
            self.bm.get_inter_barrier("noc_connect_inter_barrier"))
        tensor_kernel_last.set_sbarrier(self.bm.get_inside_barrier("ten_to_vec_barrier_1"))

        self.tensor_kernels = [tensor_kernel_first, tensor_kernel0, tensor_kernel1, tensor_kernel2, tensor_kernel3, tensor_kernel_last]

        # Vector compute kernels
        vector_kernel1 = AddKernel("vector_ten_write_1_and_vec_write_0_to_vec_write_1")
        vector_kernel1.construct(
            [self.lm.gen_ten_out_tensor(tcm_out_ten, 1), self.lm.gen_vec_out_tensor(tcm_out_ten, 0)], [self.lm.gen_vec_out_tensor(tcm_out_ten, 1)])
        vector_kernel1.set_wbarrier(self.bm.get_inside_barrier("vec_to_vec_barrier_0") + self.bm.get_inside_barrier("ten_to_vec_barrier_1"))
        vector_kernel1.set_sbarrier(self.bm.get_inside_barrier("vec_to_vec_barrier_1") + self.bm.get_inside_barrier("vec_to_ten_barrier_1"))

        vector_kernel0 = AddKernel("vector_ten_write_0_and_vec_write_1_to_vec_write_0")
        vector_kernel0.construct(
            [self.lm.gen_ten_out_tensor(tcm_out_ten, 0), self.lm.gen_vec_out_tensor(tcm_out_ten, 1)], [self.lm.gen_vec_out_tensor(tcm_out_ten, 0)])
        vector_kernel0.set_wbarrier(self.bm.get_inside_barrier("vec_to_vec_barrier_1") + self.bm.get_inside_barrier("ten_to_vec_barrier_0"))
        vector_kernel0.set_sbarrier(self.bm.get_inside_barrier("vec_to_vec_barrier_0") + self.bm.get_inside_barrier("vec_to_ten_barrier_0"))

        vector_kernel_last = AddKernel("vector_ten_write_1_and_vec_write_0_to_vec_write_1_last")
        vector_kernel_last.construct(
            [self.lm.gen_ten_out_tensor(tcm_out_ten, 1), self.lm.gen_vec_out_tensor(tcm_out_ten, 0)], [self.lm.gen_last_vec_out_tensor(tcm_out_ten)])
        vector_kernel_last.set_wbarrier(self.bm.get_inside_barrier("vec_to_vec_barrier_0") + self.bm.get_inside_barrier("ten_to_vec_barrier_1") + \
                                        self.bm.get_inside_barrier("vec_to_ten_barrier_0"))
        vector_kernel_last.set_sbarrier(self.bm.get_inside_barrier("vec_to_vec_barrier_1"))
        self.vector_kernels = [vector_kernel0, vector_kernel1, vector_kernel_last]

        # Store output from L2 to TCM kernel
        if tensor_out_list[0].loc == BufferType.L2:
            self.vector_kernels[-1].set_sbarrier(sbarrier)
            tensor_out_list[0].addr = self.vector_kernels[-1].tensor_out_list[0].addr
        elif tensor_out_list[0].loc == BufferType.TCM:
            store_kernel = KlWDMA("wdma_vec_write_1_to_tcm")
            store_kernel.construct([self.lm.gen_store_buffer_tensor(tcm_out_ten)], [tensor_out_list[0]])
            store_kernel.set_wbarrier(self.bm.get_inside_barrier("vec_to_vec_barrier_1"))
            store_kernel.set_sbarrier(sbarrier)
            self.wdma_kernels.append(store_kernel)
        else:
            assert False

    def get_load_kernel(self):
        return self.rdma_kernels[0]

    def get_noc_job(self, pingpong=0):
        self.__check_idx(pingpong, 2)
        return self.noc_jobs[pingpong]

    def get_first_noc_last_kernel(self):
        return self.wdma_kernels[0]

    def get_noc_last_kernel(self, pingpong=0):
        if pingpong == 0:
            return self.wdma_kernels[4]
        elif pingpong == 1:
            return self.wdma_kernels[2]
        else:
            assert False

    def get_noc_connect_kernel(self, pingpong):
        self.__check_idx(pingpong, 2)
        return self.wdma_kernels[2 * pingpong + 1]

    def get_tensor_kernel(self, idx):
        self.__check_idx(idx)
        kernel = copy.deepcopy(self.tensor_kernels[1 + idx])
        return kernel

    def get_first_tensor_kernel(self):
        kernel = copy.deepcopy(self.tensor_kernels[0])
        return kernel

    def get_last_tensor_kernel(self):
        kernel = copy.deepcopy(self.tensor_kernels[-1])
        return kernel

    def get_vector_kernel(self, idx):
        self.__check_idx(idx, 2)
        kernel = copy.deepcopy(copy.deepcopy(self.vector_kernels[idx]))
        return kernel

    def get_last_vector_kernel(self):
        kernel = copy.deepcopy(self.vector_kernels[-1])
        return kernel

    def get_store_kernel(self):
        kernel = copy.deepcopy(self.wdma_kernels[-1])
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
