from copy import deepcopy
from AGOPS.operator_compiler.task.tensor.attention.schedule.scheduler import PrefillMHAScheduler
from AGOPS.utility import SHJob, Var, SHType, partition_integer, gen_round_times
# from AGOPS.operator_compiler.task.tensor.attention.schedule.buffer_allocator import FAKnGenerator
# from AGOPS.operator_compiler.task.tensor.attention.schedule.memory import MemoryInfo
from AGOPS.operator_compiler.task.tensor.attention.helper import BarrierPool
from AGOPS.operator_compiler.task.tensor.attention.schedule.buffer_manage import KernelProxy
from AGOPS.operator_compiler.task.tensor.attention.schedule.kernel_pool import KernelPool
from AGOPS.operator_compiler.task.tensor.attention.helper.common import SplitMode, Algorithm, AttentionType


class FlashAttentionScheduler(PrefillMHAScheduler):

    def __init__(self, i_list, sbarrier, wbarrier, attrs, round_times, k_idx, v_idx) -> None:
        super().__init__(i_list, sbarrier, wbarrier, attrs, round_times, k_idx, v_idx)

    def first_iter(self, tensor_gens, sch, norm_or_remain):
        job = SHJob()
        lid = Var('lid', dtype=SHType.int32)
        with job._if(lid % 2 == 0):
            even_load_q_kn = tensor_gens.gen_sp_load_q_kn(0, norm_or_remain, True, gens=self.addr_gens[0][0])
            self.kp.set_barrier(even_load_q_kn, [2], [0])
            job._fn(even_load_q_kn)

        with job._else():
            odd_load_q_kn = tensor_gens.gen_sp_load_q_kn(0, norm_or_remain, True, gens=self.addr_gens[1][0])
            self.kp.set_barrier(odd_load_q_kn, [2], [0])
            job._fn(odd_load_q_kn)

        mm1_kn = tensor_gens.gen_mm1_kn(sch, [norm_or_remain, True], 0)
        self.kp.set_kn_attrs(mm1_kn, self.ka.gen_matmul_1_attrs(False, True))
        self.kp.set_barrier(mm1_kn, [3], [2, 1])
        job._fn(mm1_kn)

        rdm_kn = tensor_gens.gen_rdm_kn(sch.first_S_cur, sch.first_m_i, [norm_or_remain, True])
        self.kp.set_barrier(rdm_kn, [], [3])
        job._fn(rdm_kn)

        sub_exp_kn = tensor_gens.gen_subexp_kn([sch.first_S_cur, sch.first_m_i], sch.first_P_cur, [norm_or_remain, True])
        self.kp.set_barrier(sub_exp_kn, [4, 2], [])
        self.kp.set_kn_attrs(sub_exp_kn, {'align_enable': True})
        job._fn(sub_exp_kn)

        v2t_kn = tensor_gens.gen_v2t_kn(sch.first_P_cur, sch.tensor_i, [norm_or_remain, True])
        self.kp.set_barrier(v2t_kn, [5], [4])
        job._fn(v2t_kn)

        rds_kn = tensor_gens.gen_rds_kn(sch.first_P_cur, sch.first_l_i, [norm_or_remain, True])
        self.kp.set_barrier(rds_kn, [6], [5])
        job._fn(rds_kn)

        mm1_kn = tensor_gens.gen_mm1_kn(sch, [norm_or_remain, True], 1)
        self.kp.set_kn_attrs(mm1_kn, self.ka.gen_matmul_1_attrs(False, True))
        self.kp.set_barrier(mm1_kn, [11], [2])
        job._fn(mm1_kn)

        mm2_kn = tensor_gens.gen_sp_mm2_kn(sch.tensor_i, sch.even_O_tmp, [norm_or_remain, True], 0)
        self.kp.set_barrier(mm2_kn, [7], [6])
        self.kp.set_kn_attrs(mm2_kn, self.ka.gen_matmul_2_attrs(False))
        job._fn(mm2_kn)

        update_kn = tensor_gens.gen_update_global_max_kn([sch.S_next, sch.first_m_i_old], sch.first_m_i_new, [norm_or_remain, True])
        self.kp.set_barrier(update_kn, [], [11])
        job._fn(update_kn)

        first_sub_exp_kn = tensor_gens.gen_subexp_kn([sch.S_next, sch.first_m_i_new], sch.first_P_next, [norm_or_remain, True])
        self.kp.set_barrier(first_sub_exp_kn, [9], [])
        self.kp.set_kn_attrs(first_sub_exp_kn, {'align_enable': True})
        job._fn(first_sub_exp_kn)

        second_mm1_kn = tensor_gens.gen_mm1_kn(sch, [norm_or_remain, True], 2)
        self.kp.set_kn_attrs(second_mm1_kn, self.ka.gen_matmul_1_attrs(False, True))
        self.kp.set_barrier(second_mm1_kn, [8, 14], [9])
        job._fn(second_mm1_kn)

        first_rds_kn = tensor_gens.gen_rds_kn(sch.first_P_next, sch.first_l_tmp, [norm_or_remain, True])
        self.kp.set_barrier(first_rds_kn, [12], [7])
        job._fn(first_rds_kn)

        first_v2t_kn = tensor_gens.gen_v2t_kn(sch.first_P_next, sch.tensor_i, [norm_or_remain, True])
        self.kp.set_barrier(first_v2t_kn, [13], [12])
        job._fn(first_v2t_kn)

        first_vec_sub_exp_kn = tensor_gens.gen_subexp_kn([sch.first_m_i_old, sch.first_m_i_new], sch.scale_o, [norm_or_remain, True], True)
        self.kp.set_barrier(first_vec_sub_exp_kn, [], [14])
        job._fn(first_vec_sub_exp_kn)

        l_i_kn = tensor_gens.gen_mul_add_kn([sch.scale_o, sch.first_l_old, sch.first_l_tmp], sch.second_l_i, norm_or_remain)
        self.kp.set_barrier(l_i_kn, [], [13])
        job._fn(l_i_kn)

        mul_kn = tensor_gens.gen_sp_mul_kn([sch.even_O_tmp, sch.scale_o], sch.first_O_i, norm_or_remain)
        self.kp.set_barrier(mul_kn, [10, 4], [])
        job._fn(mul_kn)

        return job

    def large_first_iter(self, tensor_gens, sch, norm_or_remain):
        job = SHJob()
        load_q_kn = tensor_gens.gen_load_q_kn(0, norm_or_remain, True)
        self.kp.set_barrier(load_q_kn, [2], [0])
        job._fn(load_q_kn)

        mm1_kn = tensor_gens.gen_mm1_kn(sch, [norm_or_remain, True], 0)
        self.kp.set_kn_attrs(mm1_kn, self.ka.gen_matmul_1_attrs(False, True))
        self.kp.set_barrier(mm1_kn, [3], [2, 1])
        job._fn(mm1_kn)

        rdm_kn = tensor_gens.gen_rdm_kn(sch.first_S_cur, sch.first_m_i, [norm_or_remain, True])
        self.kp.set_barrier(rdm_kn, [], [3])
        job._fn(rdm_kn)

        sub_exp_kn = tensor_gens.gen_subexp_kn([sch.first_S_cur, sch.first_m_i], sch.first_P_cur, [norm_or_remain, True])
        self.kp.set_barrier(sub_exp_kn, [4, 2], [])
        self.kp.set_kn_attrs(sub_exp_kn, {'align_enable': True})
        job._fn(sub_exp_kn)

        v2t_kn = tensor_gens.gen_v2t_kn(sch.first_P_cur, sch.tensor_i, [norm_or_remain, True])
        self.kp.set_barrier(v2t_kn, [5], [4])
        job._fn(v2t_kn)

        rds_kn = tensor_gens.gen_rds_kn(sch.first_P_cur, sch.first_l_i, [norm_or_remain, True])
        self.kp.set_barrier(rds_kn, [6], [5])
        job._fn(rds_kn)

        mm1_kn = tensor_gens.gen_mm1_kn(sch, [norm_or_remain, True], 1)
        self.kp.set_kn_attrs(mm1_kn, self.ka.gen_matmul_1_attrs(False, True))
        self.kp.set_barrier(mm1_kn, [], [2])
        job._fn(mm1_kn)

        mm2_kn = tensor_gens.gen_mm2_kn(sch.tensor_i, sch.even_O_tmp, [norm_or_remain, True], 0)
        self.kp.set_barrier(mm2_kn, [7, 11], [6])
        self.kp.set_kn_attrs(mm2_kn, self.ka.gen_sp_matmul_2_attrs(False))
        job._fn(mm2_kn)

        update_kn = tensor_gens.gen_update_global_max_kn([sch.S_next, sch.first_m_i_old], sch.first_m_i_new, [norm_or_remain, True])
        self.kp.set_barrier(update_kn, [], [11])
        job._fn(update_kn)

        first_sub_exp_kn = tensor_gens.gen_subexp_kn([sch.S_next, sch.first_m_i_new], sch.first_P_next, [norm_or_remain, True])
        self.kp.set_barrier(first_sub_exp_kn, [9], [])
        self.kp.set_kn_attrs(first_sub_exp_kn, {'align_enable': True})
        job._fn(first_sub_exp_kn)

        second_mm1_kn = tensor_gens.gen_mm1_kn(sch, [norm_or_remain, True], 2)
        self.kp.set_kn_attrs(second_mm1_kn, self.ka.gen_matmul_1_attrs(False, True))
        self.kp.set_barrier(second_mm1_kn, [8, 14], [9])
        job._fn(second_mm1_kn)

        first_rds_kn = tensor_gens.gen_rds_kn(sch.first_P_next, sch.first_l_tmp, [norm_or_remain, True])
        self.kp.set_barrier(first_rds_kn, [12], [7])
        job._fn(first_rds_kn)

        first_v2t_kn = tensor_gens.gen_v2t_kn(sch.first_P_next, sch.tensor_i, [norm_or_remain, True])
        self.kp.set_barrier(first_v2t_kn, [13], [12])
        job._fn(first_v2t_kn)

        first_vec_sub_exp_kn = tensor_gens.gen_subexp_kn([sch.first_m_i_old, sch.first_m_i_new], sch.scale_o, [norm_or_remain, True], True)
        self.kp.set_barrier(first_vec_sub_exp_kn, [], [14])
        job._fn(first_vec_sub_exp_kn)

        l_i_kn = tensor_gens.gen_mul_add_kn([sch.scale_o, sch.first_l_old, sch.first_l_tmp], sch.second_l_i, norm_or_remain)
        self.kp.set_barrier(l_i_kn, [], [13])
        job._fn(l_i_kn)

        mul_kn = tensor_gens.gen_mul_kn([sch.even_O_tmp, sch.scale_o], sch.first_O_i, norm_or_remain)
        self.kp.set_barrier(mul_kn, [10, 4], [])
        job._fn(mul_kn)

        return job

    def loop(self, tensor_gens, sch, norm_or_remain):
        job = SHJob()
        i = Var('i', dtype=SHType.int32)
        with job._for(i, 0, i < (int(tensor_gens.rc.loop_times_list[1]) - 3) // 2, 1):
            job.scalar_wait(False, [4])
            even_mm2_kn = tensor_gens.gen_sp_mm2_kn(sch.tensor_i, sch.even_O_tmp, [norm_or_remain, True], (2 * i + 1))
            self.kp.set_barrier(even_mm2_kn, [14], [10])
            self.kp.set_kn_attrs(even_mm2_kn, self.ka.gen_matmul_2_attrs(False))
            job._fn(even_mm2_kn)

            even_update_kn = tensor_gens.gen_update_global_max_kn([sch.S_next, sch.even_m_i_old], sch.even_m_new, [norm_or_remain, True])
            self.kp.set_barrier(even_update_kn, [], [8])
            job._fn(even_update_kn)

            even_vec_sub_exp_kn = tensor_gens.gen_subexp_kn([sch.even_m_i_old, sch.even_m_new], sch.scale_o, [norm_or_remain, True], True)
            self.kp.set_barrier(even_vec_sub_exp_kn, [], [])
            job._fn(even_vec_sub_exp_kn)

            even_sub_exp_kn = tensor_gens.gen_subexp_kn([sch.S_next, sch.even_m_new], sch.even_P_next, [norm_or_remain, True])
            self.kp.set_barrier(even_sub_exp_kn, [1], [])
            self.kp.set_kn_attrs(even_sub_exp_kn, {'align_enable': True})
            job._fn(even_sub_exp_kn)

            even_rds_kn = tensor_gens.gen_rds_kn(sch.even_P_next, sch.even_l_tmp, [norm_or_remain, True])
            self.kp.set_barrier(even_rds_kn, [], [14])
            job._fn(even_rds_kn)

            even_l_i_kn = tensor_gens.gen_mul_add_kn([sch.scale_o, sch.even_l_old, sch.even_l_tmp], sch.even_l_i, norm_or_remain)
            self.kp.set_barrier(even_l_i_kn, [], [])
            job._fn(even_l_i_kn)

            even_add_mul_kn = tensor_gens.gen_sp_add_mul_kn([sch.even_O_tmp, sch.even_O_old, sch.scale_o], sch.even_O_i, norm_or_remain)
            self.kp.set_barrier(even_add_mul_kn, [11], [])
            job._fn(even_add_mul_kn)

            odd_mm1_kn = tensor_gens.gen_mm1_kn(sch, [norm_or_remain, True], (2 * i + 3))
            self.kp.set_kn_attrs(odd_mm1_kn, self.ka.gen_matmul_1_attrs(False, True))
            self.kp.set_barrier(odd_mm1_kn, [3], [1])
            job._fn(odd_mm1_kn)

            even_v2t_kn = tensor_gens.gen_v2t_kn(sch.even_P_next, sch.tensor_i, [norm_or_remain, True])
            self.kp.set_barrier(even_v2t_kn, [2], [11])
            job._fn(even_v2t_kn)

            odd_mm2_kn = tensor_gens.gen_sp_mm2_kn(sch.tensor_i, sch.odd_O_tmp, [norm_or_remain, True], (i * 2 + 2))
            self.kp.set_barrier(odd_mm2_kn, [], [2])
            self.kp.set_kn_attrs(odd_mm2_kn, self.ka.gen_matmul_2_attrs(False))
            job._fn(odd_mm2_kn)

            odd_update_kn = tensor_gens.gen_update_global_max_kn([sch.S_next, sch.odd_m_i_old], sch.odd_m_new, [norm_or_remain, True])
            self.kp.set_barrier(odd_update_kn, [], [3])
            job._fn(odd_update_kn)

            odd_sub_exp_kn = tensor_gens.gen_subexp_kn([sch.S_next, sch.odd_m_new], sch.odd_P_next, [norm_or_remain, True])
            self.kp.set_barrier(odd_sub_exp_kn, [5], [])
            self.kp.set_kn_attrs(odd_sub_exp_kn, {'align_enable': True})
            job._fn(odd_sub_exp_kn)

            even_mm1_kn = tensor_gens.gen_mm1_kn(sch, [norm_or_remain, True], (i * 2 + 4))
            self.kp.set_kn_attrs(even_mm1_kn, self.ka.gen_matmul_1_attrs(False, True))
            self.kp.set_barrier(even_mm1_kn, [8], [5])
            job._fn(even_mm1_kn)

            odd_vec_sub_exp_kn = tensor_gens.gen_subexp_kn([sch.odd_m_i_old, sch.odd_m_new], sch.scale_o, [norm_or_remain, True], True)
            self.kp.set_barrier(odd_vec_sub_exp_kn, [], [])
            job._fn(odd_vec_sub_exp_kn)

            odd_rds_kn = tensor_gens.gen_rds_kn(sch.odd_P_next, sch.odd_l_tmp, [norm_or_remain, True])
            self.kp.set_barrier(odd_rds_kn, [], [])
            job._fn(odd_rds_kn)

            odd_l_i_kn = tensor_gens.gen_mul_add_kn([sch.scale_o, sch.odd_l_old, sch.odd_l_tmp], sch.odd_l_i, norm_or_remain)
            self.kp.set_barrier(odd_l_i_kn, [6], [])
            job._fn(odd_l_i_kn)

            odd_v2t_kn = tensor_gens.gen_v2t_kn(sch.odd_P_next, sch.tensor_i, [norm_or_remain, True])
            self.kp.set_barrier(odd_v2t_kn, [10], [6])
            job._fn(odd_v2t_kn)

            odd_add_mul_kn = tensor_gens.gen_sp_add_mul_kn([sch.odd_O_tmp, sch.odd_O_old, sch.scale_o], sch.odd_O_i, norm_or_remain)
            self.kp.set_barrier(odd_add_mul_kn, [4], [])
            job._fn(odd_add_mul_kn)

        if int(tensor_gens.rc.loop_times_list[1]) % 2 == 0:

            job._job(self.even_round(tensor_gens, sch, norm_or_remain))

        else:
            raise NotImplementedError

        job.scalar_wait(False, [8, 4, 10])
        return job

    def large_loop(self, tensor_gens, sch, norm_or_remain):
        job = SHJob()
        i = Var('i', dtype=SHType.int32)
        with job._for(i, 0, i < (int(tensor_gens.rc.loop_times_list[1]) - 3) // 2, 1):
            job.scalar_wait(False, [4])
            even_mm2_kn = tensor_gens.gen_mm2_kn(sch.tensor_i, sch.even_O_tmp, [norm_or_remain, True], (2 * i + 1))
            self.kp.set_barrier(even_mm2_kn, [14, 7], [10])
            self.kp.set_kn_attrs(even_mm2_kn, self.ka.gen_sp_matmul_2_attrs(False))
            job._fn(even_mm2_kn)

            even_update_kn = tensor_gens.gen_update_global_max_kn([sch.S_next, sch.even_m_i_old], sch.even_m_new, [norm_or_remain, True])
            self.kp.set_barrier(even_update_kn, [], [8, 7])
            job._fn(even_update_kn)

            even_vec_sub_exp_kn = tensor_gens.gen_subexp_kn([sch.even_m_i_old, sch.even_m_new], sch.scale_o, [norm_or_remain, True], True)
            self.kp.set_barrier(even_vec_sub_exp_kn, [], [])
            job._fn(even_vec_sub_exp_kn)

            even_sub_exp_kn = tensor_gens.gen_subexp_kn([sch.S_next, sch.even_m_new], sch.even_P_next, [norm_or_remain, True])
            self.kp.set_barrier(even_sub_exp_kn, [1], [])
            self.kp.set_kn_attrs(even_sub_exp_kn, {'align_enable': True})
            job._fn(even_sub_exp_kn)

            even_rds_kn = tensor_gens.gen_rds_kn(sch.even_P_next, sch.even_l_tmp, [norm_or_remain, True])
            self.kp.set_barrier(even_rds_kn, [], [14])
            job._fn(even_rds_kn)

            even_l_i_kn = tensor_gens.gen_mul_add_kn([sch.scale_o, sch.even_l_old, sch.even_l_tmp], sch.even_l_i, norm_or_remain)
            self.kp.set_barrier(even_l_i_kn, [], [])
            job._fn(even_l_i_kn)

            even_add_mul_kn = tensor_gens.gen_add_mul_kn([sch.even_O_tmp, sch.even_O_old, sch.scale_o], sch.even_O_i, norm_or_remain)
            self.kp.set_barrier(even_add_mul_kn, [11], [])
            job._fn(even_add_mul_kn)

            odd_mm1_kn = tensor_gens.gen_mm1_kn(sch, [norm_or_remain, True], (2 * i + 3))
            self.kp.set_kn_attrs(odd_mm1_kn, self.ka.gen_matmul_1_attrs(False, True))
            self.kp.set_barrier(odd_mm1_kn, [3], [1])
            job._fn(odd_mm1_kn)

            even_v2t_kn = tensor_gens.gen_v2t_kn(sch.even_P_next, sch.tensor_i, [norm_or_remain, True])
            self.kp.set_barrier(even_v2t_kn, [2], [11])
            job._fn(even_v2t_kn)

            odd_mm2_kn = tensor_gens.gen_mm2_kn(sch.tensor_i, sch.odd_O_tmp, [norm_or_remain, True], (i * 2 + 2))
            self.kp.set_barrier(odd_mm2_kn, [7], [2])
            self.kp.set_kn_attrs(odd_mm2_kn, self.ka.gen_sp_matmul_2_attrs(False))
            job._fn(odd_mm2_kn)

            odd_update_kn = tensor_gens.gen_update_global_max_kn([sch.S_next, sch.odd_m_i_old], sch.odd_m_new, [norm_or_remain, True])
            self.kp.set_barrier(odd_update_kn, [], [3, 7])
            job._fn(odd_update_kn)

            odd_sub_exp_kn = tensor_gens.gen_subexp_kn([sch.S_next, sch.odd_m_new], sch.odd_P_next, [norm_or_remain, True])
            self.kp.set_barrier(odd_sub_exp_kn, [5], [])
            self.kp.set_kn_attrs(odd_sub_exp_kn, {'align_enable': True})
            job._fn(odd_sub_exp_kn)

            even_mm1_kn = tensor_gens.gen_mm1_kn(sch, [norm_or_remain, True], (i * 2 + 4))
            self.kp.set_kn_attrs(even_mm1_kn, self.ka.gen_matmul_1_attrs(False, True))
            self.kp.set_barrier(even_mm1_kn, [8], [5])
            job._fn(even_mm1_kn)

            odd_vec_sub_exp_kn = tensor_gens.gen_subexp_kn([sch.odd_m_i_old, sch.odd_m_new], sch.scale_o, [norm_or_remain, True], True)
            self.kp.set_barrier(odd_vec_sub_exp_kn, [], [])
            job._fn(odd_vec_sub_exp_kn)

            odd_rds_kn = tensor_gens.gen_rds_kn(sch.odd_P_next, sch.odd_l_tmp, [norm_or_remain, True])
            self.kp.set_barrier(odd_rds_kn, [], [])
            job._fn(odd_rds_kn)

            odd_l_i_kn = tensor_gens.gen_mul_add_kn([sch.scale_o, sch.odd_l_old, sch.odd_l_tmp], sch.odd_l_i, norm_or_remain)
            self.kp.set_barrier(odd_l_i_kn, [6], [])
            job._fn(odd_l_i_kn)

            odd_v2t_kn = tensor_gens.gen_v2t_kn(sch.odd_P_next, sch.tensor_i, [norm_or_remain, True])
            self.kp.set_barrier(odd_v2t_kn, [10], [6])
            job._fn(odd_v2t_kn)

            odd_add_mul_kn = tensor_gens.gen_add_mul_kn([sch.odd_O_tmp, sch.odd_O_old, sch.scale_o], sch.odd_O_i, norm_or_remain)
            self.kp.set_barrier(odd_add_mul_kn, [4], [])
            job._fn(odd_add_mul_kn)

        if int(tensor_gens.rc.loop_times_list[1]) % 2 == 0:

            job._job(self.large_even_round(tensor_gens, sch, norm_or_remain))

        else:
            raise NotImplementedError

        job.scalar_wait(False, [8, 4, 10])
        return job

    def large_even_round(self, tensor_gens, sch, norm_or_remain):
        job = SHJob()
        job.scalar_wait(False, [4])
        offset = (int(tensor_gens.rc.loop_times_list[1]) - 3) // 2 * 2 + 1
        even_mm2_kn = tensor_gens.gen_mm2_kn(sch.tensor_i, sch.even_O_tmp, [norm_or_remain, True], offset)
        self.kp.set_barrier(even_mm2_kn, [14, 5], [10])
        self.kp.set_kn_attrs(even_mm2_kn, self.ka.gen_sp_matmul_2_attrs(False))
        job._fn(even_mm2_kn)

        even_update_kn = tensor_gens.gen_update_global_max_kn([sch.S_next, sch.even_m_i_old], sch.even_m_new, [norm_or_remain, True])
        self.kp.set_barrier(even_update_kn, [], [8, 5])
        job._fn(even_update_kn)

        even_vec_sub_exp_kn = tensor_gens.gen_subexp_kn([sch.even_m_i_old, sch.even_m_new], sch.scale_o, [norm_or_remain, True], True)
        self.kp.set_barrier(even_vec_sub_exp_kn, [], [])
        job._fn(even_vec_sub_exp_kn)

        even_sub_exp_kn = tensor_gens.gen_subexp_kn([sch.S_next, sch.even_m_new], sch.even_P_next, [norm_or_remain, True])
        self.kp.set_barrier(even_sub_exp_kn, [1], [])
        self.kp.set_kn_attrs(even_sub_exp_kn, {'align_enable': True})
        job._fn(even_sub_exp_kn)

        even_rds_kn = tensor_gens.gen_rds_kn(sch.even_P_next, sch.even_l_tmp, [norm_or_remain, True])
        self.kp.set_barrier(even_rds_kn, [], [14])
        job._fn(even_rds_kn)

        even_l_i_kn = tensor_gens.gen_mul_add_kn([sch.scale_o, sch.even_l_old, sch.even_l_tmp], sch.even_l_i, norm_or_remain)
        self.kp.set_barrier(even_l_i_kn, [], [])
        job._fn(even_l_i_kn)

        even_add_mul_kn = tensor_gens.gen_add_mul_kn([sch.even_O_tmp, sch.even_O_old, sch.scale_o], sch.even_O_i, norm_or_remain)
        self.kp.set_barrier(even_add_mul_kn, [11], [])
        job._fn(even_add_mul_kn)

        odd_mm1_kn = tensor_gens.gen_mm1_kn(sch, [norm_or_remain, True], (int(tensor_gens.rc.loop_times_list[1]) - 1))
        self.kp.set_kn_attrs(odd_mm1_kn, self.ka.gen_matmul_1_attrs(False, True))
        self.kp.set_barrier(odd_mm1_kn, [3], [1])
        job._fn(odd_mm1_kn)

        even_v2t_kn = tensor_gens.gen_v2t_kn(sch.even_P_next, sch.tensor_i, [norm_or_remain, True])
        self.kp.set_barrier(even_v2t_kn, [12], [11])
        job._fn(even_v2t_kn)

        odd_mm2_kn = tensor_gens.gen_mm2_kn(sch.tensor_i, sch.odd_O_tmp, [norm_or_remain, True], (offset + 1))
        self.kp.set_barrier(odd_mm2_kn, [5], [12])
        self.kp.set_kn_attrs(odd_mm2_kn, self.ka.gen_sp_matmul_2_attrs(False))
        job._fn(odd_mm2_kn)

        odd_update_kn = tensor_gens.gen_update_global_max_kn([sch.S_next, sch.odd_m_i_old], sch.odd_m_new, [norm_or_remain, True])
        self.kp.set_barrier(odd_update_kn, [], [3, 5])
        job._fn(odd_update_kn)

        odd_sub_exp_kn = tensor_gens.gen_subexp_kn([sch.S_next, sch.odd_m_new], sch.odd_P_next, [norm_or_remain, True])
        self.kp.set_barrier(odd_sub_exp_kn, [], [])
        self.kp.set_kn_attrs(odd_sub_exp_kn, {'align_enable': True})
        job._fn(odd_sub_exp_kn)

        odd_vec_sub_exp_kn = tensor_gens.gen_subexp_kn([sch.odd_m_i_old, sch.odd_m_new], sch.scale_o, [norm_or_remain, True], True)
        self.kp.set_barrier(odd_vec_sub_exp_kn, [], [])
        job._fn(odd_vec_sub_exp_kn)

        odd_rds_kn = tensor_gens.gen_rds_kn(sch.odd_P_next, sch.odd_l_tmp, [norm_or_remain, True])
        self.kp.set_barrier(odd_rds_kn, [], [])
        job._fn(odd_rds_kn)

        odd_l_i_kn = tensor_gens.gen_mul_add_kn([sch.scale_o, sch.odd_l_old, sch.odd_l_tmp], sch.odd_l_i, norm_or_remain)
        self.kp.set_barrier(odd_l_i_kn, [6], [])
        job._fn(odd_l_i_kn)

        odd_v2t_kn = tensor_gens.gen_v2t_kn(sch.odd_P_next, sch.tensor_i, [norm_or_remain, True])
        self.kp.set_barrier(odd_v2t_kn, [8, 10], [6])
        job._fn(odd_v2t_kn)

        odd_add_mul_kn = tensor_gens.gen_add_mul_kn([sch.odd_O_tmp, sch.odd_O_old, sch.scale_o], sch.odd_O_i, norm_or_remain)
        self.kp.set_barrier(odd_add_mul_kn, [4], [])
        job._fn(odd_add_mul_kn)

        if tensor_gens.rc.remain_vars[1] == 0:
            job._job(self.large_even_no_remain(tensor_gens, sch, norm_or_remain, offset))
        job.scalar_set([0, 1])
        return job

    def even_round(self, tensor_gens, sch, norm_or_remain):
        job = SHJob()
        job.scalar_wait(False, [4])
        offset = (int(tensor_gens.rc.loop_times_list[1]) - 3) // 2 * 2 + 1
        even_mm2_kn = tensor_gens.gen_sp_mm2_kn(sch.tensor_i, sch.even_O_tmp, [norm_or_remain, True], offset)
        self.kp.set_barrier(even_mm2_kn, [14], [10])
        self.kp.set_kn_attrs(even_mm2_kn, self.ka.gen_matmul_2_attrs(False))
        job._fn(even_mm2_kn)

        even_update_kn = tensor_gens.gen_update_global_max_kn([sch.S_next, sch.even_m_i_old], sch.even_m_new, [norm_or_remain, True])
        self.kp.set_barrier(even_update_kn, [], [8])
        job._fn(even_update_kn)

        even_vec_sub_exp_kn = tensor_gens.gen_subexp_kn([sch.even_m_i_old, sch.even_m_new], sch.scale_o, [norm_or_remain, True], True)
        self.kp.set_barrier(even_vec_sub_exp_kn, [], [])
        job._fn(even_vec_sub_exp_kn)

        even_sub_exp_kn = tensor_gens.gen_subexp_kn([sch.S_next, sch.even_m_new], sch.even_P_next, [norm_or_remain, True])
        self.kp.set_barrier(even_sub_exp_kn, [1], [])
        self.kp.set_kn_attrs(even_sub_exp_kn, {'align_enable': True})
        job._fn(even_sub_exp_kn)

        even_rds_kn = tensor_gens.gen_rds_kn(sch.even_P_next, sch.even_l_tmp, [norm_or_remain, True])
        self.kp.set_barrier(even_rds_kn, [], [14])
        job._fn(even_rds_kn)

        even_l_i_kn = tensor_gens.gen_mul_add_kn([sch.scale_o, sch.even_l_old, sch.even_l_tmp], sch.even_l_i, norm_or_remain)
        self.kp.set_barrier(even_l_i_kn, [], [])
        job._fn(even_l_i_kn)

        even_add_mul_kn = tensor_gens.gen_sp_add_mul_kn([sch.even_O_tmp, sch.even_O_old, sch.scale_o], sch.even_O_i, norm_or_remain)
        self.kp.set_barrier(even_add_mul_kn, [11], [])
        job._fn(even_add_mul_kn)

        odd_mm1_kn = tensor_gens.gen_mm1_kn(sch, [norm_or_remain, True], (int(tensor_gens.rc.loop_times_list[1]) - 1))
        self.kp.set_kn_attrs(odd_mm1_kn, self.ka.gen_matmul_1_attrs(False, True))
        self.kp.set_barrier(odd_mm1_kn, [3], [1])
        job._fn(odd_mm1_kn)

        even_v2t_kn = tensor_gens.gen_v2t_kn(sch.even_P_next, sch.tensor_i, [norm_or_remain, True])
        self.kp.set_barrier(even_v2t_kn, [12], [11])
        job._fn(even_v2t_kn)

        odd_mm2_kn = tensor_gens.gen_sp_mm2_kn(sch.tensor_i, sch.odd_O_tmp, [norm_or_remain, True], (offset + 1))
        self.kp.set_barrier(odd_mm2_kn, [], [12])
        self.kp.set_kn_attrs(odd_mm2_kn, self.ka.gen_matmul_2_attrs(False))
        job._fn(odd_mm2_kn)

        odd_update_kn = tensor_gens.gen_update_global_max_kn([sch.S_next, sch.odd_m_i_old], sch.odd_m_new, [norm_or_remain, True])
        self.kp.set_barrier(odd_update_kn, [], [3])
        job._fn(odd_update_kn)

        odd_sub_exp_kn = tensor_gens.gen_subexp_kn([sch.S_next, sch.odd_m_new], sch.odd_P_next, [norm_or_remain, True])
        self.kp.set_barrier(odd_sub_exp_kn, [], [])
        self.kp.set_kn_attrs(odd_sub_exp_kn, {'align_enable': True})
        job._fn(odd_sub_exp_kn)

        odd_vec_sub_exp_kn = tensor_gens.gen_subexp_kn([sch.odd_m_i_old, sch.odd_m_new], sch.scale_o, [norm_or_remain, True], True)
        self.kp.set_barrier(odd_vec_sub_exp_kn, [], [])
        job._fn(odd_vec_sub_exp_kn)

        odd_rds_kn = tensor_gens.gen_rds_kn(sch.odd_P_next, sch.odd_l_tmp, [norm_or_remain, True])
        self.kp.set_barrier(odd_rds_kn, [], [])
        job._fn(odd_rds_kn)

        odd_l_i_kn = tensor_gens.gen_mul_add_kn([sch.scale_o, sch.odd_l_old, sch.odd_l_tmp], sch.odd_l_i, norm_or_remain)
        self.kp.set_barrier(odd_l_i_kn, [6], [])
        job._fn(odd_l_i_kn)

        odd_v2t_kn = tensor_gens.gen_v2t_kn(sch.odd_P_next, sch.tensor_i, [norm_or_remain, True])
        self.kp.set_barrier(odd_v2t_kn, [8, 10], [6])
        job._fn(odd_v2t_kn)

        odd_add_mul_kn = tensor_gens.gen_sp_add_mul_kn([sch.odd_O_tmp, sch.odd_O_old, sch.scale_o], sch.odd_O_i, norm_or_remain)
        self.kp.set_barrier(odd_add_mul_kn, [4], [])
        job._fn(odd_add_mul_kn)

        if tensor_gens.rc.remain_vars[1] != 0:
            job._job(self.even_remain(tensor_gens, sch, norm_or_remain, offset))
        else:
            job._job(self.even_no_remain(tensor_gens, sch, norm_or_remain, offset))
        job.scalar_set([0, 1])
        return job

    def even_no_remain(self, tensor_gens, sch, norm_or_remain, offset):
        job = SHJob()

        even_mm2_kn = tensor_gens.gen_sp_mm2_kn(sch.tensor_i, sch.even_O_tmp, [norm_or_remain, True], (offset + 2))
        self.kp.set_barrier(even_mm2_kn, [3], [4, 8, 10])
        self.kp.set_kn_attrs(even_mm2_kn, self.ka.gen_matmul_2_attrs(False))
        job._fn(even_mm2_kn)

        last_add_kn = tensor_gens.gen_sp_add_kn([sch.even_O_tmp, sch.even_O_old], sch.even_O_i, norm_or_remain)
        self.kp.set_barrier(last_add_kn, [], [3])
        job._fn(last_add_kn)

        last_div_kn = tensor_gens.gen_sp_div_kn([sch.even_O_i, sch.odd_l_i], 0, norm_or_remain)
        self.kp.set_barrier(last_div_kn, [12], [])
        job._fn(last_div_kn)

        last_v2t_kn = tensor_gens.gen_sp_last_v2t_kn(0, sch.tensor_i, [norm_or_remain, False])
        self.kp.set_barrier(last_v2t_kn, [13], [12])
        job._fn(last_v2t_kn)

        lid = Var('lid', dtype=SHType.int32)
        with job._if(lid % 2 == 0):
            even_store_tens = tensor_gens.gen_store_tens(sch.tensor_i, norm_or_remain, True)
            even_store_tens[-1].addr_generator = self.addr_gens[0][-1]
            even_store_kn = self.kp.gen_kernel('WDMA', even_store_tens, name='store')
            self.kp.set_barrier(even_store_kn, [], [13])
            job._fn(even_store_kn)

            even_noc_kn = tensor_gens.gen_noc_store_kn(sch.tensor_i, norm_or_remain, True, addr_gen=self.addr_gens[0][1])
            self.kp.set_barrier(even_noc_kn, [4, 8, 10], [], [2], [], addr_id=2)
            job._fn(even_noc_kn)
            job.scalar_wait(True, [2])

        with job._else():
            odd_store_tens = tensor_gens.gen_store_tens(sch.tensor_i, norm_or_remain, True)
            odd_store_tens[-1].addr_generator = self.addr_gens[1][-1]
            odd_store_kn = self.kp.gen_kernel('WDMA', odd_store_tens, name='store')
            self.kp.set_barrier(odd_store_kn, [], [13])
            job._fn(odd_store_kn)

            odd_noc_kn = tensor_gens.gen_noc_store_kn(sch.tensor_i, norm_or_remain, True, addr_gen=self.addr_gens[1][1])
            self.kp.set_barrier(odd_noc_kn, [4, 8, 10], [], [2], [], addr_id=2)
            job._fn(odd_noc_kn)

            job.scalar_wait(True, [2])

        return job

    def large_even_no_remain(self, tensor_gens, sch, norm_or_remain, offset):
        job = SHJob()

        even_mm2_kn = tensor_gens.gen_mm2_kn(sch.tensor_i, sch.even_O_tmp, [norm_or_remain, True], (offset + 2))
        self.kp.set_barrier(even_mm2_kn, [3], [4, 8, 10])
        self.kp.set_kn_attrs(even_mm2_kn, self.ka.gen_sp_matmul_2_attrs(False))
        job._fn(even_mm2_kn)

        last_add_kn = tensor_gens.gen_add_kn([sch.even_O_tmp, sch.even_O_old], sch.even_O_i, norm_or_remain)
        self.kp.set_barrier(last_add_kn, [], [3])
        job._fn(last_add_kn)

        last_div_kn = tensor_gens.gen_div_kn([sch.even_O_i, sch.odd_l_i], 0, norm_or_remain)
        self.kp.set_barrier(last_div_kn, [12], [])
        job._fn(last_div_kn)

        last_v2t_kn = tensor_gens.gen_last_v2t_kn(0, sch.tensor_i, [norm_or_remain, False])
        self.kp.set_barrier(last_v2t_kn, [13], [12])
        job._fn(last_v2t_kn)

        store_tens = tensor_gens.gen_store_tens(sch.tensor_i, norm_or_remain, True)
        store_kn = self.kp.gen_kernel('WDMA', store_tens, name='store')
        self.kp.set_barrier(store_kn, [4, 8, 10], [13])
        job._fn(store_kn)

        return job

    def even_remain(self, tensor_gens, sch, norm_or_remain, offset):
        job = SHJob()
        last_mm1_kn = tensor_gens.gen_mm1_kn(sch, [norm_or_remain, False], (int(tensor_gens.rc.loop_times_list[1])))
        self.kp.set_kn_attrs(last_mm1_kn, self.ka.gen_matmul_1_attrs(False, True))
        self.kp.set_barrier(last_mm1_kn, [5, 14], [4])
        job._fn(last_mm1_kn)

        even_update_kn = tensor_gens.gen_update_global_max_kn([sch.S_next, sch.even_m_i_old], sch.even_m_new, [norm_or_remain, False])
        self.kp.set_barrier(even_update_kn, [], [5])
        job._fn(even_update_kn)

        even_vec_sub_exp_kn = tensor_gens.gen_subexp_kn([sch.even_m_i_old, sch.even_m_new], sch.scale_o, [norm_or_remain, False], True)
        self.kp.set_barrier(even_vec_sub_exp_kn, [], [14])
        job._fn(even_vec_sub_exp_kn)

        even_sub_exp_kn = tensor_gens.gen_subexp_kn([sch.S_next, sch.even_m_new], sch.even_P_next, [norm_or_remain, False])
        self.kp.set_barrier(even_sub_exp_kn, [], [])
        self.kp.set_kn_attrs(even_sub_exp_kn, {'align_enable': True})
        job._fn(even_sub_exp_kn)

        even_rds_kn = tensor_gens.gen_rds_kn(sch.even_P_next, sch.even_l_tmp, [norm_or_remain, False])
        self.kp.set_barrier(even_rds_kn, [0], [])
        job._fn(even_rds_kn)

        even_l_i_kn = tensor_gens.gen_mul_add_kn([sch.scale_o, sch.even_l_old, sch.even_l_tmp], sch.even_l_i, norm_or_remain)
        self.kp.set_barrier(even_l_i_kn, [], [])
        job._fn(even_l_i_kn)

        even_mm2_kn = tensor_gens.gen_sp_mm2_kn(sch.tensor_i, sch.even_O_tmp, [norm_or_remain, True], (offset + 2))
        self.kp.set_barrier(even_mm2_kn, [3], [8, 10, 0])
        self.kp.set_kn_attrs(even_mm2_kn, self.ka.gen_matmul_2_attrs(False))
        job._fn(even_mm2_kn)

        even_add_mul_kn = tensor_gens.gen_sp_add_mul_kn([sch.even_O_tmp, sch.even_O_old, sch.scale_o], sch.even_O_i, norm_or_remain)
        self.kp.set_barrier(even_add_mul_kn, [5], [3])
        job._fn(even_add_mul_kn)

        last_v2t_kn = tensor_gens.gen_v2t_kn(sch.even_P_next, sch.tensor_i, [norm_or_remain, False])
        self.kp.set_barrier(last_v2t_kn, [6], [5])
        job._fn(last_v2t_kn)

        last_mm2_kn = tensor_gens.gen_sp_mm2_kn(sch.tensor_i, sch.odd_O_tmp, [norm_or_remain, False], (offset + 3))
        self.kp.set_barrier(last_mm2_kn, [7], [6])
        self.kp.set_kn_attrs(last_mm2_kn, self.ka.gen_matmul_2_attrs(False))
        job._fn(last_mm2_kn)

        last_add_kn = tensor_gens.gen_sp_add_kn([sch.odd_O_tmp, sch.odd_O_old], sch.odd_O_i, norm_or_remain)
        self.kp.set_barrier(last_add_kn, [], [7])
        job._fn(last_add_kn)

        last_div_kn = tensor_gens.gen_sp_div_kn([sch.odd_O_i, sch.even_l_i], sch.odd_add_tmp, norm_or_remain)
        self.kp.set_barrier(last_div_kn, [12], [])
        job._fn(last_div_kn)

        last_v2t_kn = tensor_gens.gen_sp_last_v2t_kn(sch.odd_add_tmp, sch.tensor_i, [norm_or_remain, False])
        self.kp.set_barrier(last_v2t_kn, [13], [12])
        job._fn(last_v2t_kn)

        lid = Var('lid', dtype=SHType.int32)
        with job._if(lid % 2 == 0):
            even_store_tens = tensor_gens.gen_store_tens(sch.tensor_i, norm_or_remain, True)
            even_store_tens[-1].addr_generator = self.addr_gens[0][-1]
            even_store_kn = self.kp.gen_kernel('WDMA', even_store_tens, name='store')
            self.kp.set_barrier(even_store_kn, [], [13])
            job._fn(even_store_kn)

            even_noc_kn = tensor_gens.gen_noc_store_kn(sch.tensor_i, norm_or_remain, True, addr_gen=self.addr_gens[0][1])
            self.kp.set_barrier(even_noc_kn, [4, 8, 10], [], [2], [], addr_id=2)
            job._fn(even_noc_kn)
            job.scalar_wait(True, [2])

        with job._else():
            odd_store_tens = tensor_gens.gen_store_tens(sch.tensor_i, norm_or_remain, True)
            odd_store_tens[-1].addr_generator = self.addr_gens[1][-1]
            odd_store_kn = self.kp.gen_kernel('WDMA', odd_store_tens, name='store')
            self.kp.set_barrier(odd_store_kn, [], [13])
            job._fn(odd_store_kn)

            odd_noc_kn = tensor_gens.gen_noc_store_kn(sch.tensor_i, norm_or_remain, True, addr_gen=self.addr_gens[1][1])
            self.kp.set_barrier(odd_noc_kn, [4, 8, 10], [], [2], [], addr_id=2)
            job._fn(odd_noc_kn)

            job.scalar_wait(True, [2])
        return job

    def reorder_q(self, job, tensor_gens, norm_or_remain, b=0, i=0):
        pre_ld_q_kn = tensor_gens.gen_pre_load_q_kn(0, norm_or_remain, True, b, i)
        self.kp.set_barrier(pre_ld_q_kn, [14], [], [14], [], addr_id=2)
        self.ka.set_addr_id(pre_ld_q_kn, 0)
        job._fn(pre_ld_q_kn)

        pre_noc_q_kn = tensor_gens.gen_noc_pre_q_kn(norm_or_remain, 0)
        self.kp.set_barrier(pre_noc_q_kn, [13], [14], [13], [14], addr_id=2)
        job._fn(pre_noc_q_kn)

        pre_store_q_kn = tensor_gens.gen_pre_store_q_kn(norm_or_remain, i)
        self.kp.set_barrier(pre_store_q_kn, [12], [13], [], [13], addr_id=0)
        job._fn(pre_store_q_kn)
        job.scalar_wait(False, [12])

    def reorder_k(self, job, tensor_gens, norm_or_remain, b=0, i=0):
        pre_ld_k_kn = tensor_gens.gen_pre_load_k_kn(0, norm_or_remain, True, b, i)
        self.kp.set_barrier(pre_ld_k_kn, [10], [11], [12], [], addr_id=2)
        self.ka.set_addr_id(pre_ld_k_kn, 0)
        job._fn(pre_ld_k_kn)

        noc_k_kn = tensor_gens.gen_pre_noc_k_kn(norm_or_remain, 0, True)
        self.kp.set_barrier(noc_k_kn, [9], [10], [11], [12], addr_id=2)
        job._fn(noc_k_kn)

        pre_store_k_kn = tensor_gens.gen_pre_store_k_kn(norm_or_remain, i)
        self.kp.set_barrier(pre_store_k_kn, [8], [9], [], [11], addr_id=0)
        job._fn(pre_store_k_kn)
        job.scalar_wait(False, [8])

    def ring_forward(self, tensor_gens, l2_buffer, even_gens, odd_gens):
        job = SHJob()
        lid = Var('lid', dtype=SHType.fp32)
        with job._if(lid % 2 == 0):
            job.set_addr_generator(even_gens[0])
            job.set_addr_generator(even_gens[1])
            job.set_addr_generator(even_gens[2])
        with job._else():
            job.set_addr_generator(odd_gens[0])
            job.set_addr_generator(odd_gens[1])
            job.set_addr_generator(odd_gens[2])
        self.addr_gens = [even_gens, odd_gens]
        self.load_lut(tensor_gens, job)
        job.scalar_wait(False, self.wbarrier)
        j = Var('j', dtype=SHType.int32)
        for b in range(tensor_gens.rc.batch):
            tcm_q_times = int(tensor_gens.rc.var_list[0] // tensor_gens.rc.normal_vars[3])
            tcm_k_times = int(tensor_gens.rc.var_list[1] // tensor_gens.rc.normal_vars[4])
            for i in range(tcm_q_times):
                self.reorder_q(job, tensor_gens, True, b, i)
            if tensor_gens.rc.var_list[0] % tensor_gens.rc.normal_vars[3] != 0:
                self.reorder_q(job, tensor_gens, False, b, tcm_q_times)
            job.scalar_set([11])

            for i in range(tcm_k_times):
                self.reorder_k(job, tensor_gens, True, b, i)
            if tensor_gens.rc.var_list[0] % tensor_gens.rc.normal_vars[4] != 0:
                job.scalar_set([11])
                self.reorder_k(job, tensor_gens, False, b, tcm_k_times)

            job.scalar_set([0, 1])
            trans_v_kn = tensor_gens.gen_sp_trans_v_kn(True, need_tiling=True, batch_no=b)
            self.kp.set_barrier(trans_v_kn, [], [])
            job._fn(trans_v_kn)

            noc_trans_v_kn = tensor_gens.gen_noc_trans_v_kn(True, need_tiling=True, batch_no=b)
            self.kp.set_barrier(noc_trans_v_kn, [], [], [10], [], addr_id=2)
            job._fn(noc_trans_v_kn)

            if tensor_gens.rc.remain_vars[2] != 0:
                remain_trans_v_kn = tensor_gens.gen_sp_trans_v_kn(False, need_tiling=True, batch_no=b)
                self.kp.set_barrier(remain_trans_v_kn, [], [])
                job._fn(remain_trans_v_kn)

                remain_noc_trans_v_kn = tensor_gens.gen_noc_trans_v_kn(False, need_tiling=True, batch_no=b)
                self.kp.set_barrier(remain_noc_trans_v_kn, [13], [], [9], [10], addr_id=2)
                job._fn(remain_noc_trans_v_kn)
                job.scalar_wait(True, [9])
            else:
                job.scalar_wait(True, [10])
                job.scalar_set([13])

            job.scalar_wait(False, [13])
            var0, var1 = partition_integer(tensor_gens.rc.var_list[0], 16, 2)
            with job._if(lid % 2 == 0):
                tensor_gens.rc.remain_vars[0] = var0 % tensor_gens.rc.normal_vars[0]
                with job._for(j, 0, j < int(var0 // tensor_gens.rc.normal_vars[0]), 1):
                    job._job(self.first_iter(tensor_gens, l2_buffer, True))
                    job._job(self.loop(tensor_gens, l2_buffer, True))
                if tensor_gens.rc.remain_vars[0] != 0:
                    job._job(self.first_iter(tensor_gens, l2_buffer, False))
                    job._job(self.loop(tensor_gens, l2_buffer, False))

            with job._else():
                tensor_gens.rc.remain_vars[0] = var1 % tensor_gens.rc.normal_vars[0]
                with job._for(j, 0, j < int(var1 // tensor_gens.rc.normal_vars[0]), 1):
                    job._job(self.first_iter(tensor_gens, l2_buffer, True))
                    job._job(self.loop(tensor_gens, l2_buffer, True))
                if tensor_gens.rc.remain_vars[0] != 0:
                    job._job(self.first_iter(tensor_gens, l2_buffer, False))
                    job._job(self.loop(tensor_gens, l2_buffer, False))
            job.scalar_wait(False, [0, 1])
        job.scalar_set(self.sbarrier)
        return job

    def all2all_forward(self, tensor_gens, l2_buffer):
        job = SHJob()
        job.set_addr_generator(tensor_gens.gen_addr_gens(0))
        job.set_addr_generator(tensor_gens.gen_addr_gens(3))
        self.load_lut(tensor_gens, job)
        job.scalar_wait(False, self.wbarrier)
        i = Var('i', dtype=SHType.int32)

        job.set_inter_barrier_semaphore(7, 15)
        job.set_inter_barrier_semaphore(8, 15)
        job.set_inter_barrier_semaphore(9, 15)
        job.set_inter_barrier_semaphore(10, 15)
        for b in range(tensor_gens.rc.batch):
            cur_trans_k_tens = tensor_gens.gen_all2all_trans_k_tens(True, b)
            cur_trans_k_kn = self.kp.gen_kernel('TDMA', cur_trans_k_tens, name='cur_trans_k')
            self.kp.set_barrier(cur_trans_k_kn, [], [], [7], [], addr_id=6)
            job._fn(cur_trans_k_kn)

            noc_trans_k_tens = tensor_gens.gen_all2all_trans_k_tens(True, b, True)
            noc_trans_k_kn = self.kp.gen_kernel('TDMA', noc_trans_k_tens, name='noc_trans_k')
            self.kp.set_barrier(noc_trans_k_kn, [0], [], [8], [7], addr_id=6)
            job._fn(noc_trans_k_kn)

            cur_trans_q_tens = tensor_gens.gen_all2all_trans_q_tens(True, b)
            cur_trans_q_kn = self.kp.gen_kernel('TDMA', cur_trans_q_tens, name='cur_trans_q')
            self.kp.set_barrier(cur_trans_q_kn, [], [], [9], [], addr_id=6)
            job._fn(cur_trans_q_kn)

            noc_trans_q_tens = tensor_gens.gen_all2all_trans_q_tens(True, b, True)
            noc_trans_q_kn = self.kp.gen_kernel('TDMA', noc_trans_q_tens, name='noc_trans_q')
            self.kp.set_barrier(noc_trans_q_kn, [1], [], [10], [9], addr_id=6)
            job._fn(noc_trans_q_kn)

            for times in range(2):
                rd_v_kn = tensor_gens.gen_rd_v_kn(True, need_tiling=True, batch_no=times)
                self.kp.set_barrier(rd_v_kn, [14 - 4 * times], [])
                job._fn(rd_v_kn)

                dlt_v_kn = tensor_gens.gen_dlt_trans_v_kn()
                self.kp.set_barrier(dlt_v_kn, [13 - 4 * times], [14 - 4 * times])
                job._fn(dlt_v_kn)

                dlt2_v_kn = tensor_gens.gen_dlt2_trans_v_kn()
                self.kp.set_barrier(dlt2_v_kn, [12 - 4 * times], [13 - 4 * times])
                job._fn(dlt2_v_kn)

                wr_v_kn = tensor_gens.gen_wr_v_kn(True, need_tiling=True, batch_no=times)
                self.kp.set_barrier(wr_v_kn, [11 - 4 * times], [12 - 4 * times])
                job._fn(wr_v_kn)

                job.scalar_wait(False, [11 - 4 * times])

            job.scalar_wait(True, [8, 10])

            with job._for(i, 0, i < int(tensor_gens.rc.loop_times_list[0]), 1):
                job._job(self.large_first_iter(tensor_gens, l2_buffer, True))
                job._job(self.large_loop(tensor_gens, l2_buffer, True))

            job.scalar_wait(False, [0, 1])

        job.set_inter_barrier_semaphore(7, 1)
        job.set_inter_barrier_semaphore(8, 1)
        job.set_inter_barrier_semaphore(9, 1)
        job.set_inter_barrier_semaphore(10, 1)
        job.scalar_set(self.sbarrier)
        return job

    def masked_first_iter(self, tensor_gens, sch, norm_or_remain):
        job = SHJob()
        load_q_kn = tensor_gens.gen_load_q_kn(0, norm_or_remain, True)
        load_q_kn.tensor_in_list[0].strides[1][1] *= tensor_gens.rc.batch
        self.kp.set_barrier(load_q_kn, [3], [2])
        job._fn(load_q_kn)

        mm1_kn = tensor_gens.gen_mm1_kn(sch, [norm_or_remain, True], 0, full_head=True)
        self.kp.set_kn_attrs(mm1_kn, self.ka.gen_matmul_1_attrs(False, True))
        self.kp.set_barrier(mm1_kn, [4], [3])
        job._fn(mm1_kn)

        mask_kn = tensor_gens.gen_load_mask_kn(sch.mask, True, tensor_gens.gen_addr_gens(-1))
        self.kp.set_kn_attrs(mask_kn, {"rdma_mode": "broadcast"})
        self.kp.set_barrier(mask_kn, [5], [])
        job._fn(mask_kn)

        masked_score_kn = tensor_gens.gen_mask_add_kn([sch.first_S_cur, sch.mask], sch.masked_S_cur, True)
        self.kp.set_barrier(masked_score_kn, [6, 12], [4, 5])
        job._fn(masked_score_kn)

        rdm_kn = tensor_gens.gen_rdm_kn(sch.masked_S_cur, sch.first_m_i, [norm_or_remain, True])
        self.kp.set_barrier(rdm_kn, [7], [6])
        job._fn(rdm_kn)

        sub_exp_kn = tensor_gens.gen_subexp_kn([sch.masked_S_cur, sch.first_m_i], sch.first_P_cur, [norm_or_remain, True])
        self.kp.set_barrier(sub_exp_kn, [8], [7])
        self.kp.set_kn_attrs(sub_exp_kn, {'align_enable': True})
        job._fn(sub_exp_kn)

        v2t_kn = tensor_gens.gen_v2t_kn(sch.first_P_cur, sch.tensor_i, [norm_or_remain, True])
        self.kp.set_barrier(v2t_kn, [9], [8])
        job._fn(v2t_kn)

        rds_kn = tensor_gens.gen_rds_kn(sch.first_P_cur, sch.first_l_i, [norm_or_remain, True])
        self.kp.set_barrier(rds_kn, [10], [9])
        job._fn(rds_kn)

        mm1_kn = tensor_gens.gen_mm1_kn(sch, [norm_or_remain, True], 1, full_head=True)
        self.kp.set_kn_attrs(mm1_kn, self.ka.gen_matmul_1_attrs(False, True))
        self.kp.set_barrier(mm1_kn, [11], [10])
        job._fn(mm1_kn)

        second_mask_kn = tensor_gens.gen_load_mask_kn(sch.mask, True, tensor_gens.gen_addr_gens(-1))
        self.kp.set_kn_attrs(second_mask_kn, {"rdma_mode": "broadcast"})
        self.kp.set_barrier(second_mask_kn, [13], [12])
        job._fn(second_mask_kn)

        masked_score_kn = tensor_gens.gen_mask_add_kn([sch.first_S_cur, sch.mask], sch.masked_S_cur, True)
        self.kp.set_barrier(masked_score_kn, [], [11, 13])
        job._fn(masked_score_kn)

        update_kn = tensor_gens.gen_update_global_max_kn([sch.S_next, sch.first_m_i_old], sch.first_m_i_new, [norm_or_remain, True])
        self.kp.set_barrier(update_kn, [1], [])
        job._fn(update_kn)

        first_sub_exp_kn = tensor_gens.gen_subexp_kn([sch.S_next, sch.first_m_i_new], sch.first_P_next, [norm_or_remain, True])
        self.kp.set_barrier(first_sub_exp_kn, [8], [])
        self.kp.set_kn_attrs(first_sub_exp_kn, {'align_enable': True})
        job._fn(first_sub_exp_kn)

        second_mm1_kn = tensor_gens.gen_mm1_kn(sch, [norm_or_remain, True], 2, full_head=True)
        self.kp.set_kn_attrs(second_mm1_kn, self.ka.gen_matmul_1_attrs(False, True))
        self.kp.set_barrier(second_mm1_kn, [2], [1])
        job._fn(second_mm1_kn)

        second_mask_kn = tensor_gens.gen_load_mask_kn(sch.mask, True, tensor_gens.gen_addr_gens(-1))
        self.kp.set_kn_attrs(second_mask_kn, {"rdma_mode": "broadcast"})
        self.kp.set_barrier(second_mask_kn, [7], [8])
        job._fn(second_mask_kn)

        masked_score_kn = tensor_gens.gen_mask_add_kn([sch.first_S_cur, sch.mask], sch.masked_S_cur, True)
        self.kp.set_barrier(masked_score_kn, [], [2, 7])
        job._fn(masked_score_kn)

        first_rds_kn = tensor_gens.gen_rds_kn(sch.first_P_next, sch.first_l_tmp, [norm_or_remain, True])
        self.kp.set_barrier(first_rds_kn, [], [])
        job._fn(first_rds_kn)

        mm2_kn = tensor_gens.gen_mm2_kn(sch.tensor_i, sch.even_O_tmp, [norm_or_remain, True], 0, full_head=True)
        self.kp.set_barrier(mm2_kn, [3], [0])
        self.kp.set_kn_attrs(mm2_kn, self.ka.gen_matmul_2_attrs(False))
        job._fn(mm2_kn)

        first_vec_sub_exp_kn = tensor_gens.gen_subexp_kn([sch.first_m_i_old, sch.first_m_i_new], sch.scale_o, [norm_or_remain, True], True)
        self.kp.set_barrier(first_vec_sub_exp_kn, [], [])
        job._fn(first_vec_sub_exp_kn)

        l_i_kn = tensor_gens.gen_mul_add_kn([sch.scale_o, sch.first_l_old, sch.first_l_tmp], sch.second_l_i, norm_or_remain)
        self.kp.set_barrier(l_i_kn, [], [])
        job._fn(l_i_kn)

        mul_kn = tensor_gens.gen_mul_kn([sch.even_O_tmp, sch.scale_o], sch.first_O_i, norm_or_remain)
        self.kp.set_barrier(mul_kn, [4], [3])
        job._fn(mul_kn)

        return job

    def masked_loop(self, tensor_gens, sch, norm_or_remain):
        job = SHJob()
        j = Var('j', dtype=SHType.int32)
        with job._for(j, 0, j < (int(tensor_gens.rc.loop_times_list[1]) - 3) // 2, 1):
            even_v2t_kn = tensor_gens.gen_v2t_kn(sch.even_P_next, sch.tensor_i, [norm_or_remain, True])
            self.kp.set_barrier(even_v2t_kn, [5, 6], [4])
            job._fn(even_v2t_kn)

            even_mm2_kn = tensor_gens.gen_mm2_kn(sch.tensor_i, sch.even_O_tmp, [norm_or_remain, True], (2 * j + 1), full_head=True)
            self.kp.set_barrier(even_mm2_kn, [], [5])
            self.kp.set_kn_attrs(even_mm2_kn, self.ka.gen_matmul_2_attrs(False))
            job._fn(even_mm2_kn)

            even_update_kn = tensor_gens.gen_update_global_max_kn([sch.S_next, sch.even_m_i_old], sch.even_m_new, [norm_or_remain, True])
            self.kp.set_barrier(even_update_kn, [], [])
            job._fn(even_update_kn)

            even_vec_sub_exp_kn = tensor_gens.gen_subexp_kn([sch.even_m_i_old, sch.even_m_new], sch.even_scale_o, [norm_or_remain, True], True)
            self.kp.set_barrier(even_vec_sub_exp_kn, [], [6])
            job._fn(even_vec_sub_exp_kn)

            even_sub_exp_kn = tensor_gens.gen_subexp_kn([sch.S_next, sch.even_m_new], sch.even_P_next, [norm_or_remain, True])
            self.kp.set_barrier(even_sub_exp_kn, [7], [])
            self.kp.set_kn_attrs(even_sub_exp_kn, {'align_enable': True})
            job._fn(even_sub_exp_kn)

            even_rds_kn = tensor_gens.gen_rds_kn(sch.even_P_next, sch.even_l_tmp, [norm_or_remain, True])
            self.kp.set_barrier(even_rds_kn, [], [])
            job._fn(even_rds_kn)

            even_l_i_kn = tensor_gens.gen_mul_add_kn([sch.even_scale_o, sch.even_l_old, sch.even_l_tmp], sch.even_l_i, norm_or_remain)
            self.kp.set_barrier(even_l_i_kn, [], [])
            job._fn(even_l_i_kn)

            even_add_mul_kn = tensor_gens.gen_add_mul_kn([sch.even_O_tmp, sch.even_O_old, sch.even_scale_o], sch.even_O_i, norm_or_remain)
            self.kp.set_barrier(even_add_mul_kn, [9, 12], [])
            job._fn(even_add_mul_kn)

            odd_mm1_kn = tensor_gens.gen_mm1_kn(sch, [norm_or_remain, True], (2 * j + 3), full_head=True)
            self.kp.set_kn_attrs(odd_mm1_kn, self.ka.gen_matmul_1_attrs(False, True))
            self.kp.set_barrier(odd_mm1_kn, [8], [7])
            job._fn(odd_mm1_kn)

            mask_kn = tensor_gens.gen_load_mask_kn(sch.odd_mask, True, tensor_gens.gen_addr_gens(-1))
            self.kp.set_kn_attrs(mask_kn, {"rdma_mode": "broadcast"})
            self.kp.set_barrier(mask_kn, [10], [9])
            job._fn(mask_kn)

            masked_score_kn = tensor_gens.gen_mask_add_kn([sch.first_S_cur, sch.odd_mask], sch.masked_S_cur, True)
            self.kp.set_barrier(masked_score_kn, [], [8, 10])
            job._fn(masked_score_kn)

            odd_v2t_kn = tensor_gens.gen_v2t_kn(sch.odd_P_next, sch.tensor_i, [norm_or_remain, True])
            self.kp.set_barrier(odd_v2t_kn, [13, 1], [12])
            job._fn(odd_v2t_kn)

            even_mask_kn = tensor_gens.gen_load_mask_kn(sch.mask, True, tensor_gens.gen_addr_gens(-1))
            self.kp.set_kn_attrs(even_mask_kn, {"rdma_mode": "broadcast"})
            self.kp.set_barrier(even_mask_kn, [], [1])
            job._fn(even_mask_kn)

            odd_mm2_kn = tensor_gens.gen_mm2_kn(sch.tensor_i, sch.odd_O_tmp, [norm_or_remain, True], (j * 2 + 2), True)
            self.kp.set_barrier(odd_mm2_kn, [], [13])
            self.kp.set_kn_attrs(odd_mm2_kn, self.ka.gen_matmul_2_attrs(False))
            job._fn(odd_mm2_kn)

            odd_update_kn = tensor_gens.gen_update_global_max_kn([sch.S_next, sch.odd_m_i_old], sch.odd_m_new, [norm_or_remain, True])
            self.kp.set_barrier(odd_update_kn, [], [])
            job._fn(odd_update_kn)

            odd_sub_exp_kn = tensor_gens.gen_subexp_kn([sch.S_next, sch.odd_m_new], sch.odd_P_next, [norm_or_remain, True])
            self.kp.set_barrier(odd_sub_exp_kn, [], [])
            self.kp.set_kn_attrs(odd_sub_exp_kn, {'align_enable': True})
            job._fn(odd_sub_exp_kn)

            odd_vec_sub_exp_kn = tensor_gens.gen_subexp_kn([sch.odd_m_i_old, sch.odd_m_new], sch.scale_o, [norm_or_remain, True], True)
            self.kp.set_barrier(odd_vec_sub_exp_kn, [11], [])
            job._fn(odd_vec_sub_exp_kn)

            even_mm1_kn = tensor_gens.gen_mm1_kn(sch, [norm_or_remain, True], (j * 2 + 4), True)
            self.kp.set_kn_attrs(even_mm1_kn, self.ka.gen_matmul_1_attrs(False, True))
            self.kp.set_barrier(even_mm1_kn, [0], [11])
            job._fn(even_mm1_kn)

            odd_rds_kn = tensor_gens.gen_rds_kn(sch.odd_P_next, sch.odd_l_tmp, [norm_or_remain, True])
            self.kp.set_barrier(odd_rds_kn, [], [])
            job._fn(odd_rds_kn)

            even_masked_score_kn = tensor_gens.gen_mask_add_kn([sch.first_S_cur, sch.mask], sch.masked_S_cur, True)
            self.kp.set_barrier(even_masked_score_kn, [], [0])
            job._fn(even_masked_score_kn)

            odd_l_i_kn = tensor_gens.gen_mul_add_kn([sch.scale_o, sch.odd_l_old, sch.odd_l_tmp], sch.odd_l_i, norm_or_remain)
            self.kp.set_barrier(odd_l_i_kn, [], [])
            job._fn(odd_l_i_kn)

            odd_add_mul_kn = tensor_gens.gen_add_mul_kn([sch.odd_O_tmp, sch.odd_O_old, sch.scale_o], sch.odd_O_i, norm_or_remain)
            self.kp.set_barrier(odd_add_mul_kn, [4], [])
            job._fn(odd_add_mul_kn)

        if int(tensor_gens.rc.loop_times_list[1]) % 2 != 0:

            job._job(self.odd_round(tensor_gens, sch, norm_or_remain))

        else:
            job._job(self.mask_even_round(tensor_gens, sch, norm_or_remain))

        return job

    def mask_even_round(self, tensor_gens, sch, norm_or_remain):
        job = SHJob()
        offset = (int(tensor_gens.rc.loop_times_list[1]) - 3) // 2 * 2 + 1

        even_v2t_kn = tensor_gens.gen_v2t_kn(sch.even_P_next, sch.tensor_i, [norm_or_remain, True])
        self.kp.set_barrier(even_v2t_kn, [5, 6], [4])
        job._fn(even_v2t_kn)

        even_mm2_kn = tensor_gens.gen_mm2_kn(sch.tensor_i, sch.even_O_tmp, [norm_or_remain, True], offset, full_head=True)
        self.kp.set_barrier(even_mm2_kn, [0, 2], [5, 6])
        self.kp.set_kn_attrs(even_mm2_kn, self.ka.gen_matmul_2_attrs(False))
        job._fn(even_mm2_kn)

        return job

    def odd_round(self, tensor_gens, sch, norm_or_remain):
        job = SHJob()
        offset = (int(tensor_gens.rc.loop_times_list[1]) - 3) // 2 * 2 + 1

        even_v2t_kn = tensor_gens.gen_v2t_kn(sch.even_P_next, sch.tensor_i, [norm_or_remain, True])
        self.kp.set_barrier(even_v2t_kn, [5, 6], [4])
        job._fn(even_v2t_kn)

        even_mm2_kn = tensor_gens.gen_mm2_kn(sch.tensor_i, sch.even_O_tmp, [norm_or_remain, True], offset, full_head=True)
        self.kp.set_barrier(even_mm2_kn, [], [5])
        self.kp.set_kn_attrs(even_mm2_kn, self.ka.gen_matmul_2_attrs(False))
        job._fn(even_mm2_kn)

        even_update_kn = tensor_gens.gen_update_global_max_kn([sch.S_next, sch.even_m_i_old], sch.even_m_new, [norm_or_remain, True])
        self.kp.set_barrier(even_update_kn, [], [])
        job._fn(even_update_kn)

        even_vec_sub_exp_kn = tensor_gens.gen_subexp_kn([sch.even_m_i_old, sch.even_m_new], sch.even_scale_o, [norm_or_remain, True], True)
        self.kp.set_barrier(even_vec_sub_exp_kn, [], [6])
        job._fn(even_vec_sub_exp_kn)

        even_sub_exp_kn = tensor_gens.gen_subexp_kn([sch.S_next, sch.even_m_new], sch.even_P_next, [norm_or_remain, True])
        self.kp.set_barrier(even_sub_exp_kn, [], [])
        self.kp.set_kn_attrs(even_sub_exp_kn, {'align_enable': True})
        job._fn(even_sub_exp_kn)

        even_rds_kn = tensor_gens.gen_rds_kn(sch.even_P_next, sch.even_l_tmp, [norm_or_remain, True])
        self.kp.set_barrier(even_rds_kn, [], [])
        job._fn(even_rds_kn)

        even_l_i_kn = tensor_gens.gen_mul_add_kn([sch.even_scale_o, sch.even_l_old, sch.even_l_tmp], sch.even_l_i, norm_or_remain)
        self.kp.set_barrier(even_l_i_kn, [], [])
        job._fn(even_l_i_kn)

        even_add_mul_kn = tensor_gens.gen_add_mul_kn([sch.even_O_tmp, sch.even_O_old, sch.even_scale_o], sch.even_O_i, norm_or_remain)
        self.kp.set_barrier(even_add_mul_kn, [12], [])
        job._fn(even_add_mul_kn)

        odd_v2t_kn = tensor_gens.gen_v2t_kn(sch.odd_P_next, sch.tensor_i, [norm_or_remain, True])
        self.kp.set_barrier(odd_v2t_kn, [4], [12])
        job._fn(odd_v2t_kn)

        odd_mm2_kn = tensor_gens.gen_mm2_kn(sch.tensor_i, sch.odd_O_tmp, [norm_or_remain, True], (offset + 1), True)
        self.kp.set_barrier(odd_mm2_kn, [3], [4])
        self.kp.set_kn_attrs(odd_mm2_kn, self.ka.gen_matmul_2_attrs(False))
        job._fn(odd_mm2_kn)

        last_add_kn = tensor_gens.gen_add_kn([sch.odd_O_tmp, sch.odd_O_old], sch.odd_O_i, norm_or_remain)
        self.kp.set_barrier(last_add_kn, [], [3])
        job._fn(last_add_kn)

        last_div_kn = tensor_gens.gen_div_kn([sch.odd_O_i, sch.even_l_i], 0, norm_or_remain)
        self.kp.set_barrier(last_div_kn, [14], [])
        job._fn(last_div_kn)

        last_v2t_kn = tensor_gens.gen_last_v2t_kn(0, sch.tensor_i, [norm_or_remain, False])
        self.kp.set_barrier(last_v2t_kn, [5], [14])
        job._fn(last_v2t_kn)

        store_tens = tensor_gens.gen_store_tens(sch.tensor_i, norm_or_remain, True)
        store_tens[-1].addr_generator = tensor_gens.gen_addr_gens(3)
        store_kn = self.kp.gen_kernel('WDMA', store_tens, name='store')
        self.kp.set_barrier(store_kn, [0, 2], [5])
        job._fn(store_kn)

        return job

    def mask_forward(self, tensor_gens, l2_buffer):
        job = SHJob()
        job.set_addr_generator(tensor_gens.gen_addr_gens(0))
        job.set_addr_generator(tensor_gens.gen_addr_gens(3))
        job.set_addr_generator(tensor_gens.gen_addr_gens(-1))
        self.load_lut(tensor_gens, job)
        i = Var('i', dtype=SHType.int32)

        for b in range(tensor_gens.rc.batch):
            trans_v_kn = tensor_gens.gen_trans_v_kn(True, need_tiling=True, batch_no=b, full_head=True)
            self.kp.set_barrier(trans_v_kn, [0], [])
            job._fn(trans_v_kn)

            tensor_gens.rc.normal_vars[4] = 8192
            job.scalar_set([2])
            k_tiling_times = tensor_gens.rc.var_list[1] // tensor_gens.rc.normal_vars[4]
            for k_part in range(k_tiling_times):
                pre_ld_k_kn = tensor_gens.gen_load_k_kn(0, True, True, b, k_part)
                self.kp.set_barrier(pre_ld_k_kn, [1], [2])
                job._fn(pre_ld_k_kn)

                pre_store_k_kn = tensor_gens.gen_store_k_kn(True, True, k_part)
                self.kp.set_barrier(pre_store_k_kn, [2], [1])
                job._fn(pre_store_k_kn)

            if tensor_gens.rc.var_list[1] % tensor_gens.rc.normal_vars[4] != 0:
                pre_ld_k_kn = tensor_gens.gen_load_k_kn(0, False, True, b, k_tiling_times)
                self.kp.set_barrier(pre_ld_k_kn, [1], [2])
                job._fn(pre_ld_k_kn)

                pre_store_k_kn = tensor_gens.gen_store_k_kn(False, True, k_tiling_times)
                self.kp.set_barrier(pre_store_k_kn, [2], [1])
                job._fn(pre_store_k_kn)

            with job._for(i, 0, i < int(tensor_gens.rc.loop_times_list[0]), 1):
                job._job(self.masked_first_iter(tensor_gens, l2_buffer, True))
                job._job(self.masked_loop(tensor_gens, l2_buffer, True))
            if tensor_gens.rc.remain_vars[0] != 0:
                job._job(self.masked_first_iter(tensor_gens, l2_buffer, False))
                job._job(self.masked_loop(tensor_gens, l2_buffer, False))
            job.scalar_wait(False, [0, 2])
        return job


class FlashScheduler(object):

    def __init__(self, tensor_in_list, tensor_out_list, attrs) -> None:
        self.i_list = tensor_in_list
        self.o_list = tensor_out_list
        self.attrs = attrs
        self.kp = KernelPool(None)

    def reorder_q(self, kp, tiling_status, i, b, round_times):
        bp = BarrierPool(13, 13)
        job = SHJob()
        lid = Var('lid', dtype=SHType.int32)
        with job._if(lid < self.attrs['tile_used']):
            job._fn(kp.load_reorder_q(tiling_status, bp.set_barriers(f're_q_0'), bp.set_barriers(f're_q_0', 1, True), 9, i, b))
            for r in range(round_times[0]):
                job._fn(
                    kp.noc_q(tiling_status,
                             bp.set_barriers(f'noc_q_{r}'),
                             bp.wait_barriers([f're_q_{r}']),
                             bp.set_barriers(f'noc_q_{r}', 1, True),
                             bp.wait_barriers([f're_q_{r}'], True),
                             8,
                             r,
                             is_gqa=False))
                job.scalar_wait(False, bp.wait_barriers([f'noc_q_{r}']))
                job.scalar_wait(True, bp.wait_barriers([f'noc_q_{r}'], True))
                job.scalar_set(bp.set_barriers(f're_q_{r + 1}'))
                job.scalar_set_inter_barrier(bp.set_barriers(f're_q_{r + 1}', 1, True))
            job._fn(
                kp.store_reorder_q(tiling_status, bp.set_barriers('sd_re_q'), bp.wait_barriers([f're_q_{round_times[0]}']),
                                   bp.wait_barriers([f're_q_{round_times[0]}'], True), i))
            job.scalar_wait(False, bp.wait_barriers([f'sd_re_q']))
        return job

    def reorder_k(self, kp, tiling_status, i, b, round_times):
        bp = BarrierPool(13, 13)
        job = SHJob()
        lid = Var('lid', dtype=SHType.int32)
        with job._if(lid < self.attrs['tile_used']):
            job._fn(kp.load_reorder_k(tiling_status, bp.set_barriers(f're_k_0'), bp.set_barriers(f're_k_0', 1, True), 9, i, b))
            for r in range(round_times[0]):
                job._fn(
                    kp.noc_k(tiling_status, [], [
                        bp.set_barriers(f'noc_k_{r}'),
                        bp.wait_barriers([f're_k_{r}']),
                        bp.set_barriers(f'noc_k_{r}', 1, True),
                        bp.wait_barriers([f're_k_{r}'], True)
                    ], 8, r))
                job.scalar_wait(False, bp.wait_barriers([f'noc_k_{r}']))
                job.scalar_wait(True, bp.wait_barriers([f'noc_k_{r}'], True))
                job.scalar_set(bp.set_barriers(f're_k_{r + 1}'))
                job.scalar_set_inter_barrier(bp.set_barriers(f're_k_{r + 1}', 1, True))
            job._fn(
                kp.store_reorder_k(tiling_status, bp.set_barriers('sd_re_k'), bp.wait_barriers([f're_k_{round_times[0]}']),
                                   bp.wait_barriers([f're_k_{round_times[0]}'], True), i))
            job.scalar_wait(False, bp.wait_barriers([f'sd_re_k']))
        return job

    def gen_type(self, remap_cell):
        if remap_cell.heads[0] == remap_cell.heads[1]:
            round_times = gen_round_times(remap_cell.heads)
            if round_times[0] == 0:
                type = AttentionType.MHA_INTEGER_HEAD
            else:
                type = AttentionType.MHA_FRACTIONAL_HEAD
        else:
            round_times = gen_round_times(remap_cell.heads)
            if round_times[0] == 0:
                if round_times[1] > 0:
                    type = AttentionType.GQA_Q_INTEGER_HEAD
                else:
                    type = AttentionType.GQA_INTEGER_HEAD
            else:
                type = AttentionType.GQA_FRACTIONAL_HEAD
        self.type = type
        return type, round_times

    def gen_last_k(self, remap_cell):
        if self.type == AttentionType.MHA_FRACTIONAL_HEAD:
            return int(remap_cell.head_dim * remap_cell.heads[2])
        elif self.type == AttentionType.MHA_INTEGER_HEAD:
            return remap_cell.head_dim
        elif self.type == AttentionType.GQA_Q_INTEGER_HEAD:
            return remap_cell.head_dim
        elif self.type == AttentionType.GQA_FRACTIONAL_HEAD:
            return int(remap_cell.head_dim * remap_cell.heads[0])

    def gen_dim(self, remap_cell, idx, use_head= False):
        if use_head:
            return int(remap_cell.heads[idx] * remap_cell.head_dim)
        else:
            return remap_cell.head_dim

    def mask_forward(self, kp, loc_map, tiling_status):
        job = SHJob()
        bp = BarrierPool(14, 14)
        mode = [tiling_status, SplitMode.NORMAL]
        job._fn(kp.load_q(tiling_status, [loc_map['Q_addr']], bp.set_barriers('ld_q'), [], kp.remap_cell.head_dim))
        job._fn(kp.tcm_auto_matmul1(mode, [loc_map['Q_addr'], loc_map['ofeature_mm_1']], bp.set_barriers('mm1_0'), bp.wait_barriers(['ld_q'])))
        job._fn(kp.load_mask(mode, [loc_map['mask']], bp.set_barriers('ld_mask_0'), []))
        job._fn(
            kp.add_mask(mode, [loc_map['mask_add_a'], loc_map['mask_add_b'], loc_map['mask_add_o']], bp.set_barriers('add_mask_0', 2),
                        bp.wait_barriers(['mm1_0', 'ld_mask_0'])))
        job._fn(
            kp.reduce(mode, [loc_map['reducemax_i'], loc_map['reducemax_o']], bp.set_barriers('rdm'), bp.wait_barriers(['add_mask_0']), type='max'))
        job._fn(
            kp.sub_exp(mode, [loc_map['masked_S_cur'], loc_map['reducemax_o'], loc_map['first_P_cur']], bp.set_barriers('subexp_0'),
                       bp.wait_barriers(['rdm'])))
        job._fn(kp.vector2tensor(mode, [loc_map['first_P_cur'], loc_map['tensor_i']], bp.set_barriers('v2t_0'), bp.wait_barriers(['subexp_0'])))
        job._fn(kp.reduce(mode, [loc_map['first_P_cur'], loc_map['first_l_i']], bp.set_barriers('rds_0'), bp.wait_barriers(['v2t_0']), type='sum'))
        job._fn(kp.tcm_auto_matmul1(mode, [loc_map['Q_addr'], loc_map['ofeature_mm_1']], bp.set_barriers('mm1_1'), bp.wait_barriers(['rds_0']), 1))
        job._fn(kp.load_mask(mode, [loc_map['mask']], bp.set_barriers('ld_mask_1'), bp.wait_barriers(['add_mask_0'])))
        job._fn(kp.add_mask(mode, [loc_map['mask_add_a'], loc_map['mask_add_b'], loc_map['mask_add_o']], [], bp.wait_barriers(['ld_mask_1',
                                                                                                                               'mm1_1'])))
        job._fn(kp.update_global_max(mode, [loc_map['S_next'], loc_map['first_m_i_old'], loc_map['first_m_i_new']], bp.set_barriers('upm_0'), []))
        job._fn(kp.sub_exp(mode, [loc_map['S_next'], loc_map['first_m_i_new'], loc_map['first_P_next']], bp.set_barriers('sub_exp_1'), []))
        job._fn(kp.tcm_auto_matmul1(mode, [loc_map['Q_addr'], loc_map['ofeature_mm_1']], bp.set_barriers('mm1_2'), bp.wait_barriers(['upm_0']), 2))
        job._fn(kp.load_mask(mode, [loc_map['mask']], bp.set_barriers('ld_mask_2'), bp.wait_barriers(['sub_exp_1'])))
        job._fn(kp.add_mask(mode, [loc_map['mask_add_a'], loc_map['mask_add_b'], loc_map['mask_add_o']], [], bp.wait_barriers(['ld_mask_2',
                                                                                                                               'mm1_2'])))
        job._fn(kp.reduce(mode, [loc_map['first_P_next'], loc_map['first_l_tmp']], bp.set_barriers('rds_1'), [], type='sum'))
        job._fn(
            kp.tcm_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['even_O_tmp']],
                                bp.set_barriers('mm2_0'),
                                bp.wait_barriers(['rds_1']),
                                SHType.fp32,
                                flag=False))
        job._fn(kp.sub_exp(mode, [loc_map['first_m_i_old'], loc_map['first_m_i_new'], loc_map['scale_o']], [], [], True))
        job._fn(
            kp.mul_add(tiling_status, [loc_map['scale_o'], loc_map['first_l_old'], loc_map['first_l_tmp'], loc_map['second_l_i']], [],
                       bp.wait_barriers(['mm2_0'])))
        job._fn(kp.mul(tiling_status, [loc_map['even_O_tmp'], loc_map['scale_o'], loc_map['first_O_i']], [14], [], False))
        job._job(self.mask_loop(kp, loc_map, tiling_status, bp))
        return job

    def mask_loop(self, kp, loc_map, tiling_status, bp):
        job = SHJob()
        j = Var('j', dtype=SHType.int32)
        mode = [tiling_status, SplitMode.NORMAL]
        with job._for(j, 0, j < (int(kp.remap_cell.loop_times_list[1]) - 3) // 2, 1):
            job._fn(kp.vector2tensor(mode, [loc_map['even_P_next'], loc_map['tensor_i']], bp.set_barriers('v2t_1', 2), [14]))
            job._fn(
                kp.tcm_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['even_O_tmp']], [],
                                    bp.wait_barriers(['v2t_1']),
                                    SHType.fp32,
                                    flag=False,
                                    idx=2 * j + 1))
            job._fn(kp.update_global_max(mode, [loc_map['S_next'], loc_map['even_m_i_old'], loc_map['even_m_new']], [], []))
            job._fn(kp.sub_exp(mode, [loc_map['even_m_i_old'], loc_map['even_m_new'], loc_map['even_scale_o']], [], bp.wait_barriers(['v2t_1']),
                               True))
            job._fn(kp.sub_exp(mode, [loc_map['S_next'], loc_map['even_m_new'], loc_map['even_P_next']], bp.set_barriers('sub_exp_3'), []))
            job._fn(kp.reduce(mode, [loc_map['even_P_next'], loc_map['even_l_tmp']], [], [], type='sum'))
            job._fn(kp.mul_add(tiling_status, [loc_map['even_scale_o'], loc_map['even_l_old'], loc_map['even_l_tmp'], loc_map['even_l_i']], [], []))
            job._fn(
                kp.add_mul(tiling_status, [loc_map['even_O_tmp'], loc_map['even_O_old'], loc_map['even_scale_o'], loc_map['even_O_i']],
                           bp.set_barriers('add_mul_0'), [], False))
            job._fn(
                kp.tcm_auto_matmul1(mode, [loc_map['Q_addr'], loc_map['ofeature_mm_1']], bp.set_barriers('mm1_3'), bp.wait_barriers(['sub_exp_3']),
                                    2 * j + 3))

            job._fn(kp.load_mask(mode, [loc_map['mask']], bp.set_barriers('ld_mask_3'), bp.wait_barriers(['add_mul_0'])))
            job._fn(
                kp.add_mask(mode, [loc_map['mask_add_a'], loc_map['mask_add_b'], loc_map['mask_add_o']], bp.set_barriers('mask_add_3'),
                            bp.wait_barriers(['ld_mask_3', 'mm1_3'])))
            job._fn(
                kp.vector2tensor(mode, [loc_map['odd_P_next'], loc_map['tensor_i']], bp.set_barriers('v2t_2', 2), bp.wait_barriers(['mask_add_3'])))
            job._fn(kp.load_mask(mode, [loc_map['mask']], bp.set_barriers('ld_mask_4'), bp.wait_barriers(['v2t_2'])))
            job._fn(
                kp.tcm_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['odd_O_tmp']], [],
                                    bp.wait_barriers(['v2t_2']),
                                    SHType.fp32,
                                    flag=False,
                                    idx=2 * j + 2))
            job._fn(kp.update_global_max(mode, [loc_map['S_next'], loc_map['odd_m_i_old'], loc_map['odd_m_new']], [], []))
            job._fn(kp.sub_exp(mode, [loc_map['S_next'], loc_map['odd_m_new'], loc_map['odd_P_next']], [], bp.wait_barriers(['ld_mask_4'])))
            job._fn(kp.sub_exp(mode, [loc_map['odd_m_i_old'], loc_map['odd_m_new'], loc_map['scale_o']], bp.set_barriers('sub_exp_4'), [], True))
            job._fn(
                kp.tcm_auto_matmul1(mode, [loc_map['Q_addr'], loc_map['ofeature_mm_1']], bp.set_barriers('mm1_4'), bp.wait_barriers(['sub_exp_4']),
                                    2 * j + 4))
            job._fn(kp.reduce(mode, [loc_map['odd_P_next'], loc_map['odd_l_tmp']], [], [], type='sum'))
            job._fn(kp.add_mask(mode, [loc_map['mask_add_a'], loc_map['mask_add_b'], loc_map['mask_add_o']], [], bp.wait_barriers(['mm1_4'])))
            job._fn(kp.mul_add(tiling_status, [loc_map['scale_o'], loc_map['odd_l_old'], loc_map['odd_l_tmp'], loc_map['odd_l_i']], [], []))
            job._fn(
                kp.add_mul(tiling_status, [loc_map['odd_O_tmp'], loc_map['odd_O_old'], loc_map['scale_o'], loc_map['odd_O_i']],
                           bp.set_barriers('add_mul_1'), [], False))
            job.scalar_wait(False, bp.wait_barriers(['add_mul_1']))
            job.scalar_set([14])

        if int(kp.remap_cell.loop_times_list[1]) % 2 == 0:
            job._job(self.mask_epilogue(kp, loc_map, tiling_status, bp))
        else:
            raise NotImplementedError
        return job

    def mask_epilogue(self, kp, loc_map, tiling_status, bp):
        job = SHJob()
        mode = [tiling_status, SplitMode.NORMAL]
        job.scalar_wait(False, [14])
        offset = (int(kp.remap_cell.loop_times_list[1]) - 3) // 2 * 2 + 1
        other_offset = (int(kp.remap_cell.loop_times_list[1]) - 3) // 2 * 2 + 3
        job.scalar_set(bp.set_barriers('sync'))
        job._fn(kp.vector2tensor(mode, [loc_map['even_P_next'], loc_map['tensor_i']], bp.set_barriers('v2t_3', 2), bp.wait_barriers(['sync'])))
        job._fn(
            kp.tcm_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['even_O_tmp']], [],
                                bp.wait_barriers(['v2t_3']),
                                SHType.fp32,
                                flag=False,
                                idx=offset))
        job._fn(kp.update_global_max(mode, [loc_map['S_next'], loc_map['even_m_i_old'], loc_map['even_m_new']], [], []))
        job._fn(kp.sub_exp(mode, [loc_map['even_m_i_old'], loc_map['even_m_new'], loc_map['even_scale_o']], [], bp.wait_barriers(['v2t_3']), True))
        job._fn(kp.sub_exp(mode, [loc_map['S_next'], loc_map['even_m_new'], loc_map['even_P_next']], bp.set_barriers('sub_exp_5'), []))
        job._fn(kp.reduce(mode, [loc_map['even_P_next'], loc_map['even_l_tmp']], [], [], type='sum'))
        job._fn(kp.mul_add(tiling_status, [loc_map['even_scale_o'], loc_map['even_l_old'], loc_map['even_l_tmp'], loc_map['even_l_i']], [], []))
        job._fn(
            kp.add_mul(tiling_status, [loc_map['even_O_tmp'], loc_map['even_O_old'], loc_map['even_scale_o'], loc_map['even_O_i']],
                       bp.set_barriers('add_mul_3'), [], False))
        job._fn(
            kp.tcm_auto_matmul1(mode, [loc_map['Q_addr'], loc_map['ofeature_mm_1']], bp.set_barriers('mm1_5'), bp.wait_barriers(['sub_exp_5']),
                                other_offset))

        job._fn(kp.load_mask(mode, [loc_map['mask']], bp.set_barriers('ld_mask_5'), bp.wait_barriers(['add_mul_3'])))
        job._fn(
            kp.add_mask(mode, [loc_map['mask_add_a'], loc_map['mask_add_b'], loc_map['mask_add_o']], bp.set_barriers('mask_add_5'),
                        bp.wait_barriers(['ld_mask_5', 'mm1_5'])))
        job._fn(kp.vector2tensor(mode, [loc_map['odd_P_next'], loc_map['tensor_i']], bp.set_barriers('v2t_4', 2), bp.wait_barriers(['mask_add_5'])))
        job._fn(
            kp.tcm_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['odd_O_tmp']],
                                bp.set_barriers('mm2_4'),
                                bp.wait_barriers(['v2t_4']),
                                SHType.fp32,
                                flag=False,
                                idx=offset + 1))
        job._fn(kp.update_global_max(mode, [loc_map['S_next'], loc_map['odd_m_i_old'], loc_map['odd_m_new']], [], bp.wait_barriers(['v2t_4'])))
        job._fn(kp.sub_exp(mode, [loc_map['S_next'], loc_map['odd_m_new'], loc_map['odd_P_next']], [], []))
        job._fn(kp.sub_exp(mode, [loc_map['odd_m_i_old'], loc_map['odd_m_new'], loc_map['scale_o']], [], [], True))
        job._fn(kp.reduce(mode, [loc_map['odd_P_next'], loc_map['odd_l_tmp']], [], [], type='sum'))

        job._fn(kp.mul_add(tiling_status, [loc_map['scale_o'], loc_map['odd_l_old'], loc_map['odd_l_tmp'], loc_map['odd_l_i']], [], []))
        job._fn(
            kp.add_mul(tiling_status, [loc_map['odd_O_tmp'], loc_map['odd_O_old'], loc_map['scale_o'], loc_map['odd_O_i']],
                       bp.set_barriers('add_mul_5'), bp.wait_barriers(['mm2_4']), False))

        if kp.remap_cell.remain_vars[1] != 0:
            job._job(self.masked_even_remain(kp, loc_map, tiling_status, bp))
        else:
            job._job(self.masked_even_no_remain(kp, loc_map, tiling_status, bp))
        return job

    def masked_even_no_remain(self, kp, loc_map, tiling_status, bp):
        job = SHJob()
        offset = (int(kp.remap_cell.loop_times_list[1]) - 3) // 2 * 2 + 3
        job._fn(
            kp.vector2tensor([tiling_status, SplitMode.NORMAL], [loc_map['even_P_next'], loc_map['tensor_i']], bp.set_barriers('v2t_5'),
                             bp.wait_barriers(['add_mul_5'])))
        job._fn(
            kp.tcm_auto_matmul2([tiling_status, SplitMode.NORMAL], [loc_map['tensor_i'], loc_map['odd_O_tmp']],
                                bp.set_barriers('mm2_5'),
                                bp.wait_barriers(['v2t_5']),
                                SHType.fp32,
                                flag=False,
                                idx=offset))
        job._fn(kp.add_res(tiling_status, [loc_map['odd_O_tmp'], loc_map['odd_O_i'], loc_map['odd_O_old']], [], bp.wait_barriers(['mm2_5']), False))
        job._fn(kp.div(tiling_status, [loc_map['odd_O_old'], loc_map['odd_l_i'], 0], bp.set_barriers('div'), [], False))
        job._fn(kp.vector2tensor_res(tiling_status, [0, loc_map['tensor_i']], bp.set_barriers('v2t_8'), bp.wait_barriers(['div']), False))
        last_k = self.gen_last_k(kp.remap_cell)
        job._fn(kp.store(tiling_status, [loc_map['tensor_i']], [14], bp.wait_barriers(['v2t_8']), k=last_k))
        job.scalar_wait(False, [14])
        return job

    def masked_even_remain(self, kp, loc_map, tiling_status, bp):
        job = SHJob()
        offset = (int(kp.remap_cell.loop_times_list[1]) - 3) // 2 * 2 + 3
        other_offset = (int(kp.remap_cell.loop_times_list[1]) - 3) // 2 * 2 + 4
        job._fn(
            kp.vector2tensor([tiling_status, SplitMode.NORMAL], [loc_map['even_P_next'], loc_map['tensor_i']], bp.set_barriers('v2t_5'),
                             bp.wait_barriers(['add_mul_5'])))
        job._fn(
            kp.tcm_auto_matmul2([tiling_status, SplitMode.NORMAL], [loc_map['tensor_i'], loc_map['odd_O_tmp']],
                                bp.set_barriers('mm2_5'),
                                bp.wait_barriers(['v2t_5']),
                                SHType.fp32,
                                flag=False,
                                idx=offset))
        job._fn(
            kp.tcm_auto_matmul1([tiling_status, SplitMode.REMAIN], [loc_map['Q_addr'], loc_map['ofeature_mm_1']], bp.set_barriers('mm1_6'), [],
                                other_offset))
        job._fn(kp.load_mask([tiling_status, SplitMode.REMAIN], [loc_map['mask']], bp.set_barriers('ld_mask_6'), bp.wait_barriers(['mm2_5'])))
        job._fn(
            kp.add_mask([tiling_status, SplitMode.REMAIN], [loc_map['mask_add_a'], loc_map['mask_add_b'], loc_map['mask_add_o']], [],
                        bp.wait_barriers(['ld_mask_6', 'mm1_6'])))

        job._fn(kp.update_global_max([tiling_status, SplitMode.REMAIN], [loc_map['S_next'], loc_map['even_m_i_old'], loc_map['even_m_new']], [], []))
        job._fn(kp.sub_exp([tiling_status, SplitMode.REMAIN], [loc_map['even_m_i_old'], loc_map['even_m_new'], loc_map['even_scale_o']], [], [],
                           True))
        job._fn(kp.sub_exp([tiling_status, SplitMode.REMAIN], [loc_map['S_next'], loc_map['even_m_new'], loc_map['even_P_next']], [], []))
        job._fn(kp.reduce([tiling_status, SplitMode.REMAIN], [loc_map['even_P_next'], loc_map['even_l_tmp']], [], [], type='sum'))
        job._fn(kp.mul_add(tiling_status, [loc_map['even_scale_o'], loc_map['even_l_old'], loc_map['even_l_tmp'], loc_map['even_l_i']], [], []))
        job._fn(
            kp.add_mul(tiling_status, [loc_map['even_O_tmp'], loc_map['even_O_old'], loc_map['even_scale_o'], loc_map['even_O_i']],
                       bp.set_barriers('last_add_mul'), [], False))
        job._fn(
            kp.vector2tensor([tiling_status, SplitMode.REMAIN], [loc_map['odd_P_next'], loc_map['tensor_i']], bp.set_barriers('last_v2t'),
                             bp.wait_barriers(['last_add_mul'])))
        job._fn(
            kp.tcm_auto_matmul2([tiling_status, SplitMode.REMAIN], [loc_map['tensor_i'], loc_map['odd_O_tmp']],
                                bp.set_barriers('mm2_7'),
                                bp.wait_barriers(['last_v2t']),
                                SHType.fp32,
                                flag=False,
                                idx=offset + 1))

        job._fn(kp.add_res(tiling_status, [loc_map['odd_O_tmp'], loc_map['odd_O_old'], loc_map['odd_O_i']], [], bp.wait_barriers(['mm2_7']), False))
        job._fn(kp.div(tiling_status, [loc_map['odd_O_i'], loc_map['even_l_i'], 0], bp.set_barriers('div'), [], False))
        job._fn(kp.vector2tensor_res(tiling_status, [0, loc_map['tensor_i']], bp.set_barriers('v2t_8'), bp.wait_barriers(['div']), False))
        last_k = self.gen_last_k(kp.remap_cell)
        job._fn(kp.store(tiling_status, [loc_map['tensor_i']], [14], bp.wait_barriers(['v2t_8']), k=last_k))
        job.scalar_wait(False, [14])
        return job

    def forward(self, remap_cell, loc_map, batch = 1):
        ...


class GQARoundFlashScheduler(FlashScheduler):

    def __init__(self, tensor_in_list, tensor_out_list, attrs, k_idx=None, v_idx=None) -> None:
        super().__init__(tensor_in_list, tensor_out_list, attrs)
        self.k_idx = k_idx
        self.v_idx = v_idx
        self.is_need_idx = False if 'no_kv_cache' in self.attrs and self.attrs['no_kv_cache'] == True else True

    def prologue_forward(self, kp, loc_map, tiling_status):
        job = SHJob()
        bp = BarrierPool(14, 14)
        mode = [tiling_status, SplitMode.NORMAL]
        job._fn(kp.load_q(tiling_status, [loc_map['Q_addr']], [], [], self.gen_dim(kp.remap_cell, 0)))
        if self.is_need_idx:
            job._fn(kp.load_kv_idx(SplitMode.NORMAL, [], bp.set_barriers('ld_k_idx'), 4, self.k_idx, 0))
        else:
            job.scalar_set(bp.set_barriers('ld_k_idx'))
        job._fn(
            kp.load_k(SplitMode.NORMAL, [loc_map['K_addr']],
                      bp.set_barriers('ld_k'),
                      bp.wait_barriers(['ld_k_idx']),
                      self.gen_dim(kp.remap_cell, 1, True),
                      need_idx=self.is_need_idx))
        job._fn(
            kp.l2_auto_matmul1(
                mode, [loc_map['Q_addr'], loc_map['weight_mm_1'][0], loc_map['ofeature_mm_1'][0]],
                [bp.set_barriers('add_score_0'),
                 bp.wait_barriers(['ld_k']), bp.set_barriers('add_score_0', 1, True), []],
                k=self.gen_dim(kp.remap_cell, 1, True)))
        job._fn(kp.load_mask(mode, [loc_map['mask']], bp.set_barriers('ld_mask_0'), []))
        for r in range(self.round_times[1]):
            job._fn(
                kp.noc_k(SplitMode.NORMAL, [loc_map['noc_k_i'][r], loc_map['noc_k_o'][r]], [
                    bp.set_barriers(f'noc_k_{r}'),
                    bp.wait_barriers([f'add_score_{r}']),
                    bp.set_barriers(f'noc_k_{r}', 1, True),
                    bp.wait_barriers([f'add_score_{r}'], True)
                ], 8, 0))

            job._fn(
                kp.l2_auto_matmul1(mode, [loc_map['Q_addr'], loc_map['weight_mm_1'][r + 1], loc_map['ofeature_mm_1'][r + 1]],
                                   [bp.set_barriers(f'mm1_{r}'),
                                    bp.wait_barriers([f'noc_k_{r}']), [],
                                    bp.wait_barriers([f'noc_k_{r}'], True)], self.gen_dim(kp.remap_cell, 1, True), r + 1))

            job._fn(
                kp.add_score(
                    mode,
                    [loc_map['add_a'][r], loc_map['add_b'][r], loc_map['add_c'][r]],
                    [bp.set_barriers(f'add_score_{r+1}'),
                     bp.wait_barriers([f'mm1_{r}']),
                     bp.set_barriers(f'add_score_{r+1}', 1, True), []],
                ))
        job.scalar_wait(True, bp.wait_barriers([f'add_score_{self.round_times[1]}'], True))
        job._fn(
            kp.add_mask(mode, [loc_map['mask_add_a'], loc_map['mask_add_b'], loc_map['mask_add_o']], bp.set_barriers('add_mask0'),
                        bp.wait_barriers(['ld_mask_0', f'add_score_{self.round_times[1]}'])))
        job._fn(kp.reduce(mode, [loc_map['first_rdm_i'], loc_map['first_rdm_o']], [], [], type='max'))
        job._fn(kp.sub_exp(mode, [loc_map['mask_add_o'], loc_map['first_rdm_o'], loc_map['first_P_cur']], bp.set_barriers('subexp_0'), []))
        job._fn(kp.vector2tensor(mode, [loc_map['first_P_cur'], loc_map['tensor_i']], bp.set_barriers('v2t_0'), bp.wait_barriers(['subexp_0'])))
        job._fn(kp.reduce(mode, [loc_map['first_P_cur'], loc_map['first_l_i']], bp.set_barriers('rds_0'), bp.wait_barriers(['v2t_0']), type='sum'))
        if self.is_need_idx:
            job._fn(kp.load_kv_idx(SplitMode.NORMAL, [], bp.set_barriers('ld_k_idx1'), 4, self.k_idx, 1))
        else:
            job.scalar_set(bp.set_barriers('ld_k_idx1'))

        job._fn(
            kp.load_k(SplitMode.NORMAL, [loc_map['K_addr']],
                      bp.set_barriers('ld_k1'),
                      bp.wait_barriers(['ld_k_idx1']),
                      self.gen_dim(kp.remap_cell, 1, True),
                      need_idx=self.is_need_idx))
        job._fn(
            kp.l2_auto_matmul1(mode, [loc_map['Q_addr'], loc_map['weight_mm_1'][0], loc_map['ofeature_mm_1'][0]],
                               [bp.set_barriers('add_score_10'),
                                bp.wait_barriers(['ld_k1', 'rds_0']),
                                bp.set_barriers('add_score_10', 1, True), []],
                               k=self.gen_dim(kp.remap_cell, 1, True)))
        job._fn(kp.load_mask(mode, [loc_map['mask']], bp.set_barriers('ld_mask_1'), bp.wait_barriers(['add_mask0'])))
        for r in range(self.round_times[1]):
            job._fn(
                kp.noc_k(SplitMode.NORMAL, [loc_map['noc_k_i'][r], loc_map['noc_k_o'][r]], [
                    bp.set_barriers(f'noc_k_1{r}'),
                    bp.wait_barriers([f'add_score_1{r}']),
                    bp.set_barriers(f'noc_k_1{r}', 1, True),
                    bp.wait_barriers([f'add_score_1{r}'], True)
                ], 8, 0))

            job._fn(
                kp.l2_auto_matmul1(mode, [loc_map['Q_addr'], loc_map['weight_mm_1'][r + 1], loc_map['ofeature_mm_1'][r + 1]],
                                   [bp.set_barriers(f'mm1_1{r}'),
                                    bp.wait_barriers([f'noc_k_1{r}']), [],
                                    bp.wait_barriers([f'noc_k_1{r}'], True)], self.gen_dim(kp.remap_cell, 1, True), r + 1))
            job._fn(
                kp.add_score(
                    mode,
                    [loc_map['add_a'][r], loc_map['add_b'][r], loc_map['add_c'][r]],
                    [bp.set_barriers(f'add_score_1{r+1}'),
                     bp.wait_barriers([f'mm1_1{r}']),
                     bp.set_barriers(f'add_score_1{r+1}', 1, True), []],
                ))
        job.scalar_wait(True, bp.wait_barriers([f'add_score_1{self.round_times[1]}'], True))
        job._fn(
            kp.add_mask(mode, [loc_map['mask_add_a'], loc_map['mask_add_b'], loc_map['mask_add_o']], [],
                        bp.wait_barriers(['ld_mask_1', f'add_score_1{self.round_times[1]}'])))
        job._fn(kp.reduce(mode, [loc_map['mask_add_o'], loc_map['even_m_new']], [], [], type='max'))
        job._fn(kp.max(mode, [loc_map['even_max_a'], loc_map['even_max_b'], loc_map['even_max_o']], [], []))
        job._fn(kp.sub_exp(mode, [loc_map['mask_add_o'], loc_map['even_m_i'], loc_map['P_next']], [], []))
        job._fn(kp.reduce(mode, [loc_map['P_next'], loc_map['first_l_tmp']], bp.set_barriers('rds_1'), [], type='sum'))
        if self.is_need_idx:
            job._fn(kp.load_kv_idx(SplitMode.NORMAL, [], bp.set_barriers('ld_v_idx'), 5, self.v_idx, 0))
        else:
            job.scalar_set(bp.set_barriers('ld_v_idx'))
        job._fn(
            kp.load_v(SplitMode.NORMAL, [loc_map['V_addr']],
                      bp.set_barriers('ld_v'),
                      bp.wait_barriers(['ld_v_idx', 'rds_1']),
                      self.gen_dim(kp.remap_cell, 2, True),
                      need_idx=self.is_need_idx))
        job._fn(
            kp.l2_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['weight_mm_2'][0], loc_map['mm2_o']],
                               [bp.set_barriers('mm2_0'), bp.wait_barriers(['ld_v']),
                                bp.set_barriers('mm2_0', 1, True), []],
                               n=self.gen_dim(kp.remap_cell, 2, True)))
        for r in range(self.round_times[2]):
            job._fn(
                kp.noc_v(SplitMode.NORMAL, [loc_map['noc_v_i'][r], loc_map['noc_v_o'][r]], [
                    bp.set_barriers(f'noc_v_{r}'),
                    bp.wait_barriers([f'mm2_{r}']),
                    bp.set_barriers(f'noc_v_{r}', 1, True),
                    bp.wait_barriers([f'mm2_{r}'], True)
                ], 8, 0))

            job._fn(
                kp.l2_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['weight_mm_2'][r + 1], loc_map['mm2_o']], [
                    bp.set_barriers(f'mm2_{r + 1}'),
                    bp.wait_barriers([f'noc_v_{r}']),
                    bp.set_barriers(f'mm2_{r+1}', 1, True),
                    bp.wait_barriers([f'noc_v_{r}'], True)
                ], self.gen_dim(kp.remap_cell, 2, True), r + 1))
        job._fn(
            kp.tensor2vector(tiling_status, [loc_map['mm2_o'], loc_map['O_tmp']], [
                bp.set_barriers('t2v0'),
                bp.wait_barriers([f'mm2_{self.round_times[2]}']), [],
                bp.wait_barriers([f'mm2_{self.round_times[2]}'], True)
            ],
                             k=self.gen_dim(kp.remap_cell, 2)))
        job._fn(kp.sub_exp(mode, [loc_map['even_max_a'], loc_map['even_max_o'], loc_map['scale_o']], [], bp.wait_barriers(['t2v0']), True))
        job._fn(kp.mul_add(tiling_status, [loc_map['scale_o'], loc_map['even_l_old'], loc_map['even_l_tmp'], loc_map['even_l_i']], [], []))
        job._fn(kp.mul(tiling_status, [loc_map['O_tmp'], loc_map['scale_o'], loc_map['even_O_i']], [14], [], True))
        job._job(self.pipeline(kp, loc_map, tiling_status, bp))
        return job

    def pipeline(self, kp, loc_map, tiling_status, bp):
        job = SHJob()
        j = Var('j', dtype=SHType.int32)
        mode = [tiling_status, SplitMode.NORMAL]
        with job._for(j, 0, j < (kp.remap_cell.loop_times_list[1] - 2) // 2, 1):
            job._fn(kp.vector2tensor(mode, [loc_map['P_next'], loc_map['tensor_i']], bp.set_barriers('v2t_1'), [14]))
            if self.is_need_idx:
                job._fn(kp.load_kv_idx(SplitMode.NORMAL, [], bp.set_barriers('ld_v_idx1'), 5, self.v_idx, 1 + 2 * j))
            else:
                job.scalar_set(bp.set_barriers('ld_v_idx1'))

            job._fn(
                kp.load_v(SplitMode.NORMAL, [loc_map['V_addr']],
                          bp.set_barriers('ld_v1'),
                          bp.wait_barriers(['ld_v_idx1', 'v2t_1']),
                          self.gen_dim(kp.remap_cell, 2, True),
                          need_idx=self.is_need_idx))
            job._fn(
                kp.l2_auto_matmul2(
                    mode, [loc_map['tensor_i'], loc_map['weight_mm_2'][0], loc_map['mm2_o']],
                    [bp.set_barriers('mm2_10'), bp.wait_barriers(['ld_v1']),
                     bp.set_barriers('mm2_10', 1, True), []],
                    n=self.gen_dim(kp.remap_cell, 2, True)))

            for r in range(self.round_times[2]):
                job._fn(
                    kp.noc_v(SplitMode.NORMAL, [loc_map['noc_v_i'][r], loc_map['noc_v_o'][r]], [
                        bp.set_barriers(f'noc_v_1{r}'),
                        bp.wait_barriers([f'mm2_1{r}']),
                        bp.set_barriers(f'noc_v_1{r}', 1, True),
                        bp.wait_barriers([f'mm2_1{r}'], True)
                    ], 8, 0))

                job._fn(
                    kp.l2_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['weight_mm_2'][r + 1], loc_map['mm2_o']], [
                        bp.set_barriers(f'mm2_1{r + 1}'),
                        bp.wait_barriers([f'noc_v_1{r}']),
                        bp.set_barriers(f'mm2_1{r+1}', 1, True),
                        bp.wait_barriers([f'noc_v_1{r}'], True)
                    ], self.gen_dim(kp.remap_cell, 2, True), r + 1))
            job._fn(
                kp.tensor2vector(tiling_status, [loc_map['mm2_o'], loc_map['O_tmp']], [
                    bp.set_barriers('t2v1'),
                    bp.wait_barriers([f'mm2_1{self.round_times[2]}']), [],
                    bp.wait_barriers([f'mm2_1{self.round_times[2]}'], True)
                ],
                                 k=self.gen_dim(kp.remap_cell, 2)))
            if self.is_need_idx:
                job._fn(kp.load_kv_idx(SplitMode.NORMAL, [], bp.set_barriers('ld_k_idx2'), 4, self.k_idx, 2 * j + 2))
            else:
                job.scalar_set(bp.set_barriers('ld_k_idx2'))
            job._fn(
                kp.load_k(SplitMode.NORMAL, [loc_map['K_addr']],
                          bp.set_barriers('ld_k2'),
                          bp.wait_barriers(['ld_k_idx2', 't2v1']),
                          self.gen_dim(kp.remap_cell, 1, True),
                          need_idx=self.is_need_idx))
            job._fn(
                kp.l2_auto_matmul1(mode, [loc_map['Q_addr'], loc_map['weight_mm_1'][0], loc_map['ofeature_mm_1'][0]],
                                   [bp.set_barriers('add_score_20', 2),
                                    bp.wait_barriers(['ld_k2']),
                                    bp.set_barriers('add_score_20', 1, True), []],
                                   k=self.gen_dim(kp.remap_cell, 1, True)))

            job._fn(kp.load_mask(mode, [loc_map['mask']], bp.set_barriers('ld_mask_2'), bp.wait_barriers(['add_score_20'])))
            for r in range(self.round_times[1]):
                job._fn(
                    kp.noc_k(SplitMode.NORMAL, [loc_map['noc_k_i'][r], loc_map['noc_k_o'][r]], [
                        bp.set_barriers(f'noc_k_2{r}'),
                        bp.wait_barriers([f'add_score_2{r}']),
                        bp.set_barriers(f'noc_k_2{r}', 1, True),
                        bp.wait_barriers([f'add_score_2{r}'], True)
                    ], 8, 0))

                job._fn(
                    kp.l2_auto_matmul1(mode, [loc_map['Q_addr'], loc_map['weight_mm_1'][r + 1], loc_map['ofeature_mm_1'][r + 1]],
                                       [bp.set_barriers(f'mm1_2{r}'),
                                        bp.wait_barriers([f'noc_k_2{r}']), [],
                                        bp.wait_barriers([f'noc_k_2{r}'], True)], self.gen_dim(kp.remap_cell, 1, True), r + 1))

                job._fn(
                    kp.add_score(
                        mode,
                        [loc_map['add_a'][r], loc_map['add_b'][r], loc_map['add_c'][r]],
                        [bp.set_barriers(f'add_score_2{r+1}'),
                         bp.wait_barriers([f'mm1_2{r}']),
                         bp.set_barriers(f'add_score_2{r+1}', 1, True), []],
                    ))
            job._fn(
                kp.add_mask(mode, [loc_map['mask_add_a'], loc_map['mask_add_b'], loc_map['mask_add_o']], [],
                            bp.wait_barriers(['ld_mask_2', f'add_score_2{self.round_times[1]}'])))
            job.scalar_wait(True, bp.wait_barriers([f'add_score_2{self.round_times[1]}'], True))
            job._fn(kp.reduce(mode, [loc_map['mask_add_o'], loc_map['odd_m_new']], [], [], type='max'))
            job._fn(kp.max(mode, [loc_map['odd_max_a'], loc_map['odd_max_b'], loc_map['odd_max_o']], [], []))
            job._fn(kp.sub_exp(mode, [loc_map['mask_add_o'], loc_map['odd_m_i'], loc_map['P_next']], [], []))
            job._fn(kp.reduce(mode, [loc_map['P_next'], loc_map['odd_l_tmp']], [], [], type='sum'))
            job._fn(kp.sub_exp(mode, [loc_map['odd_max_a'], loc_map['odd_max_o'], loc_map['scale_o']], [], [], True))
            job._fn(kp.mul_add(tiling_status, [loc_map['scale_o'], loc_map['odd_l_old'], loc_map['odd_l_tmp'], loc_map['odd_l_i']], [], []))
            job._fn(
                kp.add_mul(tiling_status, [loc_map['O_tmp'], loc_map['odd_O_old'], loc_map['scale_o'], loc_map['odd_O_i']],
                           bp.set_barriers('add_mul0'), [], True))
            job._fn(kp.vector2tensor(mode, [loc_map['P_next'], loc_map['tensor_i']], bp.set_barriers('v2t_2'), bp.wait_barriers(['add_mul0'])))
            if self.is_need_idx:
                job._fn(kp.load_kv_idx(SplitMode.NORMAL, [], bp.set_barriers('ld_v_idx2'), 5, self.v_idx, 2 + 2 * j))
            else:
                job.scalar_set(bp.set_barriers('ld_v_idx2'))
            job._fn(
                kp.load_v(SplitMode.NORMAL, [loc_map['V_addr']],
                          bp.set_barriers('ld_v2'),
                          bp.wait_barriers(['ld_v_idx2', 'v2t_2']),
                          self.gen_dim(kp.remap_cell, 2, True),
                          need_idx=self.is_need_idx))
            job._fn(
                kp.l2_auto_matmul2(
                    mode, [loc_map['tensor_i'], loc_map['weight_mm_2'][0], loc_map['mm2_o']],
                    [bp.set_barriers('mm2_20'), bp.wait_barriers(['ld_v2']),
                     bp.set_barriers('mm2_20', 1, True), []],
                    n=self.gen_dim(kp.remap_cell, 2, True)))

            for r in range(self.round_times[2]):
                job._fn(
                    kp.noc_v(SplitMode.NORMAL, [loc_map['noc_v_i'][r], loc_map['noc_v_o'][r]], [
                        bp.set_barriers(f'noc_v_2{r}'),
                        bp.wait_barriers([f'mm2_2{r}']),
                        bp.set_barriers(f'noc_v_2{r}', 1, True),
                        bp.wait_barriers([f'mm2_2{r}'], True)
                    ], 8, 0))

                job._fn(
                    kp.l2_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['weight_mm_2'][r + 1], loc_map['mm2_o']], [
                        bp.set_barriers(f'mm2_2{r + 1}'),
                        bp.wait_barriers([f'noc_v_2{r}']),
                        bp.set_barriers(f'mm2_2{r+1}', 1, True),
                        bp.wait_barriers([f'noc_v_2{r}'], True)
                    ], self.gen_dim(kp.remap_cell, 2, True), r + 1))
            job._fn(
                kp.tensor2vector(tiling_status, [loc_map['mm2_o'], loc_map['O_tmp']], [
                    bp.set_barriers('t2v2'),
                    bp.wait_barriers([f'mm2_2{self.round_times[2]}']), [],
                    bp.wait_barriers([f'mm2_2{self.round_times[2]}'], True)
                ],
                                 k=self.gen_dim(kp.remap_cell, 2)))
            if self.is_need_idx:
                job._fn(kp.load_kv_idx(SplitMode.NORMAL, [], bp.set_barriers('ld_k_idx3'), 4, self.k_idx, 2 * j + 3))
            else:
                job.scalar_set(bp.set_barriers('ld_k_idx3'))
            job._fn(
                kp.load_k(SplitMode.NORMAL, [loc_map['K_addr']],
                          bp.set_barriers('ld_k3'),
                          bp.wait_barriers(['ld_k_idx3', 't2v2']),
                          self.gen_dim(kp.remap_cell, 1, True),
                          need_idx=self.is_need_idx))
            job._fn(
                kp.l2_auto_matmul1(mode, [loc_map['Q_addr'], loc_map['weight_mm_1'][0], loc_map['ofeature_mm_1'][0]],
                                   [bp.set_barriers('add_score_30', 2),
                                    bp.wait_barriers(['ld_k3']),
                                    bp.set_barriers('add_score_30', 1, True), []],
                                   k=self.gen_dim(kp.remap_cell, 1, True)))

            job._fn(kp.load_mask(mode, [loc_map['mask']], bp.set_barriers('ld_mask_3'), bp.wait_barriers(['add_score_30'])))
            for r in range(self.round_times[1]):
                job._fn(
                    kp.noc_k(SplitMode.NORMAL, [loc_map['noc_k_i'][r], loc_map['noc_k_o'][r]], [
                        bp.set_barriers(f'noc_k_3{r}'),
                        bp.wait_barriers([f'add_score_3{r}']),
                        bp.set_barriers(f'noc_k_3{r}', 1, True),
                        bp.wait_barriers([f'add_score_3{r}'], True)
                    ], 8, 0))

                job._fn(
                    kp.l2_auto_matmul1(mode, [loc_map['Q_addr'], loc_map['weight_mm_1'][r + 1], loc_map['ofeature_mm_1'][r + 1]],
                                       [bp.set_barriers(f'mm1_3{r}'),
                                        bp.wait_barriers([f'noc_k_3{r}']), [],
                                        bp.wait_barriers([f'noc_k_3{r}'], True)], self.gen_dim(kp.remap_cell, 1, True), r + 1))

                job._fn(
                    kp.add_score(
                        mode,
                        [loc_map['add_a'][r], loc_map['add_b'][r], loc_map['add_c'][r]],
                        [bp.set_barriers(f'add_score_3{r+1}'),
                         bp.wait_barriers([f'mm1_3{r}']),
                         bp.set_barriers(f'add_score_3{r+1}', 1, True), []],
                    ))
            job._fn(
                kp.add_mask(mode, [loc_map['mask_add_a'], loc_map['mask_add_b'], loc_map['mask_add_o']], [],
                            bp.wait_barriers(['ld_mask_3', f'add_score_3{self.round_times[1]}'])))
            job.scalar_wait(True, bp.wait_barriers([f'add_score_3{self.round_times[1]}'], True))
            job._fn(kp.reduce(mode, [loc_map['mask_add_o'], loc_map['even_m_new']], [], [], type='max'))
            job._fn(kp.max(mode, [loc_map['even_max_a'], loc_map['even_max_b'], loc_map['even_max_o']], [], []))
            job._fn(kp.sub_exp(mode, [loc_map['mask_add_o'], loc_map['even_m_i'], loc_map['P_next']], [], []))
            job._fn(kp.reduce(mode, [loc_map['P_next'], loc_map['even_l_tmp']], [], [], type='sum'))
            job._fn(kp.sub_exp(mode, [loc_map['even_max_a'], loc_map['even_max_o'], loc_map['scale_o']], [], [], True))
            job._fn(kp.mul_add(tiling_status, [loc_map['scale_o'], loc_map['even_l_old'], loc_map['even_l_tmp'], loc_map['even_l_i']], [], []))
            job._fn(kp.add_mul(tiling_status, [loc_map['O_tmp'], loc_map['even_O_old'], loc_map['scale_o'], loc_map['even_O_i']], [14], [], True))

        if isinstance(kp.remap_cell.remain_vars[1], int):
            if kp.remap_cell.remain_vars[1] != 0:
                job._job(self.epilogue_remain(kp, loc_map, tiling_status, deepcopy(bp)))
            else:
                job._job(self.epilogue_no_remain(kp, loc_map, tiling_status, deepcopy(bp)))
        else:
            with job._if(kp.remap_cell.remain_vars[1] != 0):
                job._job(self.epilogue_remain(kp, loc_map, tiling_status, deepcopy(bp)))
            with job._else():
                job._job(self.epilogue_no_remain(kp, loc_map, tiling_status, deepcopy(bp)))
        return job

    def epilogue_remain(self, kp, loc_map, tiling_status, bp):
        job = SHJob()
        offset = (kp.remap_cell.loop_times_list[1] - 2) // 2 * 2
        #odd
        bp.save_context()
        with job._if(kp.remap_cell.loop_times_list[1] % 2 == 1):
            mode = [tiling_status, SplitMode.NORMAL]
            job._fn(kp.vector2tensor(mode, [loc_map['P_next'], loc_map['tensor_i']], bp.set_barriers('v2t_3'), [14]))
            if self.is_need_idx:
                job._fn(kp.load_kv_idx(SplitMode.NORMAL, [], bp.set_barriers('ld_v_idx3'), 5, self.v_idx, 1 + offset))
            else:
                job.scalar_set(bp.set_barriers('ld_v_idx3'))
            job._fn(
                kp.load_v(SplitMode.NORMAL, [loc_map['V_addr']],
                          bp.set_barriers('ld_v3'),
                          bp.wait_barriers(['ld_v_idx3', 'v2t_3']),
                          self.gen_dim(kp.remap_cell, 2, True),
                          need_idx=self.is_need_idx))
            job._fn(
                kp.l2_auto_matmul2(
                    mode, [loc_map['tensor_i'], loc_map['weight_mm_2'][0], loc_map['mm2_o']],
                    [bp.set_barriers('mm2_30'), bp.wait_barriers(['ld_v3']),
                     bp.set_barriers('mm2_30', 1, True), []],
                    n=self.gen_dim(kp.remap_cell, 2, True)))

            for r in range(self.round_times[2]):
                job._fn(
                    kp.noc_v(SplitMode.NORMAL, [loc_map['noc_v_i'][r], loc_map['noc_v_o'][r]], [
                        bp.set_barriers(f'noc_v_3{r}'),
                        bp.wait_barriers([f'mm2_3{r}']),
                        bp.set_barriers(f'noc_v_3{r}', 1, True),
                        bp.wait_barriers([f'mm2_3{r}'], True)
                    ], 8, 0))

                job._fn(
                    kp.l2_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['weight_mm_2'][r + 1], loc_map['mm2_o']], [
                        bp.set_barriers(f'mm2_3{r + 1}'),
                        bp.wait_barriers([f'noc_v_3{r}']),
                        bp.set_barriers(f'mm2_3{r+1}', 1, True),
                        bp.wait_barriers([f'noc_v_3{r}'], True)
                    ], self.gen_dim(kp.remap_cell, 2, True), r + 1))
            job._fn(
                kp.tensor2vector(tiling_status, [loc_map['mm2_o'], loc_map['O_tmp']], [
                    bp.set_barriers('t2v3'),
                    bp.wait_barriers([f'mm2_3{self.round_times[2]}']), [],
                    bp.wait_barriers([f'mm2_3{self.round_times[2]}'], True)
                ],
                                 k=self.gen_dim(kp.remap_cell, 2)))
            if self.is_need_idx:
                job._fn(kp.load_kv_idx(SplitMode.NORMAL, [], bp.set_barriers('ld_k_idx4'), 4, self.k_idx, offset + 2))
            else:
                job.scalar_set(bp.set_barriers('ld_k_idx4'))
            job._fn(
                kp.load_k(SplitMode.NORMAL, [loc_map['K_addr']],
                          bp.set_barriers('ld_k4'),
                          bp.wait_barriers(['ld_k_idx4', 't2v3']),
                          self.gen_dim(kp.remap_cell, 1, True),
                          need_idx=self.is_need_idx))
            job._fn(
                kp.l2_auto_matmul1(mode, [loc_map['Q_addr'], loc_map['weight_mm_1'][0], loc_map['ofeature_mm_1'][0]],
                                   [bp.set_barriers('add_score_40', 2),
                                    bp.wait_barriers(['ld_k4']),
                                    bp.set_barriers('add_score_40', 1, True), []],
                                   k=self.gen_dim(kp.remap_cell, 1, True)))

            job._fn(kp.load_mask(mode, [loc_map['mask']], bp.set_barriers('ld_mask_4'), bp.wait_barriers(['add_score_40'])))
            for r in range(self.round_times[1]):
                job._fn(
                    kp.noc_k(SplitMode.NORMAL, [loc_map['noc_k_i'][r], loc_map['noc_k_o'][r]], [
                        bp.set_barriers(f'noc_k_4{r}'),
                        bp.wait_barriers([f'add_score_4{r}']),
                        bp.set_barriers(f'noc_k_4{r}', 1, True),
                        bp.wait_barriers([f'add_score_4{r}'], True)
                    ], 8, 0))

                job._fn(
                    kp.l2_auto_matmul1(mode, [loc_map['Q_addr'], loc_map['weight_mm_1'][r + 1], loc_map['ofeature_mm_1'][r + 1]],
                                       [bp.set_barriers(f'mm1_4{r}'),
                                        bp.wait_barriers([f'noc_k_4{r}']), [],
                                        bp.wait_barriers([f'noc_k_4{r}'], True)], self.gen_dim(kp.remap_cell, 1, True), r + 1))

                job._fn(
                    kp.add_score(
                        mode,
                        [loc_map['add_a'][r], loc_map['add_b'][r], loc_map['add_c'][r]],
                        [bp.set_barriers(f'add_score_4{r+1}'),
                         bp.wait_barriers([f'mm1_4{r}']),
                         bp.set_barriers(f'add_score_4{r+1}', 1, True), []],
                    ))
            job._fn(
                kp.add_mask(mode, [loc_map['mask_add_a'], loc_map['mask_add_b'], loc_map['mask_add_o']], [],
                            bp.wait_barriers(['ld_mask_4', f'add_score_4{self.round_times[1]}'])))
            job.scalar_wait(True, bp.wait_barriers([f'add_score_4{self.round_times[1]}'], True))
            job._fn(kp.reduce(mode, [loc_map['mask_add_o'], loc_map['odd_m_new']], [], [], type='max'))
            job._fn(kp.max(mode, [loc_map['odd_max_a'], loc_map['odd_max_b'], loc_map['odd_max_o']], [], []))
            job._fn(kp.sub_exp(mode, [loc_map['mask_add_o'], loc_map['odd_m_i'], loc_map['P_next']], [], []))
            job._fn(kp.reduce(mode, [loc_map['P_next'], loc_map['odd_l_tmp']], [], [], type='sum'))
            job._fn(kp.sub_exp(mode, [loc_map['odd_max_a'], loc_map['odd_max_o'], loc_map['scale_o']], [], [], True))
            job._fn(kp.mul_add(tiling_status, [loc_map['scale_o'], loc_map['odd_l_old'], loc_map['odd_l_tmp'], loc_map['odd_l_i']], [], []))
            job._fn(
                kp.add_mul(tiling_status, [loc_map['O_tmp'], loc_map['odd_O_old'], loc_map['scale_o'], loc_map['odd_O_i']],
                           bp.set_barriers('add_mul2'), [], True))

            job._fn(kp.vector2tensor(mode, [loc_map['P_next'], loc_map['tensor_i']], bp.set_barriers('v2t_5'), bp.wait_barriers(['add_mul2'])))
            if self.is_need_idx:
                job._fn(kp.load_kv_idx(SplitMode.NORMAL, [], bp.set_barriers('ld_v_idx5'), 5, self.v_idx, 2 + offset))
            else:
                job.scalar_set(bp.set_barriers('ld_v_idx5'))
            job._fn(
                kp.load_v(SplitMode.NORMAL, [loc_map['V_addr']],
                          bp.set_barriers('ld_v5'),
                          bp.wait_barriers(['ld_v_idx5', 'v2t_5']),
                          self.gen_dim(kp.remap_cell, 2, True),
                          need_idx=self.is_need_idx))
            job._fn(
                kp.l2_auto_matmul2(
                    mode, [loc_map['tensor_i'], loc_map['weight_mm_2'][0], loc_map['mm2_o']],
                    [bp.set_barriers('mm2_40'), bp.wait_barriers(['ld_v5']),
                     bp.set_barriers('mm2_40', 1, True), []],
                    n=self.gen_dim(kp.remap_cell, 2, True)))

            for r in range(self.round_times[2]):
                job._fn(
                    kp.noc_v(SplitMode.NORMAL, [loc_map['noc_v_i'][r], loc_map['noc_v_o'][r]], [
                        bp.set_barriers(f'noc_v_4{r}'),
                        bp.wait_barriers([f'mm2_4{r}']),
                        bp.set_barriers(f'noc_v_4{r}', 1, True),
                        bp.wait_barriers([f'mm2_4{r}'], True)
                    ], 8, 0))

                job._fn(
                    kp.l2_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['weight_mm_2'][r + 1], loc_map['mm2_o']], [
                        bp.set_barriers(f'mm2_4{r + 1}'),
                        bp.wait_barriers([f'noc_v_4{r}']),
                        bp.set_barriers(f'mm2_4{r+1}', 1, True),
                        bp.wait_barriers([f'noc_v_4{r}'], True)
                    ], self.gen_dim(kp.remap_cell, 2, True), r + 1))
            job._fn(
                kp.tensor2vector(tiling_status, [loc_map['mm2_o'], loc_map['O_tmp']], [
                    bp.set_barriers('t2v5'),
                    bp.wait_barriers([f'mm2_4{self.round_times[2]}']), [],
                    bp.wait_barriers([f'mm2_4{self.round_times[2]}'], True)
                ],
                                 k=self.gen_dim(kp.remap_cell, 2)))
            job._job(self.epilogue_odd_remain(kp, loc_map, tiling_status, bp))
        #even
        bp.exit_context()
        with job._else():
            job._job(self.epilogue_even_remain(kp, loc_map, tiling_status, bp))
        return job

    def epilogue_even_remain(self, kp, loc_map, tiling_status, bp):
        job = SHJob()
        offset = (kp.remap_cell.loop_times_list[1] - 2) // 2 * 2
        mode = [tiling_status, SplitMode.NORMAL]
        job._fn(kp.vector2tensor(mode, [loc_map['P_next'], loc_map['tensor_i']], bp.set_barriers('v2t_3'), [14]))
        if self.is_need_idx:
            job._fn(kp.load_kv_idx(SplitMode.NORMAL, [], bp.set_barriers('ld_v_idx3'), 5, self.v_idx, 1 + offset))
        else:
            job.scalar_set(bp.set_barriers('ld_v_idx3'))
        job._fn(
            kp.load_v(SplitMode.NORMAL, [loc_map['V_addr']],
                      bp.set_barriers('ld_v3'),
                      bp.wait_barriers(['ld_v_idx3', 'v2t_3']),
                      self.gen_dim(kp.remap_cell, 2, True),
                      need_idx=self.k_idx))
        job._fn(
            kp.l2_auto_matmul2(
                mode, [loc_map['tensor_i'], loc_map['weight_mm_2'][0], loc_map['mm2_o']],
                [bp.set_barriers('mm2_30'), bp.wait_barriers(['ld_v3']),
                 bp.set_barriers('mm2_30', 1, True), []],
                n=self.gen_dim(kp.remap_cell, 2, True)))
        for r in range(self.round_times[2]):
            job._fn(
                kp.noc_v(SplitMode.NORMAL, [loc_map['noc_v_i'][r], loc_map['noc_v_o'][r]], [
                    bp.set_barriers(f'noc_v_3{r}'),
                    bp.wait_barriers([f'mm2_3{r}']),
                    bp.set_barriers(f'noc_v_3{r}', 1, True),
                    bp.wait_barriers([f'mm2_3{r}'], True)
                ], 8, 0))

            job._fn(
                kp.l2_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['weight_mm_2'][r + 1], loc_map['mm2_o']], [
                    bp.set_barriers(f'mm2_3{r + 1}'),
                    bp.wait_barriers([f'noc_v_3{r}']),
                    bp.set_barriers(f'mm2_3{r+1}', 1, True),
                    bp.wait_barriers([f'noc_v_3{r}'], True)
                ], self.gen_dim(kp.remap_cell, 2, True), r + 1))
        job._fn(
            kp.tensor2vector(tiling_status, [loc_map['mm2_o'], loc_map['O_tmp']], [
                bp.set_barriers('t2v3'),
                bp.wait_barriers([f'mm2_3{self.round_times[2]}']), [],
                bp.wait_barriers([f'mm2_3{self.round_times[2]}'], True)
            ],
                             k=self.gen_dim(kp.remap_cell, 2)))

        mode = [tiling_status, SplitMode.REMAIN]
        offset = (kp.remap_cell.loop_times_list[1] - 2) // 2 * 2
        if self.is_need_idx:
            job._fn(kp.load_kv_idx(SplitMode.REMAIN, [], bp.set_barriers('ld_k_idx5'), 4, self.k_idx, offset + 2))
        else:
            job.scalar_set(bp.set_barriers('ld_k_idx5'))
        job._fn(
            kp.load_k(SplitMode.REMAIN, [loc_map['K_addr']],
                      bp.set_barriers('ld_k5'),
                      bp.wait_barriers(['ld_k_idx5', 't2v3']),
                      self.gen_dim(kp.remap_cell, 1, True),
                      need_idx=self.is_need_idx))
        job._fn(
            kp.l2_auto_matmul1(mode, [loc_map['Q_addr'], loc_map['weight_mm_1'][0], loc_map['ofeature_mm_1'][0]],
                               [bp.set_barriers('add_score_50', 2),
                                bp.wait_barriers(['ld_k5']),
                                bp.set_barriers('add_score_50', 1, True), []],
                               k=self.gen_dim(kp.remap_cell, 1, True)))
        job._fn(kp.load_mask(mode, [loc_map['mask']], bp.set_barriers('ld_mask_5'), bp.wait_barriers(['add_score_50'])))
        for r in range(self.round_times[1]):
            job._fn(
                kp.noc_k(SplitMode.REMAIN, [loc_map['noc_k_i'][r], loc_map['noc_k_o'][r]], [
                    bp.set_barriers(f'noc_k_5{r}'),
                    bp.wait_barriers([f'add_score_5{r}']),
                    bp.set_barriers(f'noc_k_5{r}', 1, True),
                    bp.wait_barriers([f'add_score_5{r}'], True)
                ], 8, 0))

            job._fn(
                kp.l2_auto_matmul1(mode, [loc_map['Q_addr'], loc_map['weight_mm_1'][r + 1], loc_map['ofeature_mm_1'][r + 1]],
                                   [bp.set_barriers(f'mm1_5{r}'),
                                    bp.wait_barriers([f'noc_k_5{r}']), [],
                                    bp.wait_barriers([f'noc_k_5{r}'], True)], self.gen_dim(kp.remap_cell, 1, True), r + 1))

            job._fn(
                kp.add_score(
                    mode,
                    [loc_map['add_a'][r], loc_map['add_b'][r], loc_map['add_c'][r]],
                    [bp.set_barriers(f'add_score_5{r+1}'),
                     bp.wait_barriers([f'mm1_5{r}']),
                     bp.set_barriers(f'add_score_5{r+1}', 1, True), []],
                ))
        job._fn(
            kp.add_mask(mode, [loc_map['mask_add_a'], loc_map['mask_add_b'], loc_map['mask_add_o']], [],
                        bp.wait_barriers(['ld_mask_5', f'add_score_5{self.round_times[1]}'])))
        job.scalar_wait(True, bp.wait_barriers([f'add_score_5{self.round_times[1]}'], True))
        job._fn(kp.reduce(mode, [loc_map['mask_add_o'], loc_map['odd_m_new']], bp.set_barriers('vec_sync0'), [], type='max'))
        job.scalar_wait(False, bp.wait_barriers(['vec_sync0']))
        job._fn(kp.max(mode, [loc_map['odd_max_a'], loc_map['odd_max_b'], loc_map['odd_max_o']], [], []))
        job._fn(kp.sub_exp(mode, [loc_map['mask_add_o'], loc_map['odd_m_i'], loc_map['P_next']], [], []))
        job._fn(kp.reduce(mode, [loc_map['P_next'], loc_map['odd_l_tmp']], [], [], type='sum'))
        job._fn(kp.sub_exp(mode, [loc_map['odd_max_a'], loc_map['odd_max_o'], loc_map['scale_o']], [], [], True))
        job._fn(kp.mul_add(tiling_status, [loc_map['scale_o'], loc_map['odd_l_old'], loc_map['odd_l_tmp'], loc_map['odd_l_i']], [], []))
        job._fn(kp.add_mul(tiling_status, [loc_map['O_tmp'], loc_map['odd_O_old'], loc_map['scale_o'], loc_map['odd_O_i']], [14], [], True))

        job._fn(kp.vector2tensor(mode, [loc_map['P_next'], loc_map['tensor_i']], bp.set_barriers('v2t_6'), [14]))
        if self.is_need_idx:
            job._fn(kp.load_kv_idx(SplitMode.REMAIN, [], bp.set_barriers('ld_v_idx6'), 5, self.v_idx, 2 + offset))
        else:
            job.scalar_set(bp.set_barriers('ld_v_idx6'))
        job._fn(
            kp.load_v(SplitMode.REMAIN, [loc_map['V_addr']],
                      bp.set_barriers('ld_v6'),
                      bp.wait_barriers(['ld_v_idx6', 'v2t_6']),
                      self.gen_dim(kp.remap_cell, 2, True),
                      need_idx=self.is_need_idx))
        job._fn(
            kp.l2_auto_matmul2(
                mode, [loc_map['tensor_i'], loc_map['weight_mm_2'][0], loc_map['mm2_o']],
                [bp.set_barriers('mm2_50'), bp.wait_barriers(['ld_v6']),
                 bp.set_barriers('mm2_50', 1, True), []],
                n=self.gen_dim(kp.remap_cell, 2, True)))

        for r in range(self.round_times[2]):
            job._fn(
                kp.noc_v(SplitMode.REMAIN, [loc_map['noc_v_i'][r], loc_map['noc_v_o'][r]], [
                    bp.set_barriers(f'noc_v_5{r}'),
                    bp.wait_barriers([f'mm2_5{r}']),
                    bp.set_barriers(f'noc_v_5{r}', 1, True),
                    bp.wait_barriers([f'mm2_5{r}'], True)
                ], 8, 0))

            job._fn(
                kp.l2_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['weight_mm_2'][r + 1], loc_map['mm2_o']], [
                    bp.set_barriers(f'mm2_5{r + 1}'),
                    bp.wait_barriers([f'noc_v_5{r}']),
                    bp.set_barriers(f'mm2_5{r+1}', 1, True),
                    bp.wait_barriers([f'noc_v_5{r}'], True)
                ], self.gen_dim(kp.remap_cell, 2, True), r + 1))
        job._fn(
            kp.tensor2vector(tiling_status, [loc_map['mm2_o'], loc_map['O_tmp']], [
                bp.set_barriers('t2v6'),
                bp.wait_barriers([f'mm2_5{self.round_times[2]}']), [],
                bp.wait_barriers([f'mm2_5{self.round_times[2]}'], True)
            ],
                             k=self.gen_dim(kp.remap_cell, 2)))

        job._job(self.common_remain(False, kp, deepcopy(bp), loc_map, tiling_status))
        return job

    def epilogue_odd_remain(self, kp, loc_map, tiling_status, bp):
        job = SHJob()
        mode = [tiling_status, SplitMode.REMAIN]
        offset = (kp.remap_cell.loop_times_list[1] - 2) // 2 * 2
        if self.is_need_idx:
            job._fn(kp.load_kv_idx(SplitMode.REMAIN, [], bp.set_barriers('ld_k_idx5'), 4, self.k_idx, offset + 3))
        else:
            job.scalar_set(bp.set_barriers('ld_k_idx5'))
        job._fn(
            kp.load_k(SplitMode.REMAIN, [loc_map['K_addr']],
                      bp.set_barriers('ld_k5'),
                      bp.wait_barriers(['ld_k_idx5', 't2v5']),
                      self.gen_dim(kp.remap_cell, 1, True),
                      need_idx=self.is_need_idx))
        job._fn(
            kp.l2_auto_matmul1(mode, [loc_map['Q_addr'], loc_map['weight_mm_1'][0], loc_map['ofeature_mm_1'][0]],
                               [bp.set_barriers('add_score_50', 2),
                                bp.wait_barriers(['ld_k5']),
                                bp.set_barriers('add_score_50', 1, True), []],
                               k=self.gen_dim(kp.remap_cell, 1, True)))

        job._fn(kp.load_mask(mode, [loc_map['mask']], bp.set_barriers('ld_mask_5'), bp.wait_barriers(['add_score_50'])))
        for r in range(self.round_times[1]):
            job._fn(
                kp.noc_k(SplitMode.REMAIN, [loc_map['noc_k_i'][r], loc_map['noc_k_o'][r]], [
                    bp.set_barriers(f'noc_k_5{r}'),
                    bp.wait_barriers([f'add_score_5{r}']),
                    bp.set_barriers(f'noc_k_5{r}', 1, True),
                    bp.wait_barriers([f'add_score_5{r}'], True)
                ], 8, 0))

            job._fn(
                kp.l2_auto_matmul1(mode, [loc_map['Q_addr'], loc_map['weight_mm_1'][r + 1], loc_map['ofeature_mm_1'][r + 1]],
                                   [bp.set_barriers(f'mm1_5{r}'),
                                    bp.wait_barriers([f'noc_k_5{r}']), [],
                                    bp.wait_barriers([f'noc_k_5{r}'], True)], self.gen_dim(kp.remap_cell, 1, True), r + 1))

            job._fn(
                kp.add_score(
                    mode,
                    [loc_map['add_a'][r], loc_map['add_b'][r], loc_map['add_c'][r]],
                    [bp.set_barriers(f'add_score_5{r+1}'),
                     bp.wait_barriers([f'mm1_5{r}']),
                     bp.set_barriers(f'add_score_5{r+1}', 1, True), []],
                ))
        job._fn(
            kp.add_mask(mode, [loc_map['mask_add_a'], loc_map['mask_add_b'], loc_map['mask_add_o']], [],
                        bp.wait_barriers(['ld_mask_5', f'add_score_5{self.round_times[1]}'])))
        job.scalar_wait(True, bp.wait_barriers([f'add_score_5{self.round_times[1]}'], True))
        job._fn(kp.reduce(mode, [loc_map['mask_add_o'], loc_map['even_m_new']], [], [], type='max'))
        job._fn(kp.max(mode, [loc_map['even_max_a'], loc_map['even_max_b'], loc_map['even_max_o']], bp.set_barriers('vec_sync0'), []))
        job.scalar_wait(False, bp.wait_barriers(['vec_sync0']))
        job._fn(kp.sub_exp(mode, [loc_map['mask_add_o'], loc_map['even_m_i'], loc_map['P_next']], [], []))
        job._fn(kp.reduce(mode, [loc_map['P_next'], loc_map['even_l_tmp']], [], [], type='sum'))
        job._fn(kp.sub_exp(mode, [loc_map['even_max_a'], loc_map['even_max_o'], loc_map['scale_o']], [], [], True))
        job._fn(kp.mul_add(tiling_status, [loc_map['scale_o'], loc_map['even_l_old'], loc_map['even_l_tmp'], loc_map['even_l_i']], [], []))
        job._fn(kp.add_mul(tiling_status, [loc_map['O_tmp'], loc_map['even_O_old'], loc_map['scale_o'], loc_map['even_O_i']], [14], [], True))

        job._fn(kp.vector2tensor(mode, [loc_map['P_next'], loc_map['tensor_i']], bp.set_barriers('v2t_6'), [14]))
        if self.is_need_idx:
            job._fn(kp.load_kv_idx(SplitMode.REMAIN, [], bp.set_barriers('ld_v_idx6'), 5, self.v_idx, 3 + offset))
        else:
            job.scalar_set(bp.set_barriers('ld_v_idx6'))
        job._fn(
            kp.load_v(SplitMode.REMAIN, [loc_map['V_addr']],
                      bp.set_barriers('ld_v6'),
                      bp.wait_barriers(['ld_v_idx6', 'v2t_6']),
                      self.gen_dim(kp.remap_cell, 2, True),
                      need_idx=self.is_need_idx))
        job._fn(
            kp.l2_auto_matmul2(
                mode, [loc_map['tensor_i'], loc_map['weight_mm_2'][0], loc_map['mm2_o']],
                [bp.set_barriers('mm2_50'), bp.wait_barriers(['ld_v6']),
                 bp.set_barriers('mm2_50', 1, True), []],
                n=self.gen_dim(kp.remap_cell, 2, True)))

        for r in range(self.round_times[2]):
            job._fn(
                kp.noc_v(SplitMode.REMAIN, [loc_map['noc_v_i'][r], loc_map['noc_v_o'][r]], [
                    bp.set_barriers(f'noc_v_5{r}'),
                    bp.wait_barriers([f'mm2_5{r}']),
                    bp.set_barriers(f'noc_v_5{r}', 1, True),
                    bp.wait_barriers([f'mm2_5{r}'], True)
                ], 8, 0))

            job._fn(
                kp.l2_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['weight_mm_2'][r + 1], loc_map['mm2_o']], [
                    bp.set_barriers(f'mm2_5{r + 1}'),
                    bp.wait_barriers([f'noc_v_5{r}']),
                    bp.set_barriers(f'mm2_5{r+1}', 1, True),
                    bp.wait_barriers([f'noc_v_5{r}'], True)
                ], self.gen_dim(kp.remap_cell, 2, True), r + 1))
        job._fn(
            kp.tensor2vector(tiling_status, [loc_map['mm2_o'], loc_map['O_tmp']], [
                bp.set_barriers('t2v6'),
                bp.wait_barriers([f'mm2_5{self.round_times[2]}']), [],
                bp.wait_barriers([f'mm2_5{self.round_times[2]}'], True)
            ],
                             k=self.gen_dim(kp.remap_cell, 2)))

        job._job(self.common_remain(True, kp, deepcopy(bp), loc_map, tiling_status))
        return job

    def epilogue_no_remain(self, kp, loc_map, tiling_status, bp):

        job = SHJob()
        offset = (kp.remap_cell.loop_times_list[1] - 2) // 2 * 2
        mode = [tiling_status, SplitMode.NORMAL]
        job._fn(kp.vector2tensor(mode, [loc_map['P_next'], loc_map['tensor_i']], bp.set_barriers('v2t_3'), [14]))
        if self.is_need_idx:
            job._fn(kp.load_kv_idx(SplitMode.NORMAL, [], bp.set_barriers('ld_v_idx3'), 5, self.v_idx, 1 + offset))
        else:
            job.scalar_set(bp.set_barriers('ld_v_idx3'))
        job._fn(
            kp.load_v(SplitMode.NORMAL, [loc_map['V_addr']],
                      bp.set_barriers('ld_v3'),
                      bp.wait_barriers(['ld_v_idx3', 'v2t_3']),
                      self.gen_dim(kp.remap_cell, 2, True),
                      need_idx=self.is_need_idx))
        job._fn(
            kp.l2_auto_matmul2(
                mode, [loc_map['tensor_i'], loc_map['weight_mm_2'][0], loc_map['mm2_o']],
                [bp.set_barriers('mm2_30'), bp.wait_barriers(['ld_v3']),
                 bp.set_barriers('mm2_30', 1, True), []],
                n=self.gen_dim(kp.remap_cell, 2, True)))

        for r in range(self.round_times[2]):
            job._fn(
                kp.noc_v(SplitMode.NORMAL, [loc_map['noc_v_i'][r], loc_map['noc_v_o'][r]], [
                    bp.set_barriers(f'noc_v_3{r}'),
                    bp.wait_barriers([f'mm2_3{r}']),
                    bp.set_barriers(f'noc_v_3{r}', 1, True),
                    bp.wait_barriers([f'mm2_3{r}'], True)
                ], 8, 0))

            job._fn(
                kp.l2_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['weight_mm_2'][r + 1], loc_map['mm2_o']], [
                    bp.set_barriers(f'mm2_3{r + 1}'),
                    bp.wait_barriers([f'noc_v_3{r}']),
                    bp.set_barriers(f'mm2_3{r+1}', 1, True),
                    bp.wait_barriers([f'noc_v_3{r}'], True)
                ], self.gen_dim(kp.remap_cell, 2, True), r + 1))
        job._fn(
            kp.tensor2vector(tiling_status, [loc_map['mm2_o'], loc_map['O_tmp']], [
                bp.set_barriers('t2v3'),
                bp.wait_barriers([f'mm2_3{self.round_times[2]}']), [],
                bp.wait_barriers([f'mm2_3{self.round_times[2]}'], True)
            ],
                             k=self.gen_dim(kp.remap_cell, 2)))
        bp.save_context()
        with job._if(kp.remap_cell.loop_times_list[1] % 2 == 1):
            if self.is_need_idx:
                job._fn(kp.load_kv_idx(SplitMode.NORMAL, [], bp.set_barriers('ld_k_idx4'), 4, self.k_idx, offset + 2))
            else:
                job.scalar_set(bp.set_barriers('ld_k_idx4'))
            job._fn(
                kp.load_k(SplitMode.NORMAL, [loc_map['K_addr']],
                          bp.set_barriers('ld_k4'),
                          bp.wait_barriers(['ld_k_idx4', 't2v3']),
                          self.gen_dim(kp.remap_cell, 1, True),
                          need_idx=self.is_need_idx))
            job._fn(
                kp.l2_auto_matmul1(mode, [loc_map['Q_addr'], loc_map['weight_mm_1'][0], loc_map['ofeature_mm_1'][0]],
                                   [bp.set_barriers('add_score_40', 2),
                                    bp.wait_barriers(['ld_k4']),
                                    bp.set_barriers('add_score_40', 1, True), []],
                                   k=self.gen_dim(kp.remap_cell, 1, True)))

            job._fn(kp.load_mask(mode, [loc_map['mask']], bp.set_barriers('ld_mask_4'), bp.wait_barriers(['add_score_40'])))
            for r in range(self.round_times[1]):
                job._fn(
                    kp.noc_k(SplitMode.NORMAL, [loc_map['noc_k_i'][r], loc_map['noc_k_o'][r]], [
                        bp.set_barriers(f'noc_k_4{r}'),
                        bp.wait_barriers([f'add_score_4{r}']),
                        bp.set_barriers(f'noc_k_4{r}', 1, True),
                        bp.wait_barriers([f'add_score_4{r}'], True)
                    ], 8, 0))

                job._fn(
                    kp.l2_auto_matmul1(mode, [loc_map['Q_addr'], loc_map['weight_mm_1'][r + 1], loc_map['ofeature_mm_1'][r + 1]],
                                       [bp.set_barriers(f'mm1_4{r}'),
                                        bp.wait_barriers([f'noc_k_4{r}']), [],
                                        bp.wait_barriers([f'noc_k_4{r}'], True)], self.gen_dim(kp.remap_cell, 1, True), r + 1))

                job._fn(
                    kp.add_score(
                        mode,
                        [loc_map['add_a'][r], loc_map['add_b'][r], loc_map['add_c'][r]],
                        [bp.set_barriers(f'add_score_4{r+1}'),
                         bp.wait_barriers([f'mm1_4{r}']),
                         bp.set_barriers(f'add_score_4{r+1}', 1, True), []],
                    ))
            job._fn(
                kp.add_mask(mode, [loc_map['mask_add_a'], loc_map['mask_add_b'], loc_map['mask_add_o']], [],
                            bp.wait_barriers(['ld_mask_4', f'add_score_4{self.round_times[1]}'])))
            job.scalar_wait(True, bp.wait_barriers([f'add_score_4{self.round_times[1]}'], True))
            job._fn(kp.reduce(mode, [loc_map['mask_add_o'], loc_map['odd_m_new']], [], [], type='max'))
            job._fn(kp.max(mode, [loc_map['odd_max_a'], loc_map['odd_max_b'], loc_map['odd_max_o']], [], []))
            job._fn(kp.sub_exp(mode, [loc_map['mask_add_o'], loc_map['odd_m_i'], loc_map['P_next']], [], []))
            job._fn(kp.reduce(mode, [loc_map['P_next'], loc_map['odd_l_tmp']], [], [], type='sum'))
            job._fn(kp.sub_exp(mode, [loc_map['odd_max_a'], loc_map['odd_max_o'], loc_map['scale_o']], [], [], True))
            job._fn(kp.mul_add(tiling_status, [loc_map['scale_o'], loc_map['odd_l_old'], loc_map['odd_l_tmp'], loc_map['odd_l_i']], [], []))
            job._fn(
                kp.add_mul(tiling_status, [loc_map['O_tmp'], loc_map['odd_O_old'], loc_map['scale_o'], loc_map['odd_O_i']],
                           bp.set_barriers('add_mul2'), [], True))

            job._fn(kp.vector2tensor(mode, [loc_map['P_next'], loc_map['tensor_i']], bp.set_barriers('v2t_5'), bp.wait_barriers(['add_mul2'])))
            if self.is_need_idx:
                job._fn(kp.load_kv_idx(SplitMode.NORMAL, [], bp.set_barriers('ld_v_idx5'), 5, self.v_idx, 2 + offset))
            else:
                job.scalar_set(bp.set_barriers('ld_v_idx5'))
            job._fn(
                kp.load_v(SplitMode.NORMAL, [loc_map['V_addr']],
                          bp.set_barriers('ld_v5'),
                          bp.wait_barriers(['ld_v_idx5', 'v2t_5']),
                          self.gen_dim(kp.remap_cell, 2, True),
                          need_idx=self.is_need_idx))
            job._fn(
                kp.l2_auto_matmul2(
                    mode, [loc_map['tensor_i'], loc_map['weight_mm_2'][0], loc_map['mm2_o']],
                    [bp.set_barriers('mm2_40'), bp.wait_barriers(['ld_v5']),
                     bp.set_barriers('mm2_40', 1, True), []],
                    n=self.gen_dim(kp.remap_cell, 2, True)))

            for r in range(self.round_times[2]):
                job._fn(
                    kp.noc_v(SplitMode.NORMAL, [loc_map['noc_v_i'][r], loc_map['noc_v_o'][r]], [
                        bp.set_barriers(f'noc_v_4{r}'),
                        bp.wait_barriers([f'mm2_4{r}']),
                        bp.set_barriers(f'noc_v_4{r}', 1, True),
                        bp.wait_barriers([f'mm2_4{r}'], True)
                    ], 8, 0))

                job._fn(
                    kp.l2_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['weight_mm_2'][r + 1], loc_map['mm2_o']], [
                        bp.set_barriers(f'mm2_4{r + 1}'),
                        bp.wait_barriers([f'noc_v_4{r}']),
                        bp.set_barriers(f'mm2_4{r+1}', 1, True),
                        bp.wait_barriers([f'noc_v_4{r}'], True)
                    ], self.gen_dim(kp.remap_cell, 2, True), r + 1))
            job._fn(
                kp.tensor2vector(tiling_status, [loc_map['mm2_o'], loc_map['O_tmp']], [
                    bp.set_barriers('t2v6'),
                    bp.wait_barriers([f'mm2_4{self.round_times[2]}']), [],
                    bp.wait_barriers([f'mm2_4{self.round_times[2]}'], True)
                ],
                                 k=self.gen_dim(kp.remap_cell, 2)))
            job._job(self.common_remain(False, kp, deepcopy(bp), loc_map, tiling_status))
        bp.exit_context()
        with job._else():
            job.scalar_wait(False, bp.wait_barriers(['t2v3']))
            job.scalar_set(bp.set_barriers('t2v6'))
            job._job(self.common_remain(True, kp, deepcopy(bp), loc_map, tiling_status))
        return job

    def common_remain(self, flag, kp, bp, loc_map, tiling_status):
        job = SHJob()
        if flag == False:
            job._fn(kp.add_res(tiling_status, [loc_map['O_tmp'], loc_map['even_O_old'], loc_map['even_O_i']], [], bp.wait_barriers(['t2v6']), True))
            job._fn(kp.div(tiling_status, [loc_map['even_O_i'], loc_map['odd_l_i'], 0x8000], bp.set_barriers('div'), [], True))
            job._fn(kp.vector2tensor_res(tiling_status, [0x8000, loc_map['tensor_i']], bp.set_barriers('v2t_8'), bp.wait_barriers(['div']), True))
        else:
            job._fn(kp.add_res(tiling_status, [loc_map['O_tmp'], loc_map['odd_O_old'], loc_map['odd_O_i']], [], bp.wait_barriers(['t2v6']), True))
            job._fn(kp.div(tiling_status, [loc_map['odd_O_i'], loc_map['even_l_i'], 0], bp.set_barriers('div'), [], True))
            job._fn(kp.vector2tensor_res(tiling_status, [0, loc_map['tensor_i']], bp.set_barriers('v2t_8'), bp.wait_barriers(['div']), True))
        last_k = self.gen_last_k(kp.remap_cell)
        job._fn(kp.store(tiling_status, [loc_map['tensor_i']], [14], bp.wait_barriers(['v2t_8']), k=last_k))
        job.scalar_wait(False, [14])
        return job

    def forward(self, remap_cell, loc_map, batch = 1):
        job = SHJob()
        loc_map = loc_map.__dict__['l2_attr']['l2_alloc']
        attention_type, round_times = self.gen_type(remap_cell)
        algorithm = Algorithm.Flash_Attention
        kp = KernelProxy(self.i_list, self.o_list, remap_cell, attention_type, algorithm, True, True)
        job._fn(kp.load_lut(None, loc_map, [], []))
        job.set_addr_generator(remap_cell.addr_gens[0])
        if not self.is_need_idx:
            job.set_addr_generator(remap_cell.addr_gens[1])
            job.set_addr_generator(remap_cell.addr_gens[2])
        job.set_addr_generator(remap_cell.addr_gens[3])
        job.set_addr_generator(remap_cell.addr_gens[-1])
        self.round_times = round_times
        q_loop = Var('q_loop', dtype=SHType.int32)
        job.set_scalar_addr_id(9)
        head_no = Var('head_no', dtype=SHType.int32)
        with job._for(head_no, 0, head_no < int(remap_cell.heads[0]), 1):
            with job._for(q_loop, 0, q_loop < kp.remap_cell.loop_times_list[0], 1):
                job._job(self.prologue_forward(kp, loc_map, SplitMode.NORMAL))
            with job._if(kp.remap_cell.remain_vars[0] != 0):
                job._job(self.prologue_forward(kp, loc_map, SplitMode.REMAIN))
        return job


class MaskFlashScheduler(FlashScheduler):

    def __init__(self, tensor_in_list, tensor_out_list, attrs) -> None:
        super().__init__(tensor_in_list, tensor_out_list, attrs)

    def forward(self, remap_cell, loc_map, batch = 1):
        job = SHJob()
        loc_map = loc_map.__dict__
        attention_type, round_times = self.gen_type(remap_cell)
        algorithm = Algorithm.Flash_Attention
        kp = KernelProxy(self.i_list, self.o_list, remap_cell, attention_type, algorithm)
        remap_cell.addr_gens[3], remap_cell.addr_gens[4] = remap_cell.addr_gens[4], remap_cell.addr_gens[3]
        job.set_addr_generator(remap_cell.addr_gens[0])
        job.set_addr_generator(remap_cell.addr_gens[3])
        job.set_addr_generator(remap_cell.addr_gens[-1])
        job._fn(kp.load_lut(None, loc_map, [], []))
        job._group_init(round_times[1] + 1)
        i = Var('i', dtype=SHType.int32)
        q_loop = Var('q_loop', dtype=SHType.int32)
        job.set_scalar_addr_id(9)
        tcm_q_times = int(remap_cell.var_list[0] // remap_cell.normal_vars[3])
        tcm_k_times = int(remap_cell.var_list[1] // remap_cell.normal_vars[3])
        for b in range(batch):
            job._fn(kp.reorder_v(SplitMode.NORMAL, [], [], b))
            if remap_cell.var_list[1] % remap_cell.normal_vars[1] != 0:
                job._fn(kp.reorder_v(SplitMode.REMAIN, [14], [], b))
            else:
                job.scalar_set([14])
            for i in range(tcm_q_times):
                job._job(self.reorder_q(kp, SplitMode.NORMAL, i, b, round_times))
            if remap_cell.var_list[0] % remap_cell.normal_vars[3] != 0:
                job._job(self.reorder_q(kp, SplitMode.REMAIN, tcm_q_times, b, round_times))
            for i in range(tcm_k_times):
                job._job(self.reorder_k(kp, SplitMode.NORMAL, i, b, round_times))
            if remap_cell.var_list[1] % remap_cell.normal_vars[3] != 0:
                job._job(self.reorder_k(kp, SplitMode.REMAIN, tcm_k_times, b, round_times))
            job.scalar_wait(False, [14])
            with job._for(q_loop, 0, q_loop < int(remap_cell.loop_times_list[0]), 1):
                job._job(self.mask_forward(kp, loc_map, SplitMode.NORMAL))
            if remap_cell.remain_vars[0] != 0:
                job._job(self.mask_forward(kp, loc_map, SplitMode.REMAIN))
        return job


class FAScheduler(FlashScheduler):

    def __init__(self, tensor_in_list, tensor_out_list, attrs) -> None:
        super().__init__(tensor_in_list, tensor_out_list, attrs)

    def load_noc_mask(self, job, loc_map, cond, idx_in_Mask, kp, Mask_Idx, tiling_status):

        with job._if(cond):
            job.set_inter_barrier_semaphore(12, self.attrs['tile_num'] - 1)
            job.set_scalar_addr_id(6)
            job.scalar_set_inter_barrier([13])
            mask_addr = self.i_list[3].addr + (idx_in_Mask * kp.remap_cell.var_list[2] +
                                               Mask_Idx * kp.remap_cell.normal_vars[1]) * kp.remap_cell.i_size[3]
            job._fn(kp.load_mask_one_tile(tiling_status, [mask_addr, loc_map['mask']], [[7], [6], [], []], 6))
            job._fn(kp.noc_mask(tiling_status, [loc_map['mask']], [[8], [7], [11], [12]], 6))
        with job._else():
            job.scalar_wait(False, [6])
            job.scalar_wait(True, [13])
            job.set_scalar_addr_id(14)
            job.scalar_set_inter_barrier([12])
            job.scalar_wait(True, [11])
            job.scalar_set([8])
        job.scalar_wait(False, [8])

    def gen_matmul1(self, job, kp, loc_map, mode, k, idx = 0):
        lid = Var('lid', dtype=SHType.int32)
        if kp.remap_cell.heads[0] < 1.0:
            with job._if(lid < self.attrs['tile_used']):
                job._fn(kp.load_k(mode[1], [loc_map['K_addr']], [1], [0], k, need_idx=False))
                job._fn(kp.l2_auto_matmul1(mode, [loc_map['Q_addr'], loc_map['K_addr'], loc_map['first_S_cur']], [[2], [1], [0], []], k, idx))
                # noc
                job._fn(kp.noc_S_cur(mode, [loc_map['first_S_cur'], loc_map['noc_S_cur_1']], [[3], [2], [1], [0]], 8))
                job._fn(kp.add_noc(mode[1], [loc_map['first_S_cur'], loc_map['noc_S_cur_1'], loc_map['add_noc_S_cur_1']], [[4], [3], [2], [1]], 9, False))
                job._fn(kp.noc_S_cur(mode, [loc_map['noc_S_cur_1'], loc_map['noc_S_cur_2']], [[5], [4], [3], [2]], 8))
                job._fn(
                    kp.add_noc(mode[1], [loc_map['add_noc_S_cur_1'], loc_map['noc_S_cur_2'], loc_map['add_noc_S_cur_2']], [[14], [5], [4], [3]], 9,
                            False))

                job.scalar_wait(True, [4])
            with job._if(lid >= self.attrs['tile_used']):
                job.scalar_wait(False, [0])
                job.scalar_set([14])

        elif kp.remap_cell.heads[0] == 1.0:
            with job._if(lid < self.attrs['tile_used']):
                job._fn(kp.load_k(mode[1], [loc_map['K_addr']], [1], [0], k, need_idx=False))
                job._fn(kp.l2_auto_matmul1(mode, [loc_map['Q_addr'], loc_map['K_addr'], loc_map['add_noc_S_cur_2']], [[14], [1], [], []], k, idx))
            
            with job._if(lid >= self.attrs['tile_used']):
                job.scalar_wait(False, [0])
                job.scalar_set([14])


    def gen_matmul2(self, job, kp, loc_map, mode, k, idx = 0):
        job._fn(kp.load_v(mode[1], [loc_map['V_addr']], [12], [13], k, need_idx=False))
        job._fn(kp.l2_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['V_addr'], loc_map['even_O_tmp']], [[0], [12], [], []], k, idx, True))

    def prelogue_forward(self, kp, loc_map, tiling_status, q_loop, Mask_tile_stride):
        job = SHJob()
        mode = [tiling_status, SplitMode.NORMAL]
        # load q
        job._fn(kp.load_q(tiling_status, [loc_map['Q_addr']], [0], [], kp.remap_cell.head_dim * kp.remap_cell.heads[0]))
        k = int(kp.remap_cell.head_dim * kp.remap_cell.heads[1])
        #----------0--------------------------
        self.gen_matmul1(job, kp, loc_map, mode, k)
        # load mask
        lid = Var('lid', dtype=SHType.int32)
        cond = lid == q_loop * kp.remap_cell.normal_vars[0] // Mask_tile_stride
        idx_in_Mask = q_loop * kp.remap_cell.normal_vars[0] % Mask_tile_stride
        # set ring tile_num
        tile_num = self.attrs['tile_num']
        code = ""
        code += f"int maskIdxId = {q_loop * kp.remap_cell.normal_vars[0] // Mask_tile_stride};\n"
        code += f"int tile_num = {tile_num};\n"
        code += "SET_ADDR_ID(14, ring_map[(maskIdxId)%tile_num]);"
        job._fn(code)

        job.scalar_set([6])
        self.load_noc_mask(job, loc_map, cond, idx_in_Mask, kp, 0, SplitMode.NORMAL)
        # add mask
        job._fn(kp.add_noc_mask(mode, [loc_map['add_noc_S_cur_2'], loc_map['mask'], loc_map['masked_S_cur']], [[6], [14], [], []], 1))

        #reduce
        job._fn(kp.reduce(mode, [loc_map['masked_S_cur'], loc_map['first_m_i']], [], [], type='max'))
        job._fn(kp.sub_exp(mode, [loc_map['masked_S_cur'], loc_map['first_m_i'], loc_map['first_P_cur']], [9], []))  # pur_0
        job._fn(kp.vector2tensor(mode, [loc_map['first_P_cur'], loc_map['tensor_i']], [10], [9]))
        job._fn(kp.reduce(mode, [loc_map['first_P_cur'], loc_map['first_l_i']], [0], [10], type='sum'))

        # ----------1--------------------------
        self.gen_matmul1(job, kp, loc_map, mode, k, 0)
        self.load_noc_mask(job, loc_map, cond, idx_in_Mask, kp, 1, SplitMode.NORMAL)
        # add mask
        job._fn(kp.add_noc_mask(mode, [loc_map['add_noc_S_cur_2'], loc_map['mask'], loc_map['masked_S_cur']], [[6], [14], [], []], 1))

        # ugm -> rdm + m
        job._fn(kp.reduce(mode, [loc_map['S_next'], loc_map['first_m_tmp']], [], [], type='max'))
        job._fn(kp.max(mode, [loc_map['first_m_i_old'], loc_map['first_m_tmp'], loc_map['first_m_i_new']], [], []))
        job._fn(kp.sub_exp(mode, [loc_map['S_next'], loc_map['first_m_i_new'], loc_map['first_P_next']], [], []))  #p_cur_1
        job._fn(kp.reduce(mode, [loc_map['first_P_next'], loc_map['first_l_tmp']], [13], [], type='sum'))
        #load V
        self.gen_matmul2(job, kp, loc_map, mode, k)
        # # sub_exp
        job._fn(kp.sub_exp(mode, [loc_map['first_m_i_old'], loc_map['first_m_i_new'], loc_map['scale_o']], [], [], True))
        job._fn(kp.mul_add(tiling_status, [loc_map['scale_o'], loc_map['first_l_old'], loc_map['first_l_tmp'], loc_map['second_l_i']], [], []))
        job._fn(kp.mul(tiling_status, [loc_map['even_O_tmp'], loc_map['scale_o'], loc_map['first_O_i']], [14], [0], False))  # 5 2 2

        job._job(self.pipeline(kp, loc_map, tiling_status, cond, idx_in_Mask))

        with job._if(cond):
            job.set_inter_barrier_semaphore(12, 1)
        return job

    def pipeline(self, kp, loc_map, tiling_status, cond, idx_in_Mask):
        job = SHJob()
        j = Var('j', dtype=SHType.int32)
        k = int(kp.remap_cell.head_dim * kp.remap_cell.heads[1])
        mode = [tiling_status, SplitMode.NORMAL]
        with job._for(j, 0, j < (kp.remap_cell.loop_times_list[1] - 2) // 2, 1):
            job._fn(kp.vector2tensor(mode, [loc_map['even_P_next'], loc_map['tensor_i']], [13, 9, 10], [14]))  #p_cur1

            self.gen_matmul2(job, kp, loc_map, mode, k, 2 * j + 1)

            self.gen_matmul1(job, kp, loc_map, mode, k, 0)
            self.load_noc_mask(job, loc_map, cond, idx_in_Mask, kp, 2 * j + 2, SplitMode.NORMAL)

            #add mask
            job._fn(kp.add_noc_mask(mode, [loc_map['add_noc_S_cur_2'], loc_map['mask'], loc_map['masked_S_cur']], [[6], [14], [], []], 1))

            # ugm
            job._fn(kp.reduce(mode, [loc_map['S_next'], loc_map['first_m_tmp']], [], [], type='max'))  # 4 2
            job._fn(kp.max(mode, [loc_map['even_m_i_old'], loc_map['first_m_tmp'], loc_map['even_m_new']], [], []))  # 1 2 3
            job._fn(kp.sub_exp(mode, [loc_map['even_m_i_old'], loc_map['even_m_new'], loc_map['even_scale_o']], [], [9], True))  #1  3  7
            job._fn(kp.sub_exp(mode, [loc_map['S_next'], loc_map['even_m_new'], loc_map['even_P_next']], [], []))  # 4 3 6  #p_cur2
            job._fn(kp.reduce(mode, [loc_map['even_P_next'], loc_map['even_l_tmp']], [11], [10], type='sum'))  # 6 2

            job._fn(kp.mul_add(tiling_status, [loc_map['even_scale_o'], loc_map['even_l_old'], loc_map['even_l_tmp'], loc_map['even_l_i']], [],
                               []))  # 4 1 2 7
            job._fn(
                kp.add_mul(tiling_status, [loc_map['even_O_tmp'], loc_map['even_O_old'], loc_map['even_scale_o'], loc_map['even_O_i']], [14], [],
                           False))  # 5 6 7 2

            job._fn(kp.vector2tensor(mode, [loc_map['odd_P_next'], loc_map['tensor_i']], [13, 9, 10], [11, 14]))  #6-7 #p_cur2
            #load v
            self.gen_matmul2(job, kp, loc_map, mode, k, 2 * j + 2)  #07->5

            self.gen_matmul1(job, kp, loc_map, mode, k, 0)

            self.load_noc_mask(job, loc_map, cond, idx_in_Mask, kp, 2 * j + 3, SplitMode.NORMAL)
            # #add mask
            job._fn(kp.add_noc_mask(mode, [loc_map['add_noc_S_cur_2'], loc_map['mask'], loc_map['masked_S_cur']], [[6], [14], [], []], 1))

            # ugm
            job._fn(kp.reduce(mode, [loc_map['S_next'], loc_map['first_m_tmp']], [], [], type='max'))  # 4 2
            job._fn(kp.max(mode, [loc_map['odd_m_i_old'], loc_map['first_m_tmp'], loc_map['odd_m_new']], [], []))  # 3 2 1
            job._fn(kp.sub_exp(mode, [loc_map['S_next'], loc_map['odd_m_new'], loc_map['odd_P_next']], [], [9]))  # 4 1 # 6
            job._fn(kp.sub_exp(mode, [loc_map['odd_m_i_old'], loc_map['odd_m_new'], loc_map['scale_o']], [], [], True))  # 3 1 2
            job._fn(kp.reduce(mode, [loc_map['odd_P_next'], loc_map['odd_l_tmp']], [], [10], type='sum'))  # 6 2
            job._fn(kp.mul_add(tiling_status, [loc_map['scale_o'], loc_map['odd_l_old'], loc_map['odd_l_tmp'], loc_map['odd_l_i']], [],
                               []))  # 2 4 2 1

            job._fn(kp.add_mul(tiling_status, [loc_map['odd_O_tmp'], loc_map['odd_O_old'], loc_map['scale_o'], loc_map['odd_O_i']], [14], [],
                               False))  # 5 1 2 3

        with job._if(kp.remap_cell.remain_vars[1] != 0):
            job._job(self.epilogue_remain(kp, loc_map, tiling_status, cond, idx_in_Mask))
        with job._else():
            job._job(self.epilogue_no_remain(kp, loc_map, tiling_status, cond, idx_in_Mask))

        return job

    def epilogue_remain(self, kp, loc_map, tiling_status, cond, idx_in_Mask):
        job = SHJob()
        offset = (kp.remap_cell.loop_times_list[1] - 2) // 2 * 2
        k = int(kp.remap_cell.head_dim * kp.remap_cell.heads[1])

        with job._if(kp.remap_cell.loop_times_list[1] % 2 == 1):
            mode = [tiling_status, SplitMode.NORMAL]
            #v2t
            job._fn(kp.vector2tensor(mode, [loc_map['even_P_next'], loc_map['tensor_i']], [13, 9, 10], [14]))
            #ldv+mm2
            self.gen_matmul2(job, kp, loc_map, mode, k, offset + 1)  #07->5

            # ldk+mm1
            self.gen_matmul1(job, kp, loc_map, mode, k, 0)
            #ldmask+addmask
            self.load_noc_mask(job, loc_map, cond, idx_in_Mask, kp, offset + 2, SplitMode.NORMAL)
            job._fn(kp.add_noc_mask(mode, [loc_map['add_noc_S_cur_2'], loc_map['mask'], loc_map['masked_S_cur']], [[6], [14], [], []], 1))

            # ugm
            job._fn(kp.reduce(mode, [loc_map['S_next'], loc_map['first_m_tmp']], [], [], type='max'))  # 4 2
            job._fn(kp.max(mode, [loc_map['even_m_i_old'], loc_map['first_m_tmp'], loc_map['even_m_new']], [], []))  # 1 2 3
            job._fn(kp.sub_exp(mode, [loc_map['even_m_i_old'], loc_map['even_m_new'], loc_map['even_scale_o']], [], [9], True))  #1  3  7
            job._fn(kp.sub_exp(mode, [loc_map['S_next'], loc_map['even_m_new'], loc_map['even_P_next']], [], []))  # 4 3 6
            job._fn(kp.reduce(mode, [loc_map['even_P_next'], loc_map['even_l_tmp']], [], [10], type='sum'))  # 6 2

            job._fn(kp.mul_add(tiling_status, [loc_map['even_scale_o'], loc_map['even_l_old'], loc_map['even_l_tmp'], loc_map['even_l_i']], [],
                               []))  # 4 1 2 7
            job._fn(
                kp.add_mul(tiling_status, [loc_map['even_O_tmp'], loc_map['even_O_old'], loc_map['even_scale_o'], loc_map['even_O_i']], [14], [],
                           False))  # 5 6 7 2
            #v2t
            job._fn(kp.vector2tensor(mode, [loc_map['even_P_next'], loc_map['tensor_i']], [13, 9, 10], [14]))
            #ldv+mm2
            self.gen_matmul2(job, kp, loc_map, mode, k, offset + 2)  #07->5

            job._job(self.epilogue_odd_remain(kp, loc_map, tiling_status, cond, idx_in_Mask))

        with job._else():
            job._job(self.epilogue_even_remain(kp, loc_map, tiling_status, cond, idx_in_Mask))
        return job

    def epilogue_even_remain(self, kp, loc_map, tiling_status, cond, idx_in_Mask):
        job = SHJob()
        offset = (kp.remap_cell.loop_times_list[1] - 2) // 2 * 2
        mode = [tiling_status, SplitMode.NORMAL]
        k = int(kp.remap_cell.head_dim * kp.remap_cell.heads[1])
        #v2t
        job._fn(kp.vector2tensor(mode, [loc_map['even_P_next'], loc_map['tensor_i']], [13, 9, 10], [14]))  # 6 7

        #ldv+mm2
        self.gen_matmul2(job, kp, loc_map, mode, k, offset + 1)  #07->5

        mode = [tiling_status, SplitMode.REMAIN]
        #ldk+mm1
        self.gen_matmul1(job, kp, loc_map, mode, k, 0)

        #ldmask+addmask
        self.load_noc_mask(job, loc_map, cond, idx_in_Mask, kp, offset + 2, SplitMode.REMAIN)

        job._fn(kp.add_mask(mode, [loc_map['add_noc_S_cur_2'], loc_map['mask'], loc_map['masked_S_cur']], [], [14]))

        #rdm+max
        job._fn(kp.reduce(mode, [loc_map['S_next'], loc_map['first_m_tmp']], [], [], type='max'))  # 4 2
        job._fn(kp.max(mode, [loc_map['even_m_i_old'], loc_map['first_m_tmp'], loc_map['even_m_new']], [], []))  # 1 2 3
        job._fn(kp.sub_exp(mode, [loc_map['even_m_i_old'], loc_map['even_m_new'], loc_map['even_scale_o']], [], [9], True))  #1  3  7
        job._fn(kp.sub_exp(mode, [loc_map['S_next'], loc_map['even_m_new'], loc_map['even_P_next']], [], []))  # 4 3 6
        job._fn(kp.reduce(mode, [loc_map['even_P_next'], loc_map['even_l_tmp']], [], [10], type='sum'))  # 6 2

        job._fn(kp.mul_add(tiling_status, [loc_map['even_scale_o'], loc_map['even_l_old'], loc_map['even_l_tmp'], loc_map['even_l_i']], [],
                           []))  # 4 1 2 7
        job._fn(
            kp.add_mul(tiling_status, [loc_map['even_O_tmp'], loc_map['even_O_old'], loc_map['even_scale_o'], loc_map['even_O_i']], [14], [],
                       False))  # 5 6 7 2

        #v2t
        job._fn(kp.vector2tensor(mode, [loc_map['even_P_next'], loc_map['tensor_i']], [13], [14]))

        #ldv+mm2
        self.gen_matmul2(job, kp, loc_map, mode, k, offset + 2)  #07->5
        job._job(self.common_remain(False, kp, loc_map, tiling_status))
        return job

    def epilogue_odd_remain(self, kp, loc_map, tiling_status, cond, idx_in_Mask):
        job = SHJob()
        mode = [tiling_status, SplitMode.REMAIN]
        k = int(kp.remap_cell.head_dim * kp.remap_cell.heads[1])
        offset = (kp.remap_cell.loop_times_list[1] - 2) // 2 * 2
        #ldk+mm1
        self.gen_matmul1(job, kp, loc_map, mode, k, 0)
        # #ldmask+addmask
        self.load_noc_mask(job, loc_map, cond, idx_in_Mask, kp, offset + 3, SplitMode.REMAIN)

        job._fn(kp.add_mask(mode, [loc_map['add_noc_S_cur_2'], loc_map['mask'], loc_map['masked_S_cur']], [], [14]))

        #rdm+max
        job._fn(kp.reduce(mode, [loc_map['S_next'], loc_map['first_m_tmp']], [], [], type='max'))  # 4 2
        job._fn(kp.max(mode, [loc_map['odd_m_i_old'], loc_map['first_m_tmp'], loc_map['odd_m_new']], [], []))  # 3 2 1
        job._fn(kp.sub_exp(mode, [loc_map['S_next'], loc_map['odd_m_new'], loc_map['odd_P_next']], [], [9]))  # 4 1 # 6
        job._fn(kp.sub_exp(mode, [loc_map['odd_m_i_old'], loc_map['odd_m_new'], loc_map['scale_o']], [], [], True))  # 3 1 2
        job._fn(kp.reduce(mode, [loc_map['odd_P_next'], loc_map['odd_l_tmp']], [], [10], type='sum'))  # 6 2
        job._fn(kp.mul_add(tiling_status, [loc_map['scale_o'], loc_map['odd_l_old'], loc_map['odd_l_tmp'], loc_map['odd_l_i']], [], []))  # 2 4 2 1

        job._fn(kp.add_mul(tiling_status, [loc_map['odd_O_tmp'], loc_map['odd_O_old'], loc_map['scale_o'], loc_map['odd_O_i']], [14], [],
                           False))  # 5 1 2 3
        #v2t
        job._fn(kp.vector2tensor(mode, [loc_map['even_P_next'], loc_map['tensor_i']], [13], [14]))  # 6 7

        #ldv+mm2
        self.gen_matmul2(job, kp, loc_map, mode, k, offset + 3)  #07->5s
        job._job(self.common_remain(True, kp, loc_map, tiling_status))
        return job

    def epilogue_no_remain(self, kp, loc_map, tiling_status, cond, idx_in_Mask):
        job = SHJob()
        offset = (kp.remap_cell.loop_times_list[1] - 2) // 2 * 2
        mode = [tiling_status, SplitMode.NORMAL]
        k = int(kp.remap_cell.head_dim * kp.remap_cell.heads[1])
        #v2t
        job._fn(kp.vector2tensor(mode, [loc_map['even_P_next'], loc_map['tensor_i']], [13, 9, 10], [6, 14]))
        #ldv+mm2
        self.gen_matmul2(job, kp, loc_map, mode, k, offset + 1)  #07->5

        with job._if(kp.remap_cell.loop_times_list[1] % 2 == 1):
            self.gen_matmul1(job, kp, loc_map, mode, k, 0)
            #ldmask+addmask
            job.scalar_set([6])
            self.load_noc_mask(job, loc_map, cond, idx_in_Mask, kp, offset + 2, SplitMode.NORMAL)
            job._fn(kp.add_mask(mode, [loc_map['add_noc_S_cur_2'], loc_map['mask'], loc_map['masked_S_cur']], [], [14]))
            # #rdm+max
            job._fn(kp.reduce(mode, [loc_map['S_next'], loc_map['first_m_tmp']], [], [], type='max'))  # 4 2
            job._fn(kp.max(mode, [loc_map['even_m_i_old'], loc_map['first_m_tmp'], loc_map['even_m_new']], [], []))  # 1 2 3
            job._fn(kp.sub_exp(mode, [loc_map['even_m_i_old'], loc_map['even_m_new'], loc_map['even_scale_o']], [], [9], True))  #1  3  7
            job._fn(kp.sub_exp(mode, [loc_map['S_next'], loc_map['even_m_new'], loc_map['even_P_next']], [], []))  # 4 3 6
            job._fn(kp.reduce(mode, [loc_map['even_P_next'], loc_map['even_l_tmp']], [], [10], type='sum'))  # 6 2

            job._fn(kp.mul_add(tiling_status, [loc_map['even_scale_o'], loc_map['even_l_old'], loc_map['even_l_tmp'], loc_map['even_l_i']], [],
                               []))  # 4 1 2 7
            job._fn(
                kp.add_mul(tiling_status, [loc_map['even_O_tmp'], loc_map['even_O_old'], loc_map['even_scale_o'], loc_map['even_O_i']], [14], [],
                           False))  # 5 6 7 2

            #v2t
            job._fn(kp.vector2tensor(mode, [loc_map['even_P_next'], loc_map['tensor_i']], [13], [14]))
            #ldv+mm2
            self.gen_matmul2(job, kp, loc_map, mode, k, offset + 2)  #07->5

            job._job(self.common_remain(False, kp, loc_map, tiling_status))

        with job._else():
            job.scalar_wait(False, [9])
            job.scalar_wait(False, [10])
            job._job(self.common_remain(True, kp, loc_map, tiling_status))
        return job

    def common_remain(self, flag, kp, loc_map, tiling_status):
        job = SHJob()
        if flag == True:
            job._fn(kp.add_res(tiling_status, [loc_map['even_O_tmp'], loc_map['even_O_old'], loc_map['even_O_i']], [], [0], False))  # 5
            job._fn(kp.div(tiling_status, [loc_map['even_O_i'], loc_map['odd_l_i'], 0], [9], [], False))
            job._fn(kp.vector2tensor_res(tiling_status, [0, loc_map['tensor_i']], [10], [9], False))
            last_k = self.gen_last_k(kp.remap_cell)
            job._fn(kp.store(tiling_status, [loc_map['tensor_i']], [14], [10], k=last_k))
            job.scalar_wait(False, [14])
        else:
            job._fn(kp.add_res(tiling_status, [loc_map['odd_O_tmp'], loc_map['odd_O_old'], loc_map['odd_O_i']], [], [0], False))  # 5
            job._fn(kp.div(tiling_status, [loc_map['odd_O_i'], loc_map['even_l_i'], 0], [9], [], False))
            job._fn(kp.vector2tensor_res(tiling_status, [0, loc_map['tensor_i']], [10], [9], False))
            last_k = self.gen_last_k(kp.remap_cell)
            job._fn(kp.store(tiling_status, [loc_map['tensor_i']], [14], [10], k=last_k))
            job.scalar_wait(False, [14])

        return job

    #even
    def forward_no_pipeline_even(self, kp, loc_map, tiling_status, q_loop, Mask_tile_stride):
        job = SHJob()
        mode = [tiling_status, SplitMode.NORMAL]
        # load q
        job._fn(kp.load_q(tiling_status, [loc_map['Q_addr']], [0], [], kp.remap_cell.head_dim * kp.remap_cell.heads[0]))
        k = int(kp.remap_cell.head_dim * kp.remap_cell.heads[1])
        #----------0--------------------------
        self.gen_matmul1(job, kp, loc_map, mode, k)
        # load mask
        lid = Var('lid', dtype=SHType.int32)
        cond = lid == q_loop * kp.remap_cell.normal_vars[0] // Mask_tile_stride
        idx_in_Mask = q_loop * kp.remap_cell.normal_vars[0] % Mask_tile_stride
        # set ring tile_num
        tile_num = self.attrs['tile_num']
        code = ""
        code += f"int maskIdxId = {q_loop * kp.remap_cell.normal_vars[0] // Mask_tile_stride};\n"
        code += f"int tile_num = {tile_num};\n"
        code += "SET_ADDR_ID(14, ring_map[(maskIdxId)%tile_num]);"
        job._fn(code)

        job.scalar_set([6])
        self.load_noc_mask(job, loc_map, cond, idx_in_Mask, kp, 0, SplitMode.NORMAL)

        #add mask
        job._fn(kp.add_noc_mask(mode, [loc_map['add_noc_S_cur_2'], loc_map['mask'], loc_map['masked_S_cur']], [[6], [14], [], []], 1))
        #reduce
        job._fn(kp.reduce(mode, [loc_map['masked_S_cur'], loc_map['first_m_i']], [], [], type='max'))
        job._fn(kp.sub_exp(mode, [loc_map['masked_S_cur'], loc_map['first_m_i'], loc_map['first_P_cur']], [9], []))  # pur_0
        job._fn(kp.vector2tensor(mode, [loc_map['first_P_cur'], loc_map['tensor_i']], [10], [9]))
        job._fn(kp.reduce(mode, [loc_map['first_P_cur'], loc_map['first_l_i']], [0], [10], type='sum'))

        #----------1--------------------------
        mode = [tiling_status, SplitMode.REMAIN]
        self.gen_matmul1(job, kp, loc_map, mode, k, 0)

        self.load_noc_mask(job, loc_map, cond, idx_in_Mask, kp, 1, SplitMode.REMAIN)
        # add mask
        job._fn(kp.add_mask(mode, [loc_map['add_noc_S_cur_2'], loc_map['mask'], loc_map['masked_S_cur']], [], [14]))

        # ugm -> rdm + m
        job._fn(kp.reduce(mode, [loc_map['S_next'], loc_map['first_m_tmp']], [], [], type='max'))
        job._fn(kp.max(mode, [loc_map['first_m_i_old'], loc_map['first_m_tmp'], loc_map['first_m_i_new']], [], []))
        job._fn(kp.sub_exp(mode, [loc_map['S_next'], loc_map['first_m_i_new'], loc_map['first_P_next']], [], []))  #p_cur_1
        job._fn(kp.reduce(mode, [loc_map['first_P_next'], loc_map['first_l_tmp']], [13], [], type='sum'))
        #load V
        self.gen_matmul2(job, kp, loc_map, [tiling_status, SplitMode.NORMAL], k)
        # # sub_exp
        job._fn(kp.sub_exp(mode, [loc_map['first_m_i_old'], loc_map['first_m_i_new'], loc_map['scale_o']], [], [], True))

        job._fn(kp.mul_add(tiling_status, [loc_map['scale_o'], loc_map['first_l_old'], loc_map['first_l_tmp'], loc_map['second_l_i']], [], []))
        job._fn(kp.mul(tiling_status, [loc_map['even_O_tmp'], loc_map['scale_o'], loc_map['first_O_i']], [14], [0], False))  # 5 2 2

        job._fn(kp.vector2tensor(mode, [loc_map['even_P_next'], loc_map['tensor_i']], [13], [14]))  #p_cur1

        self.gen_matmul2(job, kp, loc_map, mode, k, 1)

        job._job(self.common_remain(True, kp, loc_map, tiling_status))

        with job._if(cond):
            job.set_inter_barrier_semaphore(12, 1)
        return job

    #odd
    def forward_no_pipeline_odd(self, kp, loc_map, tiling_status_Y, q_loop, Mask_tile_stride):
        job = SHJob()
        tiling_status = SplitMode.NORMAL
        mode = [tiling_status, tiling_status_Y]
        # load q
        job._fn(kp.load_q(tiling_status, [loc_map['Q_addr']], [0], [], kp.remap_cell.head_dim * kp.remap_cell.heads[0]))
        k = int(kp.remap_cell.head_dim * kp.remap_cell.heads[1])
        #----------0--------------------------
        self.gen_matmul1(job, kp, loc_map, mode, k)

        # load mask
        lid = Var('lid', dtype=SHType.int32)
        cond = lid == q_loop * kp.remap_cell.normal_vars[0] // Mask_tile_stride
        idx_in_Mask = q_loop * kp.remap_cell.normal_vars[0] % Mask_tile_stride
        # set ring tile_num
        tile_num = self.attrs['tile_num']
        code = ""
        code += f"int maskIdxId = {q_loop * kp.remap_cell.normal_vars[0] // Mask_tile_stride};\n"
        code += f"int tile_num = {tile_num};\n"
        code += "SET_ADDR_ID(14, ring_map[(maskIdxId)%tile_num]);"
        job._fn(code)

        job.scalar_set([6])
        self.load_noc_mask(job, loc_map, cond, idx_in_Mask, kp, 0, mode[1])

        #add mask
        job._fn(kp.add_mask(mode, [loc_map['add_noc_S_cur_2'], loc_map['mask'], loc_map['masked_S_cur']], [], [14]))
        #reduce
        job._fn(kp.reduce(mode, [loc_map['masked_S_cur'], loc_map['first_m_i']], [], [], type='max'))
        job._fn(kp.sub_exp(mode, [loc_map['masked_S_cur'], loc_map['first_m_i'], loc_map['first_P_cur']], [9], []))  # pur_0
        job._fn(kp.vector2tensor(mode, [loc_map['first_P_cur'], loc_map['tensor_i']], [10], [9]))
        job._fn(kp.reduce(mode, [loc_map['first_P_cur'], loc_map['first_l_i']], [13], [10], type='sum'))

        # #load V
        self.gen_matmul2(job, kp, loc_map, mode, k)

        job._fn(kp.div(tiling_status, [loc_map['even_O_tmp'], loc_map['first_l_i'], 0], [9], [0], False))
        job._fn(kp.vector2tensor_res(tiling_status, [0, loc_map['tensor_i']], [10], [9], False))
        last_k = self.gen_last_k(kp.remap_cell)
        job._fn(kp.store(tiling_status, [loc_map['tensor_i']], [14], [10], k=last_k))
        job.scalar_wait(False, [14])
        with job._if(cond):
            job.set_inter_barrier_semaphore(12, 1)
        return job

    def forward(self, remap_cell, loc_map, batch = 1):
        ...


class MaskFAScheduler(FAScheduler):

    def __init__(self, tensor_in_list, tensor_out_list, attrs) -> None:
        super().__init__(tensor_in_list, tensor_out_list, attrs)

    def forward(self, remap_cell, loc_map, batch = 1):
        job = SHJob()
        loc_map = loc_map.__dict__
        attention_type, _ = self.gen_type(remap_cell)
        algorithm = Algorithm.Flash_Attention
        kp = KernelProxy(self.i_list, self.o_list, remap_cell, attention_type, algorithm, page_enable=False, layout_kind=True)
        job.set_addr_generator(remap_cell.addr_gens[0])  # q
        job.set_addr_generator(remap_cell.addr_gens[-1])  # mask
        job._fn(kp.load_lut(None, loc_map, [], []))
        i = Var('i', dtype=SHType.int32)
        q_loop = Var('q_loop', dtype=SHType.int32)
        job.set_scalar_addr_id(9)
        tile_num = self.attrs['tile_num']
        Mask_tile_stride = (remap_cell.var_list[0] // 16 + tile_num - 1) // tile_num * 16
        lid = Var('lid', dtype=SHType.int32)

        for b in range(batch):
            with job._for(q_loop, 0, q_loop < kp.remap_cell.loop_times_list[0], 1):
                job.set_addr_generator(remap_cell.addr_gens[1])  #k
                job.set_addr_generator(remap_cell.addr_gens[2])  #v
                with job._if(kp.remap_cell.var_list[1] >= 1024):
                    job._job(self.prelogue_forward(kp, loc_map, SplitMode.NORMAL, q_loop, Mask_tile_stride))
                with job._else():
                    with job._if(kp.remap_cell.var_list[1] > 512):
                        job._job(self.forward_no_pipeline_even(kp, loc_map, SplitMode.NORMAL, q_loop, Mask_tile_stride))
                    with job._else():
                        with job._if(kp.remap_cell.var_list[1] == 512):
                            job._job(self.forward_no_pipeline_odd(kp, loc_map, SplitMode.NORMAL, q_loop, Mask_tile_stride))
                        with job._else():
                            job._job(self.forward_no_pipeline_odd(kp, loc_map, SplitMode.REMAIN, q_loop, Mask_tile_stride))

        return job


class GQAAllRoundFlashScheduler(GQARoundFlashScheduler):

    def __init__(self, tensor_in_list, tensor_out_list, attrs, k_idx, v_idx) -> None:
        super().__init__(tensor_in_list, tensor_out_list, attrs, k_idx, v_idx)

    def prologue_forward(self, kp, loc_map, tiling_status):
        job = SHJob()
        bp = BarrierPool(14, 14)
        mode = [tiling_status, SplitMode.NORMAL]
        job._fn(kp.load_q(tiling_status, [loc_map['Q_addr']], bp.set_barriers('none'), [], self.gen_dim(kp.remap_cell, 0, True)))

        job.scalar_wait(False, bp.wait_barriers(['none']))
        job.set_scalar_addr_id(14)
        job.scalar_set_inter_barrier(bp.set_barriers('ld_q_0', 1, True))
        job.scalar_set(bp.set_barriers('ld_q_0'))

        for r in range(self.round_times[0]):
            job._fn(
                kp.noc_q(tiling_status, bp.set_barriers(f'noc_q_{r}'), bp.wait_barriers([f'ld_q_{r}']), bp.set_barriers(f'noc_q_{r}', 1, True),
                         bp.wait_barriers([f'ld_q_{r}'], True), 13, r))

            job.scalar_wait(False, bp.wait_barriers([f'noc_q_{r}']))
            job.scalar_wait(True, bp.wait_barriers([f'noc_q_{r}'], True))
            job.scalar_set(bp.set_barriers(f'ld_q_{r + 1}'))
            job.scalar_set_inter_barrier(bp.set_barriers(f'ld_q_{r + 1}', 1, True))

        job._fn(
            kp.mv_feature(tiling_status, [loc_map['dlt_q_i']], [
                bp.set_barriers('dlt_q'),
                bp.wait_barriers([f'ld_q_{self.round_times[0]}']), [],
                bp.wait_barriers([f'ld_q_{self.round_times[0]}'], True)
            ], 0))
        job._fn(kp.load_kv_idx(SplitMode.NORMAL, [], bp.set_barriers('ld_k_idx'), 4, self.k_idx, 0))
        job._fn(
            kp.load_k(SplitMode.NORMAL, [loc_map['K_addr']], bp.set_barriers('ld_k'), bp.wait_barriers(['ld_k_idx', 'dlt_q']),
                      self.gen_dim(kp.remap_cell, 1, True)))

        job._fn(
            kp.l2_auto_matmul1(
                mode, [loc_map['Q_addr'], loc_map['weight_mm_1'][0], loc_map['ofeature_mm_1'][0]],
                [bp.set_barriers('add_score_0'),
                 bp.wait_barriers(['ld_k']), bp.set_barriers('add_score_0', 1, True), []],
                k=self.gen_dim(kp.remap_cell, 1, True)))
        job._fn(kp.load_mask(mode, [loc_map['mask']], bp.set_barriers('ld_mask_0'), []))
        for r in range(self.round_times[1]):
            job._fn(
                kp.noc_k(SplitMode.NORMAL, [loc_map['noc_k_i'][r], loc_map['noc_k_o'][r]], [
                    bp.set_barriers(f'noc_k_{r}'),
                    bp.wait_barriers([f'add_score_{r}']),
                    bp.set_barriers(f'noc_k_{r}', 1, True),
                    bp.wait_barriers([f'add_score_{r}'], True)
                ], 8, 0))

            job._fn(
                kp.l2_auto_matmul1(mode, [loc_map['Q_addr'], loc_map['weight_mm_1'][r + 1], loc_map['ofeature_mm_1'][r + 1]],
                                   [bp.set_barriers(f'mm1_{r}'),
                                    bp.wait_barriers([f'noc_k_{r}']), [],
                                    bp.wait_barriers([f'noc_k_{r}'], True)], self.gen_dim(kp.remap_cell, 1, True), r + 1))

            job._fn(
                kp.add_score(
                    mode,
                    [loc_map['add_a'][r], loc_map['add_b'][r], loc_map['add_c'][r]],
                    [bp.set_barriers(f'add_score_{r+1}'),
                     bp.wait_barriers([f'mm1_{r}']),
                     bp.set_barriers(f'add_score_{r+1}', 1, True), []],
                ))
        job.scalar_wait(True, bp.wait_barriers([f'add_score_{self.round_times[1]}'], True))
        job._fn(
            kp.add_mask(mode, [loc_map['mask_add_a'], loc_map['mask_add_b'], loc_map['mask_add_o']], bp.set_barriers('add_mask0'),
                        bp.wait_barriers(['ld_mask_0', f'add_score_{self.round_times[1]}'])))

        job._fn(kp.reduce(mode, [loc_map['first_rdm_i'], loc_map['first_rdm_o']], [], [], type='max'))
        job._fn(kp.sub_exp(mode, [loc_map['mask_add_o'], loc_map['first_rdm_o'], loc_map['first_P_cur']], bp.set_barriers('subexp_0'), []))
        job._fn(kp.vector2tensor(mode, [loc_map['first_P_cur'], loc_map['tensor_i']], bp.set_barriers('v2t_0'), bp.wait_barriers(['subexp_0'])))
        job._fn(kp.reduce(mode, [loc_map['first_P_cur'], loc_map['first_l_i']], bp.set_barriers('rds_0'), bp.wait_barriers(['v2t_0']), type='sum'))
        job._fn(kp.load_kv_idx(SplitMode.NORMAL, [], bp.set_barriers('ld_k_idx1'), 4, self.k_idx, 1))
        job._fn(
            kp.load_k(SplitMode.NORMAL, [loc_map['K_addr']], bp.set_barriers('ld_k1'), bp.wait_barriers(['ld_k_idx1']),
                      self.gen_dim(kp.remap_cell, 1, True)))
        job._fn(
            kp.l2_auto_matmul1(mode, [loc_map['Q_addr'], loc_map['weight_mm_1'][0], loc_map['ofeature_mm_1'][0]],
                               [bp.set_barriers('add_score_10'),
                                bp.wait_barriers(['ld_k1', 'rds_0']),
                                bp.set_barriers('add_score_10', 1, True), []],
                               k=self.gen_dim(kp.remap_cell, 1, True)))
        job._fn(kp.load_mask(mode, [loc_map['mask']], bp.set_barriers('ld_mask_1'), bp.wait_barriers(['add_mask0'])))
        for r in range(self.round_times[1]):
            job._fn(
                kp.noc_k(SplitMode.NORMAL, [loc_map['noc_k_i'][r], loc_map['noc_k_o'][r]], [
                    bp.set_barriers(f'noc_k_1{r}'),
                    bp.wait_barriers([f'add_score_1{r}']),
                    bp.set_barriers(f'noc_k_1{r}', 1, True),
                    bp.wait_barriers([f'add_score_1{r}'], True)
                ], 8, 0))

            job._fn(
                kp.l2_auto_matmul1(mode, [loc_map['Q_addr'], loc_map['weight_mm_1'][r + 1], loc_map['ofeature_mm_1'][r + 1]],
                                   [bp.set_barriers(f'mm1_1{r}'),
                                    bp.wait_barriers([f'noc_k_1{r}']), [],
                                    bp.wait_barriers([f'noc_k_1{r}'], True)], self.gen_dim(kp.remap_cell, 1, True), r + 1))

            job._fn(
                kp.add_score(
                    mode,
                    [loc_map['add_a'][r], loc_map['add_b'][r], loc_map['add_c'][r]],
                    [bp.set_barriers(f'add_score_1{r+1}'),
                     bp.wait_barriers([f'mm1_1{r}']),
                     bp.set_barriers(f'add_score_1{r+1}', 1, True), []],
                ))
        job.scalar_wait(True, bp.wait_barriers([f'add_score_1{self.round_times[1]}'], True))
        job._fn(
            kp.add_mask(mode, [loc_map['mask_add_a'], loc_map['mask_add_b'], loc_map['mask_add_o']], [],
                        bp.wait_barriers(['ld_mask_1', f'add_score_1{self.round_times[1]}'])))
        job._fn(kp.reduce(mode, [loc_map['mask_add_o'], loc_map['even_m_new']], [], [], type='max'))
        job._fn(kp.max(mode, [loc_map['even_max_a'], loc_map['even_max_b'], loc_map['even_max_o']], [], []))
        job._fn(kp.sub_exp(mode, [loc_map['mask_add_o'], loc_map['even_m_i'], loc_map['P_next']], [], []))
        job._fn(kp.reduce(mode, [loc_map['P_next'], loc_map['first_l_tmp']], bp.set_barriers('rds_1'), [], type='sum'))
        job._fn(kp.load_kv_idx(SplitMode.NORMAL, [], bp.set_barriers('ld_v_idx'), 5, self.v_idx, 0))
        job._fn(
            kp.load_v(SplitMode.NORMAL, [loc_map['V_addr']], bp.set_barriers('ld_v'), bp.wait_barriers(['ld_v_idx', 'rds_1']),
                      self.gen_dim(kp.remap_cell, 2, True)))
        job._fn(
            kp.l2_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['weight_mm_2'][0], loc_map['mm2_o']],
                               [bp.set_barriers('mm2_0'), bp.wait_barriers(['ld_v']),
                                bp.set_barriers('mm2_0', 1, True), []],
                               n=self.gen_dim(kp.remap_cell, 2, True)))
        for r in range(self.round_times[2]):
            job._fn(
                kp.noc_v(SplitMode.NORMAL, [loc_map['noc_v_i'][r], loc_map['noc_v_o'][r]], [
                    bp.set_barriers(f'noc_v_{r}'),
                    bp.wait_barriers([f'mm2_{r}']),
                    bp.set_barriers(f'noc_v_{r}', 1, True),
                    bp.wait_barriers([f'mm2_{r}'], True)
                ], 8, 0))

            job._fn(
                kp.l2_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['weight_mm_2'][r + 1], loc_map['mm2_o']], [
                    bp.set_barriers(f'mm2_{r + 1}'),
                    bp.wait_barriers([f'noc_v_{r}']),
                    bp.set_barriers(f'mm2_{r+1}', 1, True),
                    bp.wait_barriers([f'noc_v_{r}'], True)
                ], self.gen_dim(kp.remap_cell, 2, True), r + 1))
        job._fn(
            kp.tensor2vector(tiling_status, [loc_map['mm2_o'], loc_map['O_tmp']], [
                bp.set_barriers('t2v0'),
                bp.wait_barriers([f'mm2_{self.round_times[2]}']), [],
                bp.wait_barriers([f'mm2_{self.round_times[2]}'], True)
            ],
                             k=self.gen_dim(kp.remap_cell, 2)))
        job._fn(kp.sub_exp(mode, [loc_map['even_max_a'], loc_map['even_max_o'], loc_map['scale_o']], [], bp.wait_barriers(['t2v0']), True))
        job._fn(kp.mul_add(tiling_status, [loc_map['scale_o'], loc_map['even_l_old'], loc_map['even_l_tmp'], loc_map['even_l_i']], [], []))
        job._fn(kp.mul(tiling_status, [loc_map['O_tmp'], loc_map['scale_o'], loc_map['even_O_i']], [14], [], True))
        job._job(self.pipeline(kp, loc_map, tiling_status, bp))
        return job

    def common_remain(self, flag, kp, bp, loc_map, tiling_status):
        job = SHJob()
        if flag == False:
            job._fn(kp.add_res(tiling_status, [loc_map['O_tmp'], loc_map['even_O_old'], loc_map['even_O_i']], [], bp.wait_barriers(['t2v6']), True))
            job._fn(kp.div(tiling_status, [loc_map['even_O_i'], loc_map['odd_l_i'], 0x20000], bp.set_barriers('div'), [], True))
            job._fn(kp.vector2tensor_res(tiling_status, [0x20000, 0], bp.set_barriers('v2t_8'), bp.wait_barriers(['div']), True))
        else:
            job._fn(kp.add_res(tiling_status, [loc_map['O_tmp'], loc_map['odd_O_old'], loc_map['odd_O_i']], [], bp.wait_barriers(['t2v6']), True))
            job._fn(kp.div(tiling_status, [loc_map['odd_O_i'], loc_map['even_l_i'], 0x20000], bp.set_barriers('div'), [], True))
            job._fn(kp.vector2tensor_res(tiling_status, [0x20000, 0], bp.set_barriers('v2t_8'), bp.wait_barriers(['div']), True))

        job.scalar_wait(False, bp.wait_barriers(['v2t_8']))
        job.set_scalar_addr_id(14)
        job.scalar_set_inter_barrier(bp.set_barriers('sync_0', 1, True))
        job.scalar_set(bp.set_barriers('sync_0'))
        for r in range(self.round_times[0]):
            job._fn(
                kp.noc_q(tiling_status,
                         bp.set_barriers(f'noc_attn_{r}'),
                         bp.wait_barriers([f'sync_{r}']),
                         bp.set_barriers(f'noc_attn_{r}', 1, True),
                         bp.wait_barriers([f'sync_{r}'], True),
                         13,
                         r,
                         last=True))

            job.scalar_wait(False, bp.wait_barriers([f'noc_attn_{r}']))
            job.scalar_wait(True, bp.wait_barriers([f'noc_attn_{r}'], True))
            job.scalar_set(bp.set_barriers(f'sync_{r+1}'))
            job.scalar_set_inter_barrier(bp.set_barriers(f'sync_{r+1}', 1, True))

        job.scalar_wait(True, bp.wait_barriers([f'sync_{self.round_times[0]}'], True))
        job.scalar_wait(False, bp.wait_barriers([f'sync_{self.round_times[0]}']))
        job.scalar_set(bp.set_barriers('force'))

        last_k = self.gen_last_k(kp.remap_cell)
        job._fn(kp.store_noc(tiling_status, [0], [14], bp.wait_barriers(['force']), k=last_k))
        job.scalar_wait(False, [14])
        return job

    def forward(self, remap_cell, loc_map, batch = 1):
        job = SHJob()
        loc_map = loc_map.__dict__['l2_attr']['l2_alloc']
        attention_type, round_times = self.gen_type(remap_cell)
        algorithm = Algorithm.Flash_Attention
        kp = KernelProxy(self.i_list, self.o_list, remap_cell, attention_type, algorithm, True)
        job._fn(kp.load_lut(None, loc_map, [], []))
        job.set_addr_generator(remap_cell.addr_gens[0])
        job.set_addr_generator(remap_cell.addr_gens[3])
        job.set_addr_generator(remap_cell.addr_gens[-1])
        self.round_times = round_times
        q_loop = Var('q_loop', dtype=SHType.int32)
        job.set_scalar_addr_id(9)
        job._group_init(self.round_times[1] + 1)
        job._re_group(self.round_times[0] + 1)
        with job._for(q_loop, 0, q_loop < kp.remap_cell.loop_times_list[0], 1):
            job._job(self.prologue_forward(kp, loc_map, SplitMode.NORMAL))
        with job._if(kp.remap_cell.remain_vars[0] != 0):
            job._job(self.prologue_forward(kp, loc_map, SplitMode.REMAIN))
        return job


class MLFAScheduler(FAScheduler):
    def __init__(self, tensor_in_list, tensor_out_list, attrs) -> None:
        super().__init__(tensor_in_list, tensor_out_list, attrs)

  
    def mm1_op(self, idx, kp, job, mode, bp, offset, loc_map):
        lid = Var('lid', dtype=SHType.int32)
        inter_id = 7 if idx == 5 else 9
        k = kp.remap_cell.head_dim[0] if idx == 5 else kp.remap_cell.head_dim[1]
        feature = loc_map['nope_Q'] if idx == 5 else loc_map['rope_Q']
        weight =  loc_map['nope_K'] if idx == 5 else loc_map['rope_K']
        res_mm1 = loc_map['nope_mm1'] if idx == 5 else loc_map['rope_mm1']
        with job._if(lid == 0):
            prefill_kv_idx_addr = self.i_list[idx].addr
            job._fn(kp.load_kv_idx(mode[1], [], bp.set_barriers('ld_k_idx'), idx, prefill_kv_idx_addr, offset))
            job._fn(kp.load_k(mode[1], [weight], bp.set_barriers('ld_k'), bp.wait_barriers(['ld_k_idx']), k))
            #noc
            job._fn(kp.noc_k(mode[1], [weight], [bp.set_barriers('noc_k'), bp.wait_barriers(['ld_k']), 
                                            bp.set_barriers('noc_k', 1, True), [inter_id]], 6, 0, k))
            #mm1
            job._fn(kp.l2_auto_matmul1(mode, [feature, weight, res_mm1],
                                       [[14], bp.wait_barriers(['noc_k']),[], []], k, use_lut=False))
        with job._else():
            job.set_scalar_addr_id(5)
            job.scalar_set_inter_barrier([inter_id])
            #mm1
            job._fn(kp.l2_auto_matmul1(mode, [feature, weight, res_mm1],
                            [[14], [], [],  bp.wait_barriers(['noc_k'], True)], k, 0, use_lut=False))
        job.scalar_wait(False, [14])
  
    def prelogue_forward(self, kp, loc_map, tiling_status):
        job = SHJob()
        bp = BarrierPool(14, 14)
        mode = [tiling_status, SplitMode.NORMAL]
        k = kp.remap_cell.head_dim[0]
        #-------------------------0-----------
        #load_q_nope
        job._fn(kp.load_q(tiling_status, [loc_map['nope_Q']], bp.set_barriers('nope_Q'), [], k))
        job.scalar_wait(False, bp.wait_barriers(['nope_Q']))
        #mm1_nope
        self.mm1_op(5, kp, job, mode, bp, 0, loc_map)
        #load_q_rope
        job._fn(kp.load_q(tiling_status, [loc_map['rope_Q']], bp.set_barriers('rope_Q'), [], kp.remap_cell.head_dim[1], idx=1))
        job.scalar_wait(False,  bp.wait_barriers(['rope_Q']))
        #mm1_rope
        self.mm1_op(6, kp, job, mode, bp, 0, loc_map)
        #add_muls
        job._fn(kp.add_muls(mode, [loc_map['nope_mm1'], loc_map['rope_mm1'], loc_map['sum_mm1']], [], [], scalar=self.attrs['softmax_scale']))# 3 4 5
        # ld_mask
        job._fn(kp.load_mask(mode, [loc_map['mask']], bp.set_barriers('mask'), [], idx=2))# 6
        #add_mask
        job._fn(kp.add_mask(mode, [loc_map['sum_mm1'], loc_map['mask'], loc_map['mask_S_cur']], [], bp.wait_barriers(['mask'])))# 5 6 3
        #rdm
        job._fn(kp.reduce(mode, [loc_map['mask_S_cur'], loc_map['odd_m_i']], [], [], type='max'))# 3 4
        # subexp
        job._fn(kp.sub_exp(mode, [loc_map['mask_S_cur'], loc_map['odd_m_i'], loc_map['P_cur']], bp.set_barriers('sub_exp'), []))# 3 4 6
        #v2t
        job._fn(kp.vector2tensor(mode, [loc_map['P_cur'], loc_map['tensor_i']], bp.set_barriers('v2t'), bp.wait_barriers(['sub_exp'])))# 6 7
        # #rds
        job._fn(kp.reduce(mode, [loc_map['P_cur'], loc_map['odd_l_i']], [], bp.wait_barriers(['v2t']), type='sum'))# 6 0
    
        job._fn(kp.gen_transpose_v(mode[1], [loc_map['nope_K'], loc_map['transpose_v']], [bp.set_barriers('transpose_v'), []], k=k))#2 3
        job.scalar_wait(False, bp.wait_barriers(['transpose_v']))

        # ------------1---------------
        # mm1_nope
        self.mm1_op(5, kp, job, mode, bp, 1, loc_map)
        # mm1_rope
        self.mm1_op(6, kp, job, mode, bp, 1, loc_map)
        #add_muls
        job._fn(kp.add_muls(mode, [loc_map['nope_mm1'], loc_map['rope_mm1'], loc_map['sum_mm1']], [], [], scalar=self.attrs['softmax_scale']))
        # #ld_mask
        job._fn(kp.load_mask(mode, [loc_map['mask']], bp.set_barriers('mask'), [], idx=2))
        #add_mask
        job._fn(kp.add_mask(mode, [loc_map['sum_mm1'], loc_map['mask'], loc_map['mask_S_cur']], [], bp.wait_barriers(['mask'])))
        #rdm
        job._fn(kp.reduce(mode, [loc_map['mask_S_cur'], loc_map['m_tmp']], [], [], type='max'))
        # max
        job._fn(kp.max(mode, [loc_map['m_tmp'], loc_map['odd_m_i'], loc_map['even_m_i']], [], [])) # 0 4 3
        #sub_exp
        job._fn(kp.sub_exp(mode, [loc_map['mask_S_cur'], loc_map['even_m_i'], loc_map['P_cur']], [], []))
        #rds
        job._fn(kp.reduce(mode, [loc_map['P_cur'], loc_map['l_tmp']], bp.set_barriers('rds'), [], type='sum'))
        # mm2
        job._fn(
            kp.l2_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['transpose_v'], loc_map['O_tmp']],
                               [bp.set_barriers('O_tmp'), bp.wait_barriers(['rds']),
                                [], []],
                               n=k, need_transpose=True))# 7 2 3
        # # sub_exp
        job._fn(kp.sub_exp(mode, [loc_map['odd_m_i'], loc_map['even_m_i'], loc_map['scale_o']], [], bp.wait_barriers(['O_tmp']), True))
        job._fn(kp.mul_add(tiling_status, [loc_map['scale_o'], loc_map['odd_l_i'], loc_map['l_tmp'], loc_map['even_l_i']], [], []))
        job._fn(kp.mul(tiling_status, [loc_map['O_tmp'], loc_map['scale_o'], loc_map['odd_O_i']], [14], [], False))  # 5 2 2

        job._job(self.pipeline(kp, loc_map, tiling_status, bp))
        return job

    def pipeline(self, kp, loc_map, tiling_status, bp):
        job = SHJob()
        j = Var('j', dtype=SHType.int32)
        k = int(kp.remap_cell.head_dim[0])
        mode = [tiling_status, SplitMode.NORMAL]
        with job._for(j, 0, j < (kp.remap_cell.loop_times_list[1] - 2) // 2, 1):
            job._fn(kp.vector2tensor(mode, [loc_map['P_cur'], loc_map['tensor_i']], bp.set_barriers('v2t'), [14]))
            job._fn(kp.gen_transpose_v(mode[1], [loc_map['nope_K'], loc_map['transpose_v']], [bp.set_barriers('transpose_v'), []], k=k))
            job._fn(
            kp.l2_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['transpose_v'], loc_map['O_tmp']],
                               [bp.set_barriers('O_tmp'), bp.wait_barriers(['v2t'] + ['transpose_v']),
                                [], []],
                               n=k, need_transpose=True)) # 2 7 4
            job.scalar_wait(False, bp.wait_barriers(['O_tmp']))
            #nope_mm1
            self.mm1_op(5, kp, job, mode, bp, 2 * (j + 1), loc_map)
    
            # mm1_rope
            self.mm1_op(6, kp, job, mode, bp, 2 * (j + 1), loc_map)

            #add_muls
            job._fn(kp.add_muls(mode, [loc_map['nope_mm1'], loc_map['rope_mm1'], loc_map['sum_mm1']], [], [], scalar=self.attrs['softmax_scale']))
            # #ld_mask
            job._fn(kp.load_mask(mode, [loc_map['mask']], bp.set_barriers('mask'), [], idx=2))
            #add_mask
            job._fn(kp.add_mask(mode, [loc_map['sum_mm1'], loc_map['mask'], loc_map['mask_S_cur']], [], bp.wait_barriers(['mask'])))
            
            #rdm
            job._fn(kp.reduce(mode, [loc_map['mask_S_cur'], loc_map['m_tmp']], [], [], type='max'))
            #max
            job._fn(kp.max(mode, [loc_map['even_m_i'], loc_map['m_tmp'], loc_map['odd_m_i']], [], []))  # 3 2 1
            #sub_exp
            job._fn(kp.sub_exp(mode, [loc_map['even_m_i'], loc_map['odd_m_i'], loc_map['even_scale_o']], [], [], True)) # 4 3 7
           
            job._fn(kp.sub_exp(mode, [loc_map['mask_S_cur'], loc_map['odd_m_i'], loc_map['P_cur']], [], [])) # 3 4 6
            # #rds
            job._fn(kp.reduce(mode, [loc_map['P_cur'], loc_map['l_tmp']], bp.set_barriers('rds_1'), [], type='sum')) #6 7
            job.scalar_wait(False, bp.wait_barriers(['rds_1']))
            # muladd
            job._fn(kp.mul_add(tiling_status, [loc_map['even_scale_o'], loc_map['even_l_i'], loc_map['l_tmp'], loc_map['odd_l_i']], [], []))#7 5 7 0
            job._fn(
            kp.add_mul(tiling_status, [loc_map['O_tmp'], loc_map['odd_O_i'], loc_map['even_scale_o'], loc_map['even_O_i']], bp.set_barriers('add_mul'), [],
                        False))# 3 4 7 5
            job._fn(kp.vector2tensor(mode, [loc_map['P_cur'], loc_map['tensor_i']], bp.set_barriers('v2t'), bp.wait_barriers(['add_mul']))) # 6 7
            job._fn(kp.gen_transpose_v(mode[1], [loc_map['nope_K'], loc_map['transpose_v']], [bp.set_barriers('transpose_v'), []], k=k))# 1 2

            job._fn(kp.l2_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['transpose_v'], loc_map['O_tmp']],
                               [bp.set_barriers('O_tmp'), bp.wait_barriers(['v2t'] + ['transpose_v']),
                                [], []],
                               n=k, need_transpose=True))
            job.scalar_wait(False, bp.wait_barriers(['O_tmp']))
            self.mm1_op(5, kp, job, mode, bp, 2 * (j + 1) + 1, loc_map)
            # mm1_rope
            self.mm1_op(6, kp, job, mode, bp, 2 * (j + 1) + 1, loc_map)
            # add_muls
            job._fn(kp.add_muls(mode, [loc_map['nope_mm1'], loc_map['rope_mm1'], loc_map['sum_mm1']], [], [], scalar=self.attrs['softmax_scale']))
            #ld_mask
            job._fn(kp.load_mask(mode, [loc_map['mask']], bp.set_barriers('mask'), [], idx=2))
            #add_mask
            job._fn(kp.add_mask(mode, [loc_map['sum_mm1'], loc_map['mask'], loc_map['mask_S_cur']], [], bp.wait_barriers(['mask'])))
 
            job._fn(kp.reduce(mode, [loc_map['mask_S_cur'], loc_map['m_tmp']], [], [], type='max'))
            #max
            job._fn(kp.max(mode, [loc_map['odd_m_i'], loc_map['m_tmp'], loc_map['even_m_i']], [], []))
            #sub_exp
            job._fn(kp.sub_exp(mode, [loc_map['mask_S_cur'], loc_map['even_m_i'], loc_map['P_cur']], [], []))
            job._fn(kp.sub_exp(mode, [loc_map['odd_m_i'], loc_map['even_m_i'], loc_map['scale_o']], [], [], True))
            # #rds
            job._fn(kp.reduce(mode, [loc_map['P_cur'], loc_map['l_tmp']], bp.set_barriers('rds'), [], type='sum'))
            #muladd
            job._fn(kp.mul_add(tiling_status, [loc_map['scale_o'], loc_map['odd_l_i'], loc_map['l_tmp'], loc_map['even_l_i']], [], bp.wait_barriers(['rds'])))
            job._fn(
            kp.add_mul(tiling_status, [loc_map['O_tmp'], loc_map['even_O_i'], loc_map['scale_o'], loc_map['odd_O_i']], [14], [],
                        False))
      
        with job._if(kp.remap_cell.remain_vars[1] != 0):
            job._job(self.epilogue_remain(kp, loc_map, tiling_status, bp))
        with job._else():
            job._job(self.epilogue_no_remain(kp, loc_map, tiling_status, bp))

        return job

    def epilogue_remain(self, kp, loc_map, tiling_status, bp):
        job = SHJob()
        offset = (kp.remap_cell.loop_times_list[1] - 2) // 2 * 2
        k = int(kp.remap_cell.head_dim[0])
      
        with job._if(kp.remap_cell.loop_times_list[1] % 2 == 1):
            mode = [tiling_status, SplitMode.NORMAL]
            job._fn(kp.vector2tensor(mode, [loc_map['P_cur'], loc_map['tensor_i']], bp.set_barriers('v2t'), [14]))            
            job._fn(kp.gen_transpose_v(mode[1], [loc_map['nope_K'], loc_map['transpose_v']], [bp.set_barriers('transpose_v'), []], k=k))
            job._fn(
            kp.l2_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['transpose_v'], loc_map['O_tmp']],
                               [bp.set_barriers('O_tmp'), bp.wait_barriers(['v2t'] + ['transpose_v']),
                                [], []],
                               n=k, need_transpose=True))

            job.scalar_wait(False, bp.wait_barriers(['O_tmp']))
            
            self.mm1_op(5, kp, job, mode, bp, offset+2, loc_map)
            # mm1_rope
            self.mm1_op(6, kp, job, mode, bp, offset+2, loc_map)

            #add_muls
            job._fn(kp.add_muls(mode, [loc_map['nope_mm1'], loc_map['rope_mm1'], loc_map['sum_mm1']], [], [], scalar=self.attrs['softmax_scale']))
            #ld_mask
            job._fn(kp.load_mask(mode, [loc_map['mask']], bp.set_barriers('mask'), [], idx=2))
            #add_mask
            job._fn(kp.add_mask(mode, [loc_map['sum_mm1'], loc_map['mask'], loc_map['mask_S_cur']], [], bp.wait_barriers(['mask'])))
            #rdm
            job._fn(kp.reduce(mode, [loc_map['mask_S_cur'], loc_map['m_tmp']], [], [], type='max'))
            #max
            job._fn(kp.max(mode, [loc_map['even_m_i'], loc_map['m_tmp'], loc_map['odd_m_i']], [], []))
            # #sub_exp
            job._fn(kp.sub_exp(mode, [loc_map['even_m_i'], loc_map['odd_m_i'], loc_map['scale_o']], [], [], True))
            job._fn(kp.sub_exp(mode, [loc_map['mask_S_cur'], loc_map['odd_m_i'], loc_map['P_cur']], [], []))
            # #rds
            job._fn(kp.reduce(mode, [loc_map['P_cur'], loc_map['l_tmp']], bp.set_barriers('rds_1'), [], type='sum'))
            job.scalar_wait(False, bp.wait_barriers(['rds_1']))
           
            # #muladd
            job._fn(kp.mul_add(tiling_status, [loc_map['scale_o'], loc_map['even_l_i'], loc_map['l_tmp'], loc_map['odd_l_i']], [], []))
            job._fn(
            kp.add_mul(tiling_status, [loc_map['O_tmp'], loc_map['odd_O_i'], loc_map['scale_o'], loc_map['even_O_i']], [14], [],
                        False))

            job._fn(kp.vector2tensor(mode, [loc_map['P_cur'], loc_map['tensor_i']], bp.set_barriers('v2t'), [14]))
            job._fn(kp.gen_transpose_v(mode[1], [loc_map['nope_K'], loc_map['transpose_v']], [bp.set_barriers('transpose_v'), []], k=k))

            job._fn(kp.l2_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['transpose_v'], loc_map['O_tmp']],
                               [bp.set_barriers('O_tmp'), bp.wait_barriers(['v2t'] + ['transpose_v']),
                                [], []],
                               n=k, need_transpose=True))
            job.scalar_wait(False, bp.wait_barriers(['O_tmp']))
   
            job._job(self.epilogue_odd_remain(kp, loc_map, tiling_status, bp))
        with job._else():
            job._job(self.epilogue_even_remain(kp, loc_map, tiling_status, bp))
        return job
    
    def epilogue_even_remain(self, kp, loc_map, tiling_status, bp):
        job = SHJob()
        offset = (kp.remap_cell.loop_times_list[1] - 2) // 2 * 2
        mode = [tiling_status, SplitMode.NORMAL]
        k = int(kp.remap_cell.head_dim[0])

        job._fn(kp.vector2tensor(mode, [loc_map['P_cur'], loc_map['tensor_i']], bp.set_barriers('v2t'), [14]))
        job._fn(kp.gen_transpose_v(mode[1], [loc_map['nope_K'], loc_map['transpose_v']], [bp.set_barriers('transpose_v'), []], k=k))
        job._fn(
        kp.l2_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['transpose_v'], loc_map['O_tmp']],
                            [bp.set_barriers('O_tmp'), bp.wait_barriers(['v2t'] + ['transpose_v']),
                            [], []],
                            n=k, need_transpose=True))
        job.scalar_wait(False, bp.wait_barriers(['O_tmp']))

    
        mode = [tiling_status, SplitMode.REMAIN]

        self.mm1_op(5, kp, job, mode, bp, offset+2, loc_map)
        # mm1_rope
        self.mm1_op(6, kp, job, mode, bp, offset+2, loc_map)

        # add_muls
        job._fn(kp.add_muls(mode, [loc_map['nope_mm1'], loc_map['rope_mm1'], loc_map['sum_mm1']], [], [], scalar=self.attrs['softmax_scale']))
        # #ld_mask
        job._fn(kp.load_mask(mode, [loc_map['mask']], bp.set_barriers('mask'), [], idx=2))
        # #add_mask
        job._fn(kp.add_mask(mode, [loc_map['sum_mm1'], loc_map['mask'], loc_map['mask_S_cur']], [], bp.wait_barriers(['mask'])))
        # rdm
        job._fn(kp.reduce(mode, [loc_map['mask_S_cur'], loc_map['m_tmp']], [], [], type='max'))
        max
        job._fn(kp.max(mode, [loc_map['even_m_i'], loc_map['m_tmp'], loc_map['odd_m_i']], [], []))
        #sub_exp
        job._fn(kp.sub_exp(mode, [loc_map['even_m_i'], loc_map['odd_m_i'], loc_map['even_scale_o']], [], [], True))
     
        job._fn(kp.sub_exp(mode, [loc_map['mask_S_cur'], loc_map['odd_m_i'], loc_map['P_cur']], [], []))
        #rds
        job._fn(kp.reduce(mode, [loc_map['P_cur'], loc_map['l_tmp']], bp.set_barriers('rds_1'), [], type='sum'))
        #muladd
        job._fn(kp.mul_add(tiling_status, [loc_map['even_scale_o'], loc_map['even_l_i'], loc_map['l_tmp'], loc_map['odd_l_i']], [], bp.wait_barriers(['rds_1'])))

        job._fn(
        kp.add_mul(tiling_status, [loc_map['O_tmp'], loc_map['odd_O_i'], loc_map['even_scale_o'], loc_map['even_O_i']], [14], [],
                    False))

        job._fn(kp.vector2tensor(mode, [loc_map['P_cur'], loc_map['tensor_i']], bp.set_barriers('v2t'), [14]))
        job._fn(kp.gen_transpose_v(mode[1], [loc_map['nope_K'], loc_map['transpose_v']], [bp.set_barriers('transpose_v'), []], k=k))
        job._fn(
        kp.l2_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['transpose_v'], loc_map['O_tmp']],
                            [[14], bp.wait_barriers(['v2t'] + ['transpose_v']),
                            [], []],
                            n=k, need_transpose=True))
      
        job._job(self.common_remain(False, kp, loc_map, tiling_status))
        return job

    def epilogue_odd_remain(self, kp, loc_map, tiling_status, bp):
        job = SHJob()
        mode = [tiling_status, SplitMode.REMAIN]
        k = int(kp.remap_cell.head_dim[0])
        offset = (kp.remap_cell.loop_times_list[1] - 2) // 2 * 2

        self.mm1_op(5, kp, job, mode, bp, offset+3, loc_map)
        # mm1_rope
        self.mm1_op(6, kp, job, mode, bp, offset+3, loc_map)

        #add_muls
        job._fn(kp.add_muls(mode, [loc_map['nope_mm1'], loc_map['rope_mm1'], loc_map['sum_mm1']], [], [], scalar=self.attrs['softmax_scale']))
        # #ld_mask
        job._fn(kp.load_mask(mode, [loc_map['mask']], bp.set_barriers('mask'), [], idx=2))
        #add_mask
        job._fn(kp.add_mask(mode, [loc_map['sum_mm1'], loc_map['mask'], loc_map['mask_S_cur']], [], bp.wait_barriers(['mask'])))
        #rdm
        job._fn(kp.reduce(mode, [loc_map['mask_S_cur'], loc_map['m_tmp']], [], [], type='max'))
        #max
        job._fn(kp.max(mode, [loc_map['odd_m_i'], loc_map['m_tmp'], loc_map['even_m_i']], [], []))
        #sub_exp
        job._fn(kp.sub_exp(mode, [loc_map['odd_m_i'], loc_map['even_m_i'], loc_map['even_scale_o']], [], [], True))
        job._fn(kp.sub_exp(mode, [loc_map['mask_S_cur'], loc_map['even_m_i'], loc_map['P_cur']], [], []))
        #rds
        job._fn(kp.reduce(mode, [loc_map['P_cur'], loc_map['l_tmp']], [], [], type='sum'))
        #muladd
        job._fn(kp.mul_add(tiling_status, [loc_map['even_scale_o'], loc_map['odd_l_i'], loc_map['l_tmp'], loc_map['even_l_i']], [], []))
        job._fn(
        kp.add_mul(tiling_status, [loc_map['O_tmp'], loc_map['even_O_i'], loc_map['even_scale_o'], loc_map['odd_O_i']], [14], [],
                    False))

        job._fn(kp.vector2tensor(mode, [loc_map['P_cur'], loc_map['tensor_i']], bp.set_barriers('v2t'), [14]))
        job._fn(kp.gen_transpose_v(mode[1], [loc_map['nope_K'], loc_map['transpose_v']], [bp.set_barriers('transpose_v'), []], k=k))

        job._fn(kp.l2_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['transpose_v'], loc_map['O_tmp']],
                            [[14], bp.wait_barriers(['v2t'] + ['transpose_v']),
                            [], []],
                            n=k, need_transpose=True))
      
        job._job(self.common_remain(True, kp, loc_map, tiling_status))
        return job

    def epilogue_no_remain(self, kp, loc_map, tiling_status, bp):
        job = SHJob()
        offset = (kp.remap_cell.loop_times_list[1] - 2) // 2 * 2
        mode = [tiling_status, SplitMode.NORMAL]
        k = int(kp.remap_cell.head_dim[0])

        job._fn(kp.vector2tensor(mode, [loc_map['P_cur'], loc_map['tensor_i']], bp.set_barriers('v2t'), [14]))
        job._fn(kp.gen_transpose_v(mode[1], [loc_map['nope_K'], loc_map['transpose_v']], [bp.set_barriers('transpose_v'), []], k=k))

        job._fn(kp.l2_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['transpose_v'], loc_map['O_tmp']],
                            [[14], bp.wait_barriers(['v2t', 'transpose_v']),
                            [], []],
                            n=k, need_transpose=True))
      
        with job._if(kp.remap_cell.loop_times_list[1] % 2 == 1):
            job.scalar_wait(False, [14])
            self.mm1_op(5, kp, job, mode, bp, offset+2, loc_map)
            # mm1_rope
            self.mm1_op(6, kp, job, mode, bp, offset+2, loc_map)

            #add_muls
            job._fn(kp.add_muls(mode, [loc_map['nope_mm1'], loc_map['rope_mm1'], loc_map['sum_mm1']], [], [], scalar=self.attrs['softmax_scale']))
            #ld_mask
            job._fn(kp.load_mask(mode, [loc_map['mask']], bp.set_barriers('mask'), [], idx=2))
            # #add_mask
            job._fn(kp.add_mask(mode, [loc_map['sum_mm1'], loc_map['mask'], loc_map['mask_S_cur']], [], bp.wait_barriers(['mask'])))
            # #rdm
            job._fn(kp.reduce(mode, [loc_map['mask_S_cur'], loc_map['m_tmp']], [], [], type='max'))
            # #max
            job._fn(kp.max(mode, [loc_map['even_m_i'], loc_map['m_tmp'], loc_map['odd_m_i']], [], []))
            # #sub_exp
            job._fn(kp.sub_exp(mode, [loc_map['even_m_i'], loc_map['odd_m_i'], loc_map['even_scale_o']], [], [], True))
            job._fn(kp.sub_exp(mode, [loc_map['mask_S_cur'], loc_map['odd_m_i'], loc_map['P_cur']], [], []))
            #rds
            job._fn(kp.reduce(mode, [loc_map['P_cur'], loc_map['l_tmp']], [], [], type='sum'))
            #muladd
            job._fn(kp.mul_add(tiling_status, [loc_map['even_scale_o'], loc_map['even_l_i'], loc_map['l_tmp'], loc_map['odd_l_i']], [], []))
            job._fn(
            kp.add_mul(tiling_status, [loc_map['O_tmp'], loc_map['odd_O_i'], loc_map['even_scale_o'], loc_map['even_O_i']], [14], [],
                        False))

            job._fn(kp.vector2tensor(mode, [loc_map['P_cur'], loc_map['tensor_i']], bp.set_barriers('v2t'), [14]))
            job._fn(kp.gen_transpose_v(mode[1], [loc_map['nope_K'], loc_map['transpose_v']], [bp.set_barriers('transpose_v'), []], k=k))

            job._fn(kp.l2_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['transpose_v'], loc_map['O_tmp']],
                               [[14], bp.wait_barriers(['v2t'] + ['transpose_v']),
                                [], []],
                               n=k, need_transpose=True))

            job._job(self.common_remain(False, kp, loc_map, tiling_status))
        
        with job._else():
            job._job(self.common_remain(True, kp, loc_map, tiling_status))
    
        return job

    def common_remain(self, flag, kp, loc_map, tiling_status):
        job = SHJob()
        if flag == True:
            job._fn(kp.add_res(tiling_status, [loc_map['O_tmp'], loc_map['odd_O_i'], loc_map['even_O_i']], [], [14], False))  # 5
            job._fn(kp.div(tiling_status, [loc_map['even_O_i'], loc_map['even_l_i'], 0], [9], [], False))
            job._fn(kp.vector2tensor_res(tiling_status, [0, loc_map['tensor_i']], [10], [9], False))
            last_k = kp.remap_cell.head_dim[0]
            job._fn(kp.store(tiling_status, [loc_map['tensor_i']], [14], [10], k=last_k))
            job.scalar_wait(False, [14])
        else:
            job._fn(kp.add_res(tiling_status, [loc_map['O_tmp'], loc_map['even_O_i'], loc_map['odd_O_i']], [], [14], False))  # 5
            job._fn(kp.div(tiling_status, [loc_map['odd_O_i'], loc_map['odd_l_i'], 0], [9], [], False))
            job._fn(kp.vector2tensor_res(tiling_status, [0, loc_map['tensor_i']], [10], [9], False))
            last_k = kp.remap_cell.head_dim[0]
            job._fn(kp.store(tiling_status, [loc_map['tensor_i']], [14], [10], k=last_k))
            job.scalar_wait(False, [14])

        return job


    def forward(self, remap_cell, loc_map):
        job = SHJob()
        loc_map = loc_map.__dict__['l2_attr']['l2_alloc']
        attention_type, _ = self.gen_type(remap_cell)
        algorithm = Algorithm.Flash_Attention
        kp = KernelProxy(self.i_list, self.o_list, remap_cell, attention_type, algorithm, True)
        job.set_addr_generator(remap_cell.addr_gens[0]) #nope_q
        job.set_addr_generator(remap_cell.addr_gens[1]) #rope_q
        job.set_addr_generator(remap_cell.addr_gens[2]) #mask
        job.set_addr_generator(remap_cell.addr_gens[-1])

        q_loop = Var('q_loop', dtype=SHType.int32)
        head_no = Var('head_no', dtype=SHType.int32)
        lid = Var('lid', dtype=SHType.int32)
        with job._if(lid == 0):
            job.set_inter_barrier_semaphore(7, self.attrs['tile_num'] - 1)
            job.set_inter_barrier_semaphore(9, self.attrs['tile_num'] - 1)
        times = self.i_list[0].shape[1] * self.i_list[0].shape[-1] // self.attrs['kv_lora_rank']
        with job._for(head_no, 0, head_no < times, 1):
            
            with job._for(q_loop, 0, q_loop < kp.remap_cell.loop_times_list[0], 1):
                job._job(self.prelogue_forward(kp, loc_map, SplitMode.NORMAL))
            with job._if(kp.remap_cell.remain_vars[0] != 0):
                job._job(self.prelogue_forward(kp, loc_map, SplitMode.REMAIN))
        with job._if(lid == 0):
            job.set_inter_barrier_semaphore(7, 1)
            job.set_inter_barrier_semaphore(9, 1)
        return job


class FANoRoundScheduler(FlashScheduler):

    def __init__(self, tensor_in_list, tensor_out_list, attrs, k_idx=None, v_idx=None) -> None:
        super().__init__(tensor_in_list, tensor_out_list, attrs)
        self.k_idx = k_idx
        self.v_idx = v_idx
        self.is_need_idx = True #if 'no_kv_cache' in self.attrs and self.attrs['no_kv_cache'] == True else False

    def prologue_forward(self, kp:KernelProxy, loc_map, tiling_status):
        job = SHJob()
        bp = BarrierPool(14, 14)
        mode = [tiling_status, SplitMode.NORMAL]
        job._fn(kp.load_q(tiling_status, [loc_map['Q_addr']], [], [], self.gen_dim(kp.remap_cell, 0)))
        # '''-------------------0-------------------'''
        if self.is_need_idx:
            job._fn(kp.load_kv_idx(SplitMode.NORMAL, [], bp.set_barriers('ld_k_idx'), 4, self.k_idx, 0))
        job._fn(
            kp.load_k(SplitMode.NORMAL, [loc_map['K_addr']], bp.set_barriers('ld_k'), bp.wait_barriers(['ld_k_idx']), self.gen_dim(kp.remap_cell, 1, True), need_idx=self.is_need_idx))
        job._fn(
            kp.l2_auto_matmul1(mode, [loc_map['Q_addr'], loc_map['K_addr'], loc_map['ofeature_mm_1']], [bp.set_barriers('mm1_0'), bp.wait_barriers(['ld_k']), [], []], k=self.gen_dim(kp.remap_cell, 1, True)))
        
        job._fn(kp.load_mask(mode, [loc_map['mask']], bp.set_barriers('ld_mask_0'), []))
        job._fn(kp.add_mask(mode, [loc_map['ofeature_mm_1'], loc_map['mask'], loc_map['mask_score']], [], bp.wait_barriers(['mm1_0', 'ld_mask_0'])))
        job._fn(kp.reduce(mode, [loc_map['mask_score'], loc_map['first_m_i']], [], [], type='max'))
        job._fn(kp.sub_exp(mode, [loc_map['mask_score'], loc_map['first_m_i'], loc_map['first_P_cur']], bp.set_barriers('subexp_0'), []))
        job._fn(kp.vector2tensor(mode, [loc_map['first_P_cur'], loc_map['tensor_i']], bp.set_barriers('v2t_0'), bp.wait_barriers(['subexp_0'])))
        job._fn(kp.reduce(mode, [loc_map['first_P_cur'], loc_map['first_l_i']], bp.set_barriers('rds_0', 2), bp.wait_barriers(['v2t_0']), type='sum'))
        
        # '''-------------------1-------------------'''
        if self.is_need_idx:
            job._fn(kp.load_kv_idx(SplitMode.NORMAL, [], bp.set_barriers('ld_k_idx1'), 4, self.k_idx, 1))
        job._fn(
            kp.load_k(SplitMode.NORMAL, [loc_map['K_addr']], bp.set_barriers('ld_k1'), bp.wait_barriers(['ld_k_idx1']), self.gen_dim(kp.remap_cell, 1, True), need_idx=self.is_need_idx))
        job._fn(
            kp.l2_auto_matmul1(mode, [loc_map['Q_addr'], loc_map['K_addr'], loc_map['ofeature_mm_1']], [bp.set_barriers('mm1_1'), bp.wait_barriers(['rds_0', 'ld_k1']), [], []], k=self.gen_dim(kp.remap_cell, 1, True)))
        job._fn(kp.load_mask(mode, [loc_map['mask']], bp.set_barriers('ld_mask_1'), bp.wait_barriers(['rds_0'])))
        job._fn(kp.add_mask(mode, [loc_map['ofeature_mm_1'], loc_map['mask'], loc_map['mask_score']], [], bp.wait_barriers(['mm1_1', 'ld_mask_1'])))

        job._fn(kp.reduce(mode, [loc_map['mask_score'], loc_map['m_tmp']], [], [], type='max'))
        job._fn(kp.max(mode, [loc_map['first_m_i'], loc_map['m_tmp'], loc_map['odd_m_i']], [], []))
        job._fn(kp.sub_exp(mode, [loc_map['mask_score'], loc_map['odd_m_i'], loc_map['P_cur']], [], []))
        job._fn(kp.reduce(mode, [loc_map['P_cur'], loc_map['l_tmp']], [], [], type='sum'))
        if self.is_need_idx:
            job._fn(kp.load_kv_idx(SplitMode.NORMAL, [], bp.set_barriers('ld_v_idx'), 5, self.v_idx, 0))
   
        job._fn(kp.load_v(SplitMode.NORMAL, [loc_map['V_addr']], bp.set_barriers('ld_v'), bp.wait_barriers(['ld_v_idx']), self.gen_dim(kp.remap_cell, 2, True), need_idx=self.is_need_idx))
        job._fn(kp.l2_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['V_addr'], loc_map['mm2_o']], [bp.set_barriers('mm2_0'), bp.wait_barriers(['ld_v']), [], []], n=self.gen_dim(kp.remap_cell, 2, True)))
        job._fn(kp.tensor2vector(tiling_status, [loc_map['mm2_o'], loc_map['O_tmp']], [bp.set_barriers('t2v'), bp.wait_barriers(['mm2_0']), [], []], k=self.gen_dim(kp.remap_cell, 2)))
        job._fn(kp.sub_exp(mode, [loc_map['even_m_i'], loc_map['odd_m_i'], loc_map['scale_o']], [], bp.wait_barriers(['t2v']), True))
        job._fn(kp.mul_add(tiling_status, [loc_map['scale_o'], loc_map['even_l_i'], loc_map['l_tmp'], loc_map['odd_l_i']], [], []))
        job._fn(kp.mul(tiling_status, [loc_map['O_tmp'], loc_map['scale_o'], loc_map['even_O_i']], [14], [], True))

        job._job(self.pipeline(kp, loc_map, tiling_status, bp))
        return job

    def pipeline(self, kp: KernelProxy, loc_map, tiling_status, bp):
        job = SHJob()
        j = Var('j', dtype=SHType.int32)
        mode = [tiling_status, SplitMode.NORMAL]
        with job._for(j, 0, j < (kp.remap_cell.loop_times_list[1] - 2) // 2, 1):
            job._fn(kp.vector2tensor(mode, [loc_map['P_cur'], loc_map['tensor_i']], bp.set_barriers('v2t1'), [14]))
            if self.is_need_idx:
                job._fn(kp.load_kv_idx(SplitMode.NORMAL, [], bp.set_barriers('ld_v_idx1'), 5, self.v_idx, 1 + 2 * j))
            job._fn(kp.load_v(SplitMode.NORMAL, [loc_map['V_addr']], bp.set_barriers('ld_v1'), bp.wait_barriers(['ld_v_idx1', 'v2t1']), self.gen_dim(kp.remap_cell, 2, True), need_idx=self.is_need_idx))
            job._fn(kp.l2_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['V_addr'], loc_map['mm2_o']], [bp.set_barriers('mm2_1'), bp.wait_barriers(['ld_v1']), [], []], n=self.gen_dim(kp.remap_cell, 2, True)))
            job._fn(kp.tensor2vector(tiling_status, [loc_map['mm2_o'], loc_map['O_tmp']], [bp.set_barriers('t2v1'), bp.wait_barriers(['mm2_1']), [], []], k=self.gen_dim(kp.remap_cell, 2)))

            if self.is_need_idx:
                job._fn(kp.load_kv_idx(SplitMode.NORMAL, [], bp.set_barriers('ld_k_idx2'), 4, self.k_idx, 2 + 2 * j))
            job._fn(kp.load_k(SplitMode.NORMAL, [loc_map['K_addr']], bp.set_barriers('ld_k2'), bp.wait_barriers(['ld_k_idx2', 't2v1']), self.gen_dim(kp.remap_cell, 1, True), need_idx=self.is_need_idx))
            job._fn(kp.l2_auto_matmul1(mode, [loc_map['Q_addr'], loc_map['K_addr'], loc_map['ofeature_mm_1']], [bp.set_barriers('mm1_2'), bp.wait_barriers(['ld_k2']), [], []], k=self.gen_dim(kp.remap_cell, 1, True)))
            job._fn(kp.load_mask(mode, [loc_map['mask']], bp.set_barriers('ld_mask_2'), []))
            job._fn(kp.add_mask(mode, [loc_map['ofeature_mm_1'], loc_map['mask'], loc_map['mask_score']], [], bp.wait_barriers(['mm1_2', 'ld_mask_2'])))

            job._fn(kp.reduce(mode, [loc_map['mask_score'], loc_map['m_tmp']], [], [], type='max'))
            job._fn(kp.max(mode, [loc_map['odd_m_i'], loc_map['m_tmp'], loc_map['even_m_i']], [], []))
            job._fn(kp.sub_exp(mode, [loc_map['mask_score'], loc_map['even_m_i'], loc_map['P_cur']], [], []))
            job._fn(kp.reduce(mode, [loc_map['P_cur'], loc_map['l_tmp']], [], [], type='sum'))
            job._fn(kp.sub_exp(mode, [loc_map['odd_m_i'], loc_map['even_m_i'], loc_map['scale_o']], [], [], True))
            job._fn(kp.mul_add(tiling_status, [loc_map['scale_o'], loc_map['odd_l_i'], loc_map['l_tmp'], loc_map['even_l_i']], [], []))
            job._fn(kp.add_mul(tiling_status, [loc_map['O_tmp'], loc_map['even_O_i'], loc_map['scale_o'], loc_map['odd_O_i']], bp.set_barriers('add_mul0'), [], True))
            job._fn(kp.vector2tensor(mode, [loc_map['P_cur'], loc_map['tensor_i']], bp.set_barriers('v2t2'), bp.wait_barriers(['add_mul0'])))

            if self.is_need_idx:
                job._fn(kp.load_kv_idx(SplitMode.NORMAL, [], bp.set_barriers('ld_v_idx2'), 5, self.v_idx, 2 + 2 * j))
            job._fn(kp.load_v(SplitMode.NORMAL, [loc_map['V_addr']], bp.set_barriers('ld_v2'), bp.wait_barriers(['ld_v_idx2']), self.gen_dim(kp.remap_cell, 2, True), need_idx=self.is_need_idx))
            job._fn(kp.l2_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['V_addr'], loc_map['mm2_o']], [bp.set_barriers('mm2_2'), bp.wait_barriers(['ld_v2', 'v2t2']), [], []], n=self.gen_dim(kp.remap_cell, 2, True)))
            job._fn(kp.tensor2vector(tiling_status, [loc_map['mm2_o'], loc_map['O_tmp']], [bp.set_barriers('t2v2'), bp.wait_barriers(['mm2_2']), [], []], k=self.gen_dim(kp.remap_cell, 2)))

            if self.is_need_idx:
                job._fn(kp.load_kv_idx(SplitMode.NORMAL, [], bp.set_barriers('ld_k_idx3'), 4, self.k_idx, 3 + 2 * j))
            job._fn(kp.load_k(SplitMode.NORMAL, [loc_map['K_addr']], bp.set_barriers('ld_k3'), bp.wait_barriers(['ld_k_idx3', 't2v2']), self.gen_dim(kp.remap_cell, 1, True), need_idx=self.is_need_idx))
            job._fn(kp.l2_auto_matmul1(mode, [loc_map['Q_addr'], loc_map['K_addr'], loc_map['ofeature_mm_1']], [bp.set_barriers('mm1_3'), bp.wait_barriers(['ld_k3']), [], []], k=self.gen_dim(kp.remap_cell, 1, True)))
            job._fn(kp.load_mask(mode, [loc_map['mask']], bp.set_barriers('ld_mask_3'), []))
            job._fn(kp.add_mask(mode, [loc_map['ofeature_mm_1'], loc_map['mask'], loc_map['mask_score']], [], bp.wait_barriers(['mm1_3', 'ld_mask_3'])))
            job._fn(kp.reduce(mode, [loc_map['mask_score'], loc_map['m_tmp']], [], [], type='max'))
            job._fn(kp.max(mode, [loc_map['even_m_i'], loc_map['m_tmp'], loc_map['odd_m_i']], [], []))
            job._fn(kp.sub_exp(mode, [loc_map['mask_score'], loc_map['odd_m_i'], loc_map['P_cur']], [], []))
            job._fn(kp.reduce(mode, [loc_map['P_cur'], loc_map['l_tmp']], [], [], type='sum'))
            job._fn(kp.sub_exp(mode, [loc_map['even_m_i'], loc_map['odd_m_i'], loc_map['scale_o']], [], [], True))
            job._fn(kp.mul_add(tiling_status, [loc_map['scale_o'], loc_map['even_l_i'], loc_map['l_tmp'], loc_map['odd_l_i']], [], []))
            job._fn(kp.add_mul(tiling_status, [loc_map['O_tmp'], loc_map['odd_O_i'], loc_map['scale_o'], loc_map['even_O_i']], [14], [], True))
       
        if isinstance(kp.remap_cell.remain_vars[1], int):
            if kp.remap_cell.remain_vars[1] != 0:
                job._job(self.epilogue_remain(kp, loc_map, tiling_status, deepcopy(bp)))
            else:
                job._job(self.epilogue_no_remain(kp, loc_map, tiling_status, deepcopy(bp)))
        else:
            with job._if(kp.remap_cell.remain_vars[1] != 0):
                job._job(self.epilogue_remain(kp, loc_map, tiling_status, deepcopy(bp)))
            with job._else():
                job._job(self.epilogue_no_remain(kp, loc_map, tiling_status, deepcopy(bp)))
        
        return job

    def epilogue_remain(self, kp, loc_map, tiling_status, bp):
        job = SHJob()
        offset = (kp.remap_cell.loop_times_list[1] - 2) // 2 * 2
        bp.save_context()
        with job._if(kp.remap_cell.loop_times_list[1] % 2 == 1):
            mode = [tiling_status, SplitMode.NORMAL]
            job._fn(kp.vector2tensor(mode, [loc_map['P_cur'], loc_map['tensor_i']], bp.set_barriers('v2t_3'), [14]))
            if self.is_need_idx:
                job._fn(kp.load_kv_idx(SplitMode.NORMAL, [], bp.set_barriers('ld_v_idx3'), 5, self.v_idx, 1 + offset))
            job._fn(kp.load_v(SplitMode.NORMAL, [loc_map['V_addr']], bp.set_barriers('ld_v3'), bp.wait_barriers(['ld_v_idx3', 'v2t_3']), self.gen_dim(kp.remap_cell, 2, True), need_idx=self.is_need_idx))
            job._fn(kp.l2_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['V_addr'], loc_map['mm2_o']], [bp.set_barriers('mm2_3'), bp.wait_barriers(['ld_v3']), [], []], n=self.gen_dim(kp.remap_cell, 2, True)))
            job._fn(kp.tensor2vector(tiling_status, [loc_map['mm2_o'], loc_map['O_tmp']], [bp.set_barriers('t2v3'), bp.wait_barriers(['mm2_3']), [], []], k=self.gen_dim(kp.remap_cell, 2)))

            if self.is_need_idx:
                job._fn(kp.load_kv_idx(SplitMode.NORMAL, [], bp.set_barriers('ld_k_idx4'), 4, self.k_idx, 2 + offset))
            job._fn(kp.load_k(SplitMode.NORMAL, [loc_map['K_addr']], bp.set_barriers('ld_k4'), bp.wait_barriers(['ld_k_idx4', 't2v3']), self.gen_dim(kp.remap_cell, 1, True), need_idx=self.is_need_idx))
            job._fn(kp.l2_auto_matmul1(mode, [loc_map['Q_addr'], loc_map['K_addr'], loc_map['ofeature_mm_1']], [bp.set_barriers('mm1_4'), bp.wait_barriers(['ld_k4']), [], []], k=self.gen_dim(kp.remap_cell, 1, True)))
            job._fn(kp.load_mask(mode, [loc_map['mask']], bp.set_barriers('ld_mask_4'), []))
            job._fn(kp.add_mask(mode, [loc_map['ofeature_mm_1'], loc_map['mask'], loc_map['mask_score']], [], bp.wait_barriers(['mm1_4', 'ld_mask_4'])))
            job._fn(kp.reduce(mode, [loc_map['mask_score'], loc_map['m_tmp']], [], [], type='max'))
            job._fn(kp.max(mode, [loc_map['odd_m_i'], loc_map['m_tmp'], loc_map['even_m_i']], [], []))
            job._fn(kp.sub_exp(mode, [loc_map['mask_score'], loc_map['even_m_i'], loc_map['P_cur']], [], []))
            job._fn(kp.reduce(mode, [loc_map['P_cur'], loc_map['l_tmp']], [], [], type='sum'))
            job._fn(kp.sub_exp(mode, [loc_map['odd_m_i'], loc_map['even_m_i'], loc_map['scale_o']], [], [], True))
            job._fn(kp.mul_add(tiling_status, [loc_map['scale_o'], loc_map['odd_l_i'], loc_map['l_tmp'], loc_map['even_l_i']], [], []))
            job._fn(kp.add_mul(tiling_status, [loc_map['O_tmp'], loc_map['even_O_i'], loc_map['scale_o'], loc_map['odd_O_i']], [14], [], True))
            job._fn(kp.vector2tensor(mode, [loc_map['P_cur'], loc_map['tensor_i']], bp.set_barriers('v2t4'), [14]))

            if self.is_need_idx:
                job._fn(kp.load_kv_idx(SplitMode.NORMAL, [], bp.set_barriers('ld_v_idx5'), 5, self.v_idx, 2 + offset))
            job._fn(kp.load_v(SplitMode.NORMAL, [loc_map['V_addr']], bp.set_barriers('ld_v5'), bp.wait_barriers(['ld_v_idx5', 'v2t4']), self.gen_dim(kp.remap_cell, 2, True), need_idx=self.is_need_idx))
            job._fn(kp.l2_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['V_addr'], loc_map['mm2_o']], [bp.set_barriers('mm2_5'), bp.wait_barriers(['ld_v5']), [], []], n=self.gen_dim(kp.remap_cell, 2, True)))
            job._fn(kp.tensor2vector(tiling_status, [loc_map['mm2_o'], loc_map['O_tmp']], [bp.set_barriers('t2v5'), bp.wait_barriers(['mm2_5']), [], []], k=self.gen_dim(kp.remap_cell, 2)))
            
            job._job(self.epilogue_remain_odd(kp, loc_map, tiling_status, bp))

        bp.exit_context()
        with job._else():
            job._job(self.epilogue_remain_even(kp, loc_map, tiling_status, bp))
        return job

    def epilogue_remain_odd(self, kp, loc_map, tiling_status, bp):
        job = SHJob()
        mode = [tiling_status, SplitMode.REMAIN]
        offset = (kp.remap_cell.loop_times_list[1] - 2) // 2 * 2
        if self.is_need_idx:
            job._fn(kp.load_kv_idx(SplitMode.REMAIN, [], bp.set_barriers('ld_k_idx5'), 4, self.k_idx, offset + 3))
        job._fn(
            kp.load_k(SplitMode.REMAIN, [loc_map['K_addr']],
                      bp.set_barriers('ld_k5'),
                      bp.wait_barriers(['ld_k_idx5', 't2v5']),
                      self.gen_dim(kp.remap_cell, 1, True),
                      need_idx=self.is_need_idx))
        job._fn(kp.l2_auto_matmul1(mode, [loc_map['Q_addr'], loc_map['K_addr'], loc_map['ofeature_mm_1']], [bp.set_barriers('mm1_5'), bp.wait_barriers(['ld_k5']), [], []], k=self.gen_dim(kp.remap_cell, 1, True)))
        job._fn(kp.load_mask(mode, [loc_map['mask']], bp.set_barriers('ld_mask_5'), []))
        job._fn(kp.add_mask(mode, [loc_map['ofeature_mm_1'], loc_map['mask'], loc_map['mask_score']], [], bp.wait_barriers(['mm1_5', 'ld_mask_5'])))
        job._fn(kp.reduce(mode, [loc_map['mask_score'], loc_map['m_tmp']], [], [], type='max'))
        job._fn(kp.max(mode, [loc_map['even_m_i'], loc_map['m_tmp'], loc_map['odd_m_i']], [], []))
        job._fn(kp.sub_exp(mode, [loc_map['mask_score'], loc_map['even_m_i'], loc_map['P_cur']], [], []))
        job._fn(kp.reduce(mode, [loc_map['P_cur'], loc_map['l_tmp']], [], [], type='sum'))
        job._fn(kp.sub_exp(mode, [loc_map['even_m_i'], loc_map['odd_m_i'], loc_map['scale_o']], [], [], True))
        job._fn(kp.mul_add(tiling_status, [loc_map['scale_o'], loc_map['even_l_i'], loc_map['l_tmp'], loc_map['odd_l_i']], [], []))
        job._fn(kp.add_mul(tiling_status, [loc_map['O_tmp'], loc_map['odd_O_i'], loc_map['scale_o'], loc_map['even_O_i']], [14], [], True))
        job._fn(kp.vector2tensor(mode, [loc_map['P_cur'], loc_map['tensor_i']], bp.set_barriers('v2t5'), [14]))

        if self.is_need_idx:
            job._fn(kp.load_kv_idx(SplitMode.REMAIN, [], bp.set_barriers('ld_v_idx6'), 5, self.v_idx, offset + 3))
        job._fn(kp.load_v(SplitMode.REMAIN, [loc_map['V_addr']], bp.set_barriers('ld_v6'), bp.wait_barriers(['ld_v_idx6', 'v2t5']), self.gen_dim(kp.remap_cell, 2, True), need_idx=self.is_need_idx))
        job._fn(kp.l2_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['V_addr'], loc_map['mm2_o']], [bp.set_barriers('mm2_6'), bp.wait_barriers(['ld_v6']), [], []], n=self.gen_dim(kp.remap_cell, 2, True)))
        job._fn(kp.tensor2vector(tiling_status, [loc_map['mm2_o'], loc_map['O_tmp']], [bp.set_barriers('t2v6'), bp.wait_barriers(['mm2_6']), [], []], k=self.gen_dim(kp.remap_cell, 2)))

        job._job(self.common_remain(True, kp, loc_map, tiling_status, deepcopy(bp)))
        return job

    def epilogue_remain_even(self, kp, loc_map, tiling_status, bp):
        job = SHJob()
        offset = (kp.remap_cell.loop_times_list[1] - 2) // 2 * 2
        mode = [tiling_status, SplitMode.NORMAL]
        job._fn(kp.vector2tensor(mode, [loc_map['P_cur'], loc_map['tensor_i']], bp.set_barriers('v2t_3'), [14]))
        if self.is_need_idx:
            job._fn(kp.load_kv_idx(SplitMode.NORMAL, [], bp.set_barriers('ld_v_idx3'), 5, self.v_idx, offset + 1))
        job._fn(kp.load_v(SplitMode.NORMAL, [loc_map['V_addr']], bp.set_barriers('ld_v3'), bp.wait_barriers(['ld_v_idx3', 'v2t_3']), self.gen_dim(kp.remap_cell, 2, True), need_idx=self.is_need_idx))
        job._fn(kp.l2_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['V_addr'], loc_map['mm2_o']], [bp.set_barriers('mm2_3'), bp.wait_barriers(['ld_v3']), [], []], n=self.gen_dim(kp.remap_cell, 2, True)))
        job._fn(kp.tensor2vector(tiling_status, [loc_map['mm2_o'], loc_map['O_tmp']], [bp.set_barriers('t2v3'), bp.wait_barriers(['mm2_3']), [], []], k=self.gen_dim(kp.remap_cell, 2)))
        
        mode = [tiling_status, SplitMode.REMAIN]
        offset = (kp.remap_cell.loop_times_list[1] - 2) // 2 * 2
        if self.is_need_idx:
            job._fn(kp.load_kv_idx(SplitMode.REMAIN, [], bp.set_barriers('ld_k_idx5'), 4, self.k_idx, offset + 2))
        job._fn(kp.load_k(SplitMode.REMAIN, [loc_map['K_addr']], bp.set_barriers('ld_k5'), bp.wait_barriers(['ld_k_idx5', 't2v3']), self.gen_dim(kp.remap_cell, 1, True), need_idx=self.is_need_idx))
        job._fn(kp.l2_auto_matmul1(mode, [loc_map['Q_addr'], loc_map['K_addr'], loc_map['ofeature_mm_1']], [bp.set_barriers('mm1_5'), bp.wait_barriers(['ld_k5']), [], []], k=self.gen_dim(kp.remap_cell, 1, True)))
        job._fn(kp.load_mask(mode, [loc_map['mask']], bp.set_barriers('ld_mask_4'), []))
        job._fn(kp.add_mask(mode, [loc_map['ofeature_mm_1'], loc_map['mask'], loc_map['mask_score']], [], bp.wait_barriers(['mm1_5', 'ld_mask_4'])))
        job._fn(kp.reduce(mode, [loc_map['mask_score'], loc_map['m_tmp']], [], [], type='max'))
        job._fn(kp.max(mode, [loc_map['odd_m_i'], loc_map['m_tmp'], loc_map['even_m_i']], [], []))
        job._fn(kp.sub_exp(mode, [loc_map['mask_score'], loc_map['even_m_i'], loc_map['P_cur']], [], []))
        job._fn(kp.reduce(mode, [loc_map['P_cur'], loc_map['l_tmp']], [], [], type='sum'))
        job._fn(kp.sub_exp(mode, [loc_map['odd_m_i'], loc_map['even_m_i'], loc_map['scale_o']], [], [], True))
        job._fn(kp.mul_add(tiling_status, [loc_map['scale_o'], loc_map['odd_l_i'], loc_map['l_tmp'], loc_map['even_l_i']], [], []))
        job._fn(kp.add_mul(tiling_status, [loc_map['O_tmp'], loc_map['even_O_i'], loc_map['scale_o'], loc_map['odd_O_i']], [14], [], True))
        job._fn(kp.vector2tensor(mode, [loc_map['P_cur'], loc_map['tensor_i']], bp.set_barriers('v2t4'), [14]))

        if self.is_need_idx:
            job._fn(kp.load_kv_idx(SplitMode.REMAIN, [], bp.set_barriers('ld_v_idx6'), 5, self.v_idx, offset + 2))
        job._fn(kp.load_v(SplitMode.REMAIN, [loc_map['V_addr']], bp.set_barriers('ld_v6'), bp.wait_barriers(['ld_v_idx6', 'v2t4']), self.gen_dim(kp.remap_cell, 2, True), need_idx=self.is_need_idx))
        job._fn(kp.l2_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['V_addr'], loc_map['mm2_o']], [bp.set_barriers('mm2_6'), bp.wait_barriers(['ld_v6']), [], []], n=self.gen_dim(kp.remap_cell, 2, True)))
        job._fn(kp.tensor2vector(tiling_status, [loc_map['mm2_o'], loc_map['O_tmp']], [bp.set_barriers('t2v6'), bp.wait_barriers(['mm2_6']), [], []], k=self.gen_dim(kp.remap_cell, 2)))

        job._job(self.common_remain(False, kp, loc_map, tiling_status, deepcopy(bp)))
        return job

    def epilogue_no_remain(self, kp, loc_map, tiling_status, bp):
        job = SHJob()
        offset = (kp.remap_cell.loop_times_list[1] - 2) // 2 * 2
        mode = [tiling_status, SplitMode.NORMAL]
        job._fn(kp.vector2tensor(mode, [loc_map['P_cur'], loc_map['tensor_i']], bp.set_barriers('v2t_3'), [14]))
        if self.is_need_idx:
            job._fn(kp.load_kv_idx(SplitMode.NORMAL, [], bp.set_barriers('ld_v_idx3'), 5, self.v_idx, 1 + offset))
        job._fn(kp.load_v(SplitMode.NORMAL, [loc_map['V_addr']], bp.set_barriers('ld_v3'), bp.wait_barriers(['ld_v_idx3', 'v2t_3']), self.gen_dim(kp.remap_cell, 2, True), need_idx=self.is_need_idx))
        job._fn(kp.l2_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['V_addr'], loc_map['mm2_o']], [bp.set_barriers('mm2_3'), bp.wait_barriers(['ld_v3']), [], []], n=self.gen_dim(kp.remap_cell, 2, True)))
        job._fn(kp.tensor2vector(tiling_status, [loc_map['mm2_o'], loc_map['O_tmp']], [bp.set_barriers('t2v3'), bp.wait_barriers(['mm2_3']), [], []], k=self.gen_dim(kp.remap_cell, 2)))
        bp.save_context()
        with job._if(kp.remap_cell.loop_times_list[1] % 2 == 1):
            if self.is_need_idx:
                job._fn(kp.load_kv_idx(SplitMode.NORMAL, [], bp.set_barriers('ld_k_idx4'), 4, self.k_idx, 2 + offset))
            job._fn(kp.load_k(SplitMode.NORMAL, [loc_map['K_addr']], bp.set_barriers('ld_k4'), bp.wait_barriers(['ld_k_idx4', 't2v3']), self.gen_dim(kp.remap_cell, 1, True), need_idx=self.is_need_idx))
            job._fn(kp.l2_auto_matmul1(mode, [loc_map['Q_addr'], loc_map['K_addr'], loc_map['ofeature_mm_1']], [bp.set_barriers('mm1_4'), bp.wait_barriers(['ld_k4']), [], []], k=self.gen_dim(kp.remap_cell, 1, True)))
            job._fn(kp.load_mask(mode, [loc_map['mask']], bp.set_barriers('ld_mask_4'), []))
            job._fn(kp.add_mask(mode, [loc_map['ofeature_mm_1'], loc_map['mask'], loc_map['mask_score']], [], bp.wait_barriers(['mm1_4', 'ld_mask_4'])))
            job._fn(kp.reduce(mode, [loc_map['mask_score'], loc_map['m_tmp']], [], [], type='max'))
            job._fn(kp.max(mode, [loc_map['odd_m_i'], loc_map['m_tmp'], loc_map['even_m_i']], [], []))
            job._fn(kp.sub_exp(mode, [loc_map['mask_score'], loc_map['even_m_i'], loc_map['P_cur']], [], []))
            job._fn(kp.reduce(mode, [loc_map['P_cur'], loc_map['l_tmp']], [], [], type='sum'))
            job._fn(kp.sub_exp(mode, [loc_map['odd_m_i'], loc_map['even_m_i'], loc_map['scale_o']], [], [], True))
            job._fn(kp.mul_add(tiling_status, [loc_map['scale_o'], loc_map['odd_l_i'], loc_map['l_tmp'], loc_map['even_l_i']], [], []))
            job._fn(kp.add_mul(tiling_status, [loc_map['O_tmp'], loc_map['even_O_i'], loc_map['scale_o'], loc_map['odd_O_i']], [14], [], True))
            job._fn(kp.vector2tensor(mode, [loc_map['P_cur'], loc_map['tensor_i']], bp.set_barriers('v2t4'), [14]))

            if self.is_need_idx:
                job._fn(kp.load_kv_idx(SplitMode.NORMAL, [], bp.set_barriers('ld_v_idx5'), 5, self.v_idx, 2 + offset))
            job._fn(kp.load_v(SplitMode.NORMAL, [loc_map['V_addr']], bp.set_barriers('ld_v5'), bp.wait_barriers(['ld_v_idx5', 'v2t4']), self.gen_dim(kp.remap_cell, 2, True), need_idx=self.is_need_idx))
            job._fn(kp.l2_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['V_addr'], loc_map['mm2_o']], [bp.set_barriers('mm2_5'), bp.wait_barriers(['ld_v5']), [], []], n=self.gen_dim(kp.remap_cell, 2, True)))
            job._fn(kp.tensor2vector(tiling_status, [loc_map['mm2_o'], loc_map['O_tmp']], [bp.set_barriers('t2v6'), bp.wait_barriers(['mm2_5']), [], []], k=self.gen_dim(kp.remap_cell, 2)))
            job._job(self.common_remain(False, kp, loc_map, tiling_status, deepcopy(bp)))
        bp.exit_context()
        with job._else():
            job.scalar_wait(False, bp.wait_barriers(['t2v3']))
            job.scalar_set(bp.set_barriers('t2v6'))
            job._job(self.common_remain(True, kp, loc_map, tiling_status, deepcopy(bp)))
        
        return job

    def common_remain(self, flag, kp:KernelProxy, loc_map, tiling_status, bp):
        job = SHJob()
        if flag == False:
            job._fn(kp.add_res(tiling_status, [loc_map['O_tmp'], loc_map['odd_O_i'], loc_map['even_O_i']], [], bp.wait_barriers(['t2v6']), True))
            job._fn(kp.div(tiling_status, [loc_map['even_O_i'], loc_map['even_l_i'], 0x20000], bp.set_barriers('div'), [], True))
            job._fn(kp.vector2tensor_res(tiling_status, [0x20000, loc_map['tensor_i']], bp.set_barriers('v2t_8'), bp.wait_barriers(['div']), True))
        else:
            job._fn(kp.add_res(tiling_status, [loc_map['O_tmp'], loc_map['even_O_i'], loc_map['odd_O_i']], [], bp.wait_barriers(['t2v6']), True))
            job._fn(kp.div(tiling_status, [loc_map['odd_O_i'], loc_map['odd_l_i'], 0x20000], bp.set_barriers('div'), [], True))
            job._fn(kp.vector2tensor_res(tiling_status, [0x20000, loc_map['tensor_i']], bp.set_barriers('v2t_8'), bp.wait_barriers(['div']), True))
        last_k = self.gen_last_k(kp.remap_cell)
        job._fn(kp.store(tiling_status, [loc_map['tensor_i']], [14], bp.wait_barriers(['v2t_8']), k=last_k))
        job.scalar_wait(False, [14])
        return job


    def forward(self, remap_cell, loc_map):
        job = SHJob()
        loc_map = loc_map.__dict__['l2_attr']['l2_alloc']
        attention_type, _ = self.gen_type(remap_cell)
        algorithm = Algorithm.Flash_Attention
        kp = KernelProxy(self.i_list, self.o_list, remap_cell, attention_type, algorithm, True, True)
        job._fn(kp.load_lut(None, loc_map, [], []))
        job.set_addr_generator(remap_cell.addr_gens[0])
        if not self.is_need_idx:
            job.set_addr_generator(remap_cell.addr_gens[1])
            job.set_addr_generator(remap_cell.addr_gens[2])
        job.set_addr_generator(remap_cell.addr_gens[3])
        job.set_addr_generator(remap_cell.addr_gens[-1])
        q_loop = Var('q_loop', dtype=SHType.int32)
        job.set_scalar_addr_id(9)
        head_no = Var('head_no', dtype=SHType.int32)
        with job._for(head_no, 0, head_no < int(remap_cell.heads[0]), 1):
            with job._for(q_loop, 0, q_loop < kp.remap_cell.loop_times_list[0], 1):
                job._job(self.prologue_forward(kp, loc_map, SplitMode.NORMAL))
            with job._if(kp.remap_cell.remain_vars[0] != 0):
                job._job(self.prologue_forward(kp, loc_map, SplitMode.REMAIN))
        return job

class FAStepScheduler(FlashScheduler):
    def __init__(self, tensor_in_list, tensor_out_list, attrs, k_idx=None, v_idx=None, ori_kv_len=None) -> None:
        super().__init__(tensor_in_list, tensor_out_list, attrs)
        self.k_idx = k_idx
        self.v_idx = v_idx
        self.is_need_idx = True
        self.ori_kv_len = ori_kv_len

    def prelogue_forward(self, kp:KernelProxy, loc_map, tiling_status, i):
        job = SHJob()
        mode = [tiling_status, SplitMode.NORMAL]
        bp = BarrierPool(14, 14)
        job._fn(kp.load_q(tiling_status, [loc_map['Q_addr']], [], [], self.gen_dim(kp.remap_cell, 0)))
        if self.is_need_idx:
            job._fn(kp.load_kv_idx(SplitMode.NORMAL, [], [0], 4, self.k_idx, 0))
        job._fn(kp.load_k(SplitMode.NORMAL, [loc_map['K_addr']], [1], [0], self.gen_dim(kp.remap_cell, 1, True), need_idx=self.is_need_idx))

        with job._if((self.ori_kv_len + (i + 1) * 128) // 128 - 1 == 0):
            job._fn(kp.l2_auto_matmul1(mode, [loc_map['Q_addr'], loc_map['K_addr'], loc_map['mm1']], [[2], [1], [], []], k=self.gen_dim(kp.remap_cell, 1, True)))
            job._fn(kp.load_idx_mask(mode, [loc_map['mask']], [3], [], i, 0))
            # auto gen mask not by load mask
            # job._fn(kp.gen_mask_kn(mode, [loc_map['mask']], [[3], []]))
            job._fn(kp.add_mask(mode, [loc_map['mm1'], loc_map['mask'], loc_map['S_cur']], [13], [2, 3]))
        with job._else():
            job._fn(kp.l2_auto_matmul1(mode, [loc_map['Q_addr'], loc_map['K_addr'], loc_map['S_cur']], [[13], [1], [], []], k=self.gen_dim(kp.remap_cell, 1, True)))
        job._fn(kp.reduce(mode, [loc_map['S_cur'], loc_map['first_m_i']], [], [13], type='max'))
        job._fn(kp.sub_exp(mode, [loc_map['S_cur'], loc_map['first_m_i'], loc_map['P_cur']], [], []))
        job._fn(kp.reduce(mode, [loc_map['P_cur'], loc_map['first_l_i']], [14], [], type='sum'))
        # job.scalar_wait(False, [14])
        job._job(self.loop_forward(kp, loc_map, tiling_status, bp, i))
        return job

    def loop_forward(self, kp:KernelProxy, loc_map, tiling_status, bp, i):
        job = SHJob()
        mode = [tiling_status, SplitMode.NORMAL]
        j = Var('j', dtype=SHType.int32)
        job._var_init(j.label, j.dtype, 0)
        kv_len = self.ori_kv_len + (i + 1) * 128
        if tiling_status == SplitMode.NORMAL:
            total_k_loop = kv_len // 128
        else:
            total_k_loop = kp.remap_cell.loop_times_list[1]

        j_max = total_k_loop - 1
       
        with job._initial_for(j, j < j_max, 1):
            job._fn(kp.vector2tensor(mode, [loc_map['P_cur'], loc_map['tensor_i']], [0], [14]))
            if self.is_need_idx:
                job._fn(kp.load_kv_idx(SplitMode.NORMAL, [], [1], 5, self.v_idx, j))
            job._fn(kp.load_v(SplitMode.NORMAL, [loc_map['V_addr']], [2], [0, 1], self.gen_dim(kp.remap_cell, 2, True), need_idx=self.is_need_idx))
            job._fn(kp.l2_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['V_addr'], loc_map['mm2']], [[3], [2], [], []], n=self.gen_dim(kp.remap_cell, 2, True)))
            job._fn(kp.tensor2vector(tiling_status, [loc_map['mm2'], loc_map['O_tmp']], [[4], [3], [], []], k=self.gen_dim(kp.remap_cell, 2)))

            if self.is_need_idx:
                job._fn(kp.load_kv_idx(SplitMode.NORMAL, [], [5], 4, self.k_idx, j+1))
            job._fn(kp.load_k(SplitMode.NORMAL, [loc_map['K_addr']], [6], [4, 5], self.gen_dim(kp.remap_cell, 1, True), need_idx=self.is_need_idx))

            with job._if(j == j_max - 1):
                job._fn(kp.l2_auto_matmul1(mode, [loc_map['Q_addr'], loc_map['K_addr'], loc_map['mm1']], [[7], [6], [], []], k=self.gen_dim(kp.remap_cell, 1, True)))
                # job._fn(kp.gen_mask_kn(mode, [loc_map['mask']], [[8], [7]]))
                job._fn(kp.load_idx_mask(mode, [loc_map['mask']], [8], [7], i, j+1))
                job._fn(kp.add_mask(mode, [loc_map['mm1'], loc_map['mask'], loc_map['S_cur']], [13], [8]))
            with job._else():
                job._fn(kp.l2_auto_matmul1(mode, [loc_map['Q_addr'], loc_map['K_addr'], loc_map['S_cur']], [[13], [6], [], []], k=self.gen_dim(kp.remap_cell, 1, True)))

            job._fn(kp.reduce(mode, [loc_map['S_cur'], loc_map['m_tmp']], [], [13], type='max'))
            
            with job._if(j % 2 == 0):
                job._fn(kp.max(mode, [loc_map['m_i'][0], loc_map['m_tmp'], loc_map['m_i'][1]], [], []))
                job._fn(kp.sub_exp(mode, [loc_map['S_cur'], loc_map['m_i'][1], loc_map['P_cur']], [], []))
                job._fn(kp.reduce(mode, [loc_map['P_cur'], loc_map['l_tmp']], [], [], type='sum'))
                job._fn(kp.sub_exp(mode, [loc_map['m_i'][0], loc_map['m_i'][1], loc_map['scale_o']], [], [], True))
                job._fn(kp.mul_add(tiling_status, [loc_map['scale_o'], loc_map['l_i'][0], loc_map['l_tmp'], loc_map['l_i'][1]], [13], []))

            with job._else():
                job._fn(kp.max(mode, [loc_map['m_i'][1], loc_map['m_tmp'], loc_map['m_i'][0]], [], []))
                job._fn(kp.sub_exp(mode, [loc_map['S_cur'], loc_map['m_i'][0], loc_map['P_cur']], [], []))
                job._fn(kp.reduce(mode, [loc_map['P_cur'], loc_map['l_tmp']], [], [], type='sum'))
                job._fn(kp.sub_exp(mode, [loc_map['m_i'][1], loc_map['m_i'][0], loc_map['scale_o']], [], [], True))
                job._fn(kp.mul_add(tiling_status, [loc_map['scale_o'], loc_map['l_i'][1], loc_map['l_tmp'], loc_map['l_i'][0]], [13], []))

            job.scalar_wait(False, [13])

            with job._if(j == 0):
                job._fn(kp.mul(tiling_status, [loc_map['O_tmp'], loc_map['scale_o'], loc_map['O_i'][0]], [14], [], True))
            with job._else():
                with job._if(j % 2 == 0):
                    job._fn(kp.add_mul(tiling_status, [loc_map['O_tmp'], loc_map['O_i'][1], loc_map['scale_o'], loc_map['O_i'][0]], [14], [], True))
                with job._else():
                    job._fn(kp.add_mul(tiling_status, [loc_map['O_tmp'], loc_map['O_i'][0], loc_map['scale_o'], loc_map['O_i'][1]], [14], [], True))
       
        if tiling_status == SplitMode.NORMAL:
            with job._if(kv_len % 128 != 0):
                job._job(self.epilogue_remain(kp, loc_map, tiling_status, deepcopy(bp), i, j))
            with job._else():
                job._job(self.epilogue_no_remain(kp, loc_map, tiling_status, deepcopy(bp), j))
        else:
            with job._if(kp.remap_cell.remain_vars[1] != 0):
                job._job(self.epilogue_remain(kp, loc_map, tiling_status, deepcopy(bp), i, j))
            with job._else():
                job._job(self.epilogue_no_remain(kp, loc_map, tiling_status, deepcopy(bp), j))
        return job

    def epilogue_remain(self, kp:KernelProxy, loc_map, tiling_status, bp, i, j):
        job = SHJob()
        mode = [tiling_status, SplitMode.NORMAL]
 
        job._fn(kp.vector2tensor(mode, [loc_map['P_cur'], loc_map['tensor_i']], [0], [14]))

        if self.is_need_idx:
            job._fn(kp.load_kv_idx(SplitMode.NORMAL, [], [1], 5, self.v_idx, j))
        job._fn(kp.load_v(SplitMode.NORMAL, [loc_map['V_addr']], [2], [0, 1], self.gen_dim(kp.remap_cell, 2, True), need_idx=self.is_need_idx))
        job._fn(kp.l2_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['V_addr'], loc_map['mm2']], [[3], [2], [], []], n=self.gen_dim(kp.remap_cell, 2, True)))
        job._fn(kp.tensor2vector(tiling_status, [loc_map['mm2'], loc_map['O_tmp']], [[4], [3], [], []], k=self.gen_dim(kp.remap_cell, 2)))

        mode = [tiling_status, SplitMode.REMAIN]
        if self.is_need_idx:
            job._fn(kp.load_kv_idx(SplitMode.REMAIN, [], [5], 4, self.k_idx, j+1))
        job._fn(kp.load_k(SplitMode.REMAIN, [loc_map['K_addr']], [6], [4, 5], self.gen_dim(kp.remap_cell, 1, True), need_idx=self.is_need_idx))
        job._fn(kp.l2_auto_matmul1(mode, [loc_map['Q_addr'], loc_map['K_addr'], loc_map['mm1']], [[7], [6], [], []], k=self.gen_dim(kp.remap_cell, 1, True)))
    
        # job._fn(kp.gen_mask_kn(mode, [loc_map['mask']], [[8], []]))
        job._fn(kp.load_idx_mask(mode, [loc_map['mask']], [8], [], i, j+1))
        job._fn(kp.add_mask(mode, [loc_map['mm1'], loc_map['mask'], loc_map['S_cur']], [], [7, 8]))

        job._fn(kp.reduce(mode, [loc_map['S_cur'], loc_map['m_tmp']], [14], [], type='max'))
        job.scalar_wait(False, [14])
        with job._if(j & 1 == 0):
            job._fn(kp.max(mode, [loc_map['m_i'][0], loc_map['m_tmp'], loc_map['m_i'][1]], [], []))
            job._fn(kp.sub_exp(mode, [loc_map['S_cur'], loc_map['m_i'][1], loc_map['P_cur']], [], []))
            job._fn(kp.reduce(mode, [loc_map['P_cur'], loc_map['l_tmp']], [], [], type='sum'))
            job._fn(kp.sub_exp(mode, [loc_map['m_i'][0], loc_map['m_i'][1], loc_map['scale_o']], [], [], True))
            job._fn(kp.mul_add(tiling_status, [loc_map['scale_o'], loc_map['l_i'][0], loc_map['l_tmp'], loc_map['l_i'][1]], [], []))
            job._fn(kp.add_mul(tiling_status, [loc_map['O_tmp'], loc_map['O_i'][1], loc_map['scale_o'], loc_map['O_i'][0]], [14], [], True))
        with job._else():
            job._fn(kp.max(mode, [loc_map['m_i'][1], loc_map['m_tmp'], loc_map['m_i'][0]], [], []))
            job._fn(kp.sub_exp(mode, [loc_map['S_cur'], loc_map['m_i'][0], loc_map['P_cur']], [], []))
            job._fn(kp.reduce(mode, [loc_map['P_cur'], loc_map['l_tmp']], [], [], type='sum'))
            job._fn(kp.sub_exp(mode, [loc_map['m_i'][1], loc_map['m_i'][0], loc_map['scale_o']], [], [], True))
            job._fn(kp.mul_add(tiling_status, [loc_map['scale_o'], loc_map['l_i'][1], loc_map['l_tmp'], loc_map['l_i'][0]], [], []))
            job._fn(kp.add_mul(tiling_status, [loc_map['O_tmp'], loc_map['O_i'][0], loc_map['scale_o'], loc_map['O_i'][1]], [14], [], True))
 
        job._fn(kp.vector2tensor(mode, [loc_map['P_cur'], loc_map['tensor_i']], [9], [14]))
        if self.is_need_idx:
             job._fn(kp.load_kv_idx(SplitMode.REMAIN, [], [10], 5, self.v_idx, j+1))
        job._fn(kp.load_v(SplitMode.REMAIN, [loc_map['V_addr']], [11],[10], self.gen_dim(kp.remap_cell, 2, True), need_idx=self.is_need_idx))
        job._fn(kp.l2_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['V_addr'], loc_map['mm2']], [[12], [9, 11], [], []], n=self.gen_dim(kp.remap_cell, 2, True))) 
        job._fn(kp.tensor2vector(tiling_status, [loc_map['mm2'], loc_map['O_tmp']], [[14], [12], [], []], k=self.gen_dim(kp.remap_cell, 2)))

        # job.scalar_wait(False, [14])
        with job._if(j%2==0):
            job._job(self.epilogue_forward(kp, loc_map, tiling_status, deepcopy(bp), False, 0))
        with job._else():
            job._job(self.epilogue_forward(kp, loc_map, tiling_status, deepcopy(bp), False, 1))
        # job.scalar_wait(False, [14])
        return job

    def epilogue_no_remain(self, kp:KernelProxy, loc_map, tiling_status, bp, j):
        job = SHJob()
        mode = [tiling_status, SplitMode.NORMAL]
        job._fn(kp.vector2tensor(mode, [loc_map['P_cur'], loc_map['tensor_i']], [0], [14]))
        if self.is_need_idx:
            job._fn(kp.load_kv_idx(SplitMode.NORMAL, [], [1], 5, self.v_idx, j))
        job._fn(kp.load_v(SplitMode.NORMAL, [loc_map['V_addr']], [2], [0, 1], self.gen_dim(kp.remap_cell, 2, True), need_idx=self.is_need_idx))
        job._fn(kp.l2_auto_matmul2(mode, [loc_map['tensor_i'], loc_map['V_addr'], loc_map['mm2']], [[3], [2], [], []], n=self.gen_dim(kp.remap_cell, 2, True))) 
        job._fn(kp.tensor2vector(tiling_status, [loc_map['mm2'], loc_map['O_tmp']], [[14], [3], [], []], k=self.gen_dim(kp.remap_cell, 2)))
        
        with job._if(j==0):
            job._job(self.epilogue_forward(kp, loc_map, tiling_status, deepcopy(bp), True, None))
        with job._else():
            with job._if(j%2==0):
                job._job(self.epilogue_forward(kp, loc_map, tiling_status, deepcopy(bp), False, 1))
            with job._else():
                job._job(self.epilogue_forward(kp, loc_map, tiling_status, deepcopy(bp), False, 0))
        return job

    def epilogue_forward(self, kp:KernelProxy, loc_map, tiling_status, bp, flag, zero_one):
        job = SHJob()
        if flag:
            job._fn(kp.div(tiling_status, [loc_map['O_tmp'], loc_map['first_l_i'], 0x2C000], [0], [14], True))
        else:
            job._fn(kp.add_res(tiling_status, [loc_map['O_tmp'], loc_map['O_i'][zero_one], loc_map['O_i'][(zero_one+1)%2]], [], [14], True))
            job._fn(kp.div(tiling_status, [loc_map['O_i'][(zero_one+1)%2], loc_map['l_i'][(zero_one+1)%2], 0x2C000], [0], [], True))
        job._fn(kp.vector2tensor_res(tiling_status, [0x2C000, loc_map['tensor_i']], [1], [0], True))
        last_k = self.gen_last_k(kp.remap_cell)
        job._fn(kp.store(tiling_status, [loc_map['tensor_i']], [14], [1], k=last_k))
        job.scalar_wait(False, [14])
        return job


    def forward(self, remap_cell, loc_map, batch=1):
        job = SHJob()
        loc_map = loc_map.__dict__['l2_attr']['l2_alloc']
        attention_type, _ = self.gen_type(remap_cell)
        algorithm = Algorithm.Flash_Attention
        kp = KernelProxy(self.i_list, self.o_list, remap_cell, attention_type, algorithm, True, True)
        job._fn(kp.load_lut(None, loc_map, [], []))
        job.set_addr_generator(remap_cell.addr_gens[0])
        if not self.is_need_idx:
            job.set_addr_generator(remap_cell.addr_gens[1])
            job.set_addr_generator(remap_cell.addr_gens[2])
            # job.set_addr_generator(remap_cell.addr_gens[3])
        
        job.set_addr_generator(remap_cell.addr_gens[-1])
        q_loop = Var('q_loop', dtype=SHType.int32)
        job.set_scalar_addr_id(9)
        head_no = Var('head_no', dtype=SHType.int32)
        
        with job._for(head_no, 0, head_no < int(remap_cell.heads[0]), 1):
            with job._for(q_loop, 0, q_loop < kp.remap_cell.loop_times_list[0], 1):
            # with job._for(q_loop, 0, q_loop < 1, 1):
                job._job(self.prelogue_forward(kp, loc_map, SplitMode.NORMAL, q_loop))
            with job._if(kp.remap_cell.remain_vars[0] != 0):
                job._job(self.prelogue_forward(kp, loc_map, SplitMode.REMAIN, kp.remap_cell.loop_times_list[0]))
        return job
