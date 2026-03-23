from AGOPS.utility import SHJob, Var, SHType, map_of_bytes_width
from AGOPS.operator_compiler.task.tensor.attention.schedule.dynamic_manager import DynamicKernelManger
from AGOPS.operator_compiler.kernel import *
from AGOPS.utility.task.expression import simplify


class DynamicScheduler(object):

    def __init__(self, wb, sb) -> None:
        self.wb = wb
        self.sb = sb

    def var_init(self, job, loop_no, batch_no, kn_manager):
        k_idx = kn_manager.i_list[4].addr + (4 * batch_no + loop_no)
        v_idx = kn_manager.i_list[5].addr + (4 * batch_no + loop_no)
        # valid_0 = kn_manager.i_list[6].addr + (batch_no + loop_no)
        # valid_4 = kn_manager.i_list[6].addr + (4 + batch_no + loop_no)
        # valid_8 = kn_manager.i_list[6].addr + (8 + batch_no + loop_no)
        # valid_12 = kn_manager.i_list[6].addr + (12 + batch_no + loop_no)
        valid_0 = Var(f'valid_{batch_no}', dtype=SHType.int32)
        valid_4 = Var(f'valid_{4 + batch_no}', dtype=SHType.int32)
        valid_8 = Var(f'valid_{8 + batch_no}', dtype=SHType.int32)
        valid_12 = Var(f'valid_{12 + batch_no}', dtype=SHType.int32)
        job._gen_ptr_assign(valid_0, kn_manager.i_list[6].var, (batch_no + loop_no))
        job._gen_ptr_assign(valid_4, kn_manager.i_list[6].var, (4 + batch_no + loop_no))
        job._gen_ptr_assign(valid_8, kn_manager.i_list[6].var, (8 + batch_no + loop_no))
        job._gen_ptr_assign(valid_12, kn_manager.i_list[6].var, (12 + batch_no + loop_no))        
        return k_idx, v_idx, valid_0, valid_4, valid_8, valid_12

    def lens_init(self, valids):
        lens = [(valid + 16) // 16 for valid in valids]
        lens_16 = [(valid + 16) // 16 * 16 for valid in valids]
        len_lefts = [0]
        len_rights = [(valids[0] + 1)]
        for i in range(1, len(lens)):
            len_lefts.append(len_lefts[i - 1] + lens_16[i - 1])
            len_rights.append(len_lefts[i] + valids[i] + 1)
        len_sum = lens[0] + lens[1] + lens[2] + lens[3]
        return len_lefts, len_rights, len_sum

    def mask_statement(self, job, valids, len_sum, len_lefts, len_rights, t, kn_manager):
        kn_manager.gen_mask(job, valids[0] + 1, len_sum, 0, len_rights[0], 0, [6], [], f"mask_{t * 4}")
        job.scalar_wait(False, [6])
        kn_manager.gen_mask(job, valids[1] + 1, len_sum, len_lefts[1], len_rights[1], 1, [7], [], f"mask_{1 + t * 4}")
        job.scalar_wait(False, [7])
        kn_manager.gen_mask(job, valids[2] + 1, len_sum, len_lefts[2], len_rights[2], 2, [8], [], f"mask_{2 + t * 4}")
        job.scalar_wait(False, [8])
        kn_manager.gen_mask(job, valids[3] + 1, len_sum, len_lefts[3], len_rights[3], 3, [13], [], f"mask_{3 + t * 4}")
        job.scalar_wait(False, [13])

    def one_core_normal_mm1(self, job, lens, core, base_addr, kn_manager, batch_no, head_no, head, block_size):
        j = Var("j", dtype=SHType.int32)
        inner_no = Var('inner_no', dtype=SHType.int32)
        with job._for(inner_no, 0, inner_no < (lens[core] // 64), 1):
            kn_manager.read_k_index(job, 64, (base_addr + inner_no * 64 * 4), [1], [3, 6])
            kn_manager.read_k_v3(job, 32, head_no * block_size, [3, 5], [1], pp=0, head=head, param_group_idx=0)
            kn_manager.read_k_v3(job, 32, head_no * block_size, [6], [5], pp=1, head=head, param_group_idx=32)
            with job._for(j, 0, j < 2, 1):
                kn_manager.mm1_large(job, 16, (j + 4 * inner_no), j, 'large_mm1_norm', [4], [3], 0, core_id=core, batch_no=batch_no)
                kn_manager.sync(job, [3], [4])
            with job._for(j, 0, j < 2, 1):
                kn_manager.mm1_large(job, 16, (j + 2 + 4 * inner_no), j, 'large_mm1_norm', [7], [6], 1, core_id=core, batch_no=batch_no)
                kn_manager.sync(job, [6], [7])

    def one_core_remain_mm1(self, job: SHJob, lens, core, base_addr, kn_manager: DynamicKernelManger, batch_no, head_no, head, block_size):
        kn_manager.read_k_index(job, lens[core] % 64, (base_addr + (lens[core] // 64) * 64 * 4), [5], [3, 6])
        kn_manager.read_k_v3(job, lens[core] % 64, head_no * block_size, [9], [5], pp=0, head=head)
        inner_no = Var('inner_no', dtype=SHType.int32)
        with job._for(inner_no, 0, inner_no < ((lens[core] % 64) // 16), 1):
            kn_manager.mm1_large(job, 16, (inner_no + (lens[core] // 64) * 64 // 16), inner_no, 'large_mm1', [10], [9], 0, core, batch_no)
            kn_manager.sync(job, [9], [10])
        loop_times = ((lens[core] % 64) // 16) * 16
        with job._if((lens[core] % 64) % 16 != 0):
            kn_manager.mm1_large(job, ((lens[core] % 64) - loop_times), (lens[core] // 16), ((lens[core] % 64) // 16), 'large_mm1', [11], [9], 0,
                                 core, batch_no)
            kn_manager.sync(job, [9], [11])
        kn_manager.sync(job, [3, 6], [9])

    def one_core_mm2(self, job, lens, core, base_addr, kn_manager, part, batch_no, head_no, head, block_size):
        inner_no = Var('inner_no', dtype=SHType.int32)
        kn_manager.read_v_index(job, lens[core], base_addr, [11], [10])
        kn_manager.read_v_one_core(job, lens[core], head_no * block_size, [12], [11], pp=0, head=head)
        with job._for(inner_no, 0, inner_no < part, 1):
            kn_manager.mm2_one_core(job, inner_no, lens[core], [13], [12], batch_no, 0, core_id=core, partition=part)
            kn_manager.sync(job, [12], [13])

    def one_core_stage_2(self, job, lens, core, base_addr, kn_manager, part, batch_no, head_no, head, block_size):
        inner_no = Var('inner_no', dtype=SHType.int32)
        kn_manager.mulsadd_one_core(job, core, lens[core], [], [8], name='mulsadd')
        kn_manager.reduce_max_one_core(job, core, lens[core], [], [], name='reduce_max')
        kn_manager.softmax_p1_one_core(job, core, lens[core], [], [], name='softmax_p1')
        kn_manager.softmax_mul_one_core(job, core, lens[core], [9, 1], [], name='softmax_mul')
        kn_manager.read_v_index(job, lens[core], base_addr, [11], [1, 10])
        kn_manager.read_v_one_core(job, lens[core], head_no * block_size, [12], [11], pp=0, head=head)
        with job._for(inner_no, 0, inner_no < part, 1):
            kn_manager.mm2_one_core(job, inner_no, lens[core], [13], [12], batch_no, 0, core, part, 1)
            kn_manager.sync(job, [12], [13])

    def one_core_large(self, job, lens, core, base_addr, kn_manager, batch_no, head_no, head, block_size):
        inner_no = Var('inner_no', dtype=SHType.int32)
        kn_manager.mulsadd_one_core(job, core, lens[core], [], [8], name='mulsadd')
        with job._if(lens[core] <= 224):
            kn_manager.reduce_max_one_core(job, core, lens[core], [], [], name='reduce_max')
        with job._else():
            kn_manager.reduce_max_one_core(job, core, lens[core], [], [], name='reduce_max', is_large=True)

        kn_manager.softmax_p1_one_core(job, core, lens[core], [], [], name='softmax_p1')
        kn_manager.softmax_mul_one_core(job, core, lens[core], [1], [], name='softmax_mul')

        kn_manager.read_v_index(job, 32, base_addr, [12, 13], [1, 10])
        kn_manager.read_v_one_core(job, 16, head_no * block_size, [2], [12], pp=0, head=head)
        kn_manager.read_v_one_core(job, 16, head_no * block_size, [3], [13], pp=1, head=head, param_group_idx=16)
        kn_manager.mm2_one_core_ci(job, 0, 16, [4], [2], 0, core)
        kn_manager.mm2_one_core_ci(job, 0, 16, [5], [3], 1, core)
        kn_manager.add(job, core, 1, 0, False, batch_no, [6], [4, 5], 'ci_add')

        with job._for(inner_no, 1, inner_no < ((lens[core] // 32) - 1), 1):
            kn_manager.read_v_index(job, 32, base_addr + 32 * inner_no * 4, [7, 8], [6])
            kn_manager.read_v_one_core(job, 16, head_no * block_size, [9], [7], pp=0, head=head)
            kn_manager.read_v_one_core(job, 16, head_no * block_size, [10], [8], pp=1, head=head, param_group_idx=16)
            kn_manager.mm2_one_core_ci(job, inner_no, 16, [11], [9], 0, core)
            kn_manager.add(job, core, 1, 1, False, batch_no, [12], [11], 'ci_add')
            kn_manager.mm2_one_core_ci(job, inner_no, 16, [13], [10], 1, core)
            kn_manager.add(job, core, 1, 2, False, batch_no, [6], [12, 13], 'ci_add')

        with job._if(lens[core] % 32 == 0):
            kn_manager.read_v_index(job, 32, base_addr + 32 * ((lens[core] // 32) - 1) * 4, [7, 8], [6])
            kn_manager.read_v_one_core(job, 16, head_no * block_size, [9], [7], pp=0, head=head)
            kn_manager.read_v_one_core(job, 16, head_no * block_size, [10], [8], pp=1, head=head, param_group_idx=16)
            kn_manager.mm2_one_core_ci(job, ((lens[core] // 32) - 1), 16, [11], [9], 0, core)
            kn_manager.add(job, core, 1, 1, False, batch_no, [12], [11], 'ci_add')
            kn_manager.mm2_one_core_ci(job, ((lens[core] // 32) - 1), 16, [13], [10], 1, core)
            kn_manager.add(job, core, 1, 3, True, batch_no, [6], [12, 13], 'ci_add')

        with job._elif((lens[core] % 32) <= 16):
            kn_manager.read_v_index(job, 32, base_addr + 32 * ((lens[core] // 32) - 1) * 4, [7, 8], [6])
            kn_manager.read_v_one_core(job, 16, head_no * block_size, [9], [7], pp=0, head=head)
            kn_manager.read_v_one_core(job, 16, head_no * block_size, [10], [8], pp=1, head=head, param_group_idx=16)
            kn_manager.mm2_one_core_ci(job, ((lens[core] // 32) - 1), 16, [11], [9], 0, core)
            kn_manager.add(job, core, 1, 1, False, batch_no, [12], [11], 'ci_add')
            kn_manager.mm2_one_core_ci(job, ((lens[core] // 32) - 1), 16, [13], [10], 1, core)
            kn_manager.add(job, core, 1, 2, False, batch_no, [6], [12, 13], 'ci_add')

            kn_manager.read_v_index(job, (lens[core] % 16), base_addr + 32 * (lens[core] // 32) * 4, [7], [6])
            kn_manager.read_v_one_core(job, (lens[core] % 16), head_no * block_size, [9], [7], pp=0, head=head)
            kn_manager.mm2_one_core_ci(job, (lens[core] // 32), (lens[core] % 16), [11], [9], 0, core)
            kn_manager.add(job, core, 1, 4, True, batch_no, [6], [11], 'ci_add')

        with job._elif((lens[core] % 32) > 16):
            kn_manager.read_v_index(job, 32, base_addr + 32 * ((lens[core] // 32) - 1) * 4, [7, 8], [6])
            kn_manager.read_v_one_core(job, 16, head_no * block_size, [9], [7], pp=0, head=head)
            kn_manager.read_v_one_core(job, 16, head_no * block_size, [10], [8], pp=1, head=head, param_group_idx=16)
            kn_manager.mm2_one_core_ci(job, ((lens[core] // 32) - 1), 16, [11], [9], 0, core)
            kn_manager.add(job, core, 1, 1, False, batch_no, [12], [11], 'ci_add')
            kn_manager.mm2_one_core_ci(job, ((lens[core] // 32) - 1), 16, [13], [10], 1, core)
            kn_manager.add(job, core, 1, 2, False, batch_no, [1], [12, 13], 'ci_add')

            kn_manager.read_v_index(job, (lens[core] % 32), base_addr + 32 * (lens[core] // 32) * 4, [7, 8], [1])
            kn_manager.read_v_one_core(job, 16, head_no * block_size, [9], [7], pp=0, head=head)
            kn_manager.mm2_one_core_ci(job, (lens[core] // 32), 16, [11], [9], 0, core)
            kn_manager.add(job, core, 1, 1, False, batch_no, [12], [11], 'ci_add')

            kn_manager.read_v_one_core(job, (lens[core] % 16), head_no * block_size, [10], [8], pp=1, head=head, param_group_idx=16)
            kn_manager.mm2_one_core_ci(job, (lens[core] // 32), (lens[core] % 16), [13], [10], 1, core)
            kn_manager.add(job, core, 1, 3, True, batch_no, [6], [12, 13], 'ci_add')

        kn_manager.sync(job, [9, 12], [6])

    def one_by_one(self, job, valids, k_idx, v_idx, kn_manager, head_no, batch_no, head, block_size):
        lens = [(valid + 16) // 16 for valid in valids]
        kn_manager.dlt_ifeature(job, 1, [11], [0])
        offset = [0, lens[0], lens[1] + lens[0], lens[2] + lens[1] + lens[0]]
        for core in range(4):
            k_base_addr = k_idx + offset[core] * 4
            v_base_addr = v_idx + offset[core] * 4
            kn_manager.gen_mask(job, valids[core] + 1, lens[core], 0, valids[core] + 1, core, [3, 6], [11], f"mask_core_{core}")
            self.one_core_normal_mm1(job, lens, core, k_base_addr, kn_manager, batch_no, head_no, head, block_size)
            with job._if(lens[core] % 64 != 0):
                self.one_core_remain_mm1(job, lens, core, k_base_addr, kn_manager, batch_no, head_no, head, block_size)
            kn_manager.sync(job, [8, 10], [3, 6])
            with job._if(lens[core] <= 64):
                kn_manager.softmax_fused_for_one_core(job, lens[core], [9], [8], core)
                self.one_core_mm2(job, lens, core, v_base_addr, kn_manager, 4, batch_no, head_no, head, block_size)
            with job._elif(lens[core] <= 128):
                self.one_core_stage_2(job, lens, core, v_base_addr, kn_manager, 8, batch_no, head_no, head, block_size)
            with job._elif(lens[core] <= 512):
                self.one_core_large(job, lens, core, v_base_addr, kn_manager, batch_no, head_no, head, block_size)
            kn_manager.sync(job, [11], [9, 12])
        kn_manager.sync(job, [0], [11])

    def little_multi_scheduling(self, kn_manager, job, len_sum, k_idx, v_idx, head_no, t, head, block_size=0x1000):
        kn_manager.read_k_index(job, len_sum, k_idx, [1, 12], [0])
        kn_manager.read_k(job, len_sum, head_no * block_size, [3, 11], [1], pp=0, head=head)
        job.scalar_wait(False, [12])
        kn_manager.read_v_index(job, len_sum, v_idx, [2, 7], [11])
        job.scalar_wait(False, [7])
        kn_manager.mm1_v2(job, len_sum, len_sum, 0, [4], [3], [0, 2], 0)
        kn_manager.read_v(job, len_sum, head_no * block_size, [6], [2], pp=0, head=head)
        kn_manager.softmax_v4(job, 1, len_sum, [5], [4], batch_size=16, if_index=t)
        with job._if(simplify(len_sum > 16)):
            kn_manager.mm2_v4(job, 0, (t * 2), len_sum, [], [5, 6])
            kn_manager.mm2_v4(job, 1, (t * 2 + 1), len_sum, [0], [])
        with job._else():
            kn_manager.mm2_v3(job, 0, t, len_sum, [0], [5, 6])

    def middle_multi_scheduling(self, kn_manager, job, len_sum, k_idx, v_idx, head_no, t, head, block_size=0x1000):
        kn_manager.read_k_index(job, len_sum, k_idx, [1, 12], [0])
        kn_manager.read_k_v3(job, len_sum, head_no * block_size, [3, 11], [1], pp=0, head=head)
        job.scalar_wait(False, [12])
        kn_manager.read_v_index(job, len_sum, v_idx, [2, 7], [11])
        job.scalar_wait(False, [7])
        inner_no = Var("inner_no", dtype=SHType.int32)
        kn_manager.mm1_v3(job, len_sum, len_sum, 0, 'mm1', [5], [3], [0, 2], 0)
        with job._if(len_sum <= 64):
            kn_manager.read_v_v2(job, len_sum, head_no * block_size, [6], [2], pp=1, head=head)
            kn_manager.softmax_v5(job, 1, len_sum, [7], [5], batch_size=16, if_index=t)
            kn_manager.mm2_v5(job, 0, (t * 4), len_sum, [8], [6, 7], 16, 4)
            with job._for(inner_no, 1, inner_no < 4, 1):
                kn_manager.mm2_v5(job, inner_no, (t * 4), len_sum, [9], [8], 16, 4, head_no=inner_no)
                kn_manager.sync(job, [8], [9])
        with job._else():
            kn_manager.mulsadd(job, len_sum, [], [5], if_index=t, name='mulsadd')
            kn_manager.reduce_max(job, len_sum, [], [], name='reduce_max')
            kn_manager.softmax_p1(job, len_sum, [], [], name='softmax_p1')
            kn_manager.softmax_mul(job, len_sum, [7], [], name='softmax_mul')
            kn_manager.read_v_large(job, len_sum, head_no * block_size, [6], [2, 7], head=head)
            kn_manager.mm2_large(job, 0, (t * 8), len_sum, [8], [6], 16, 8, head_no=0)
            with job._for(inner_no, 1, inner_no < 8, 1):
                kn_manager.mm2_large(job, inner_no, (t * 8), len_sum, [9], [8], 16, 8, head_no=inner_no)
                kn_manager.sync(job, [8], [9])
        kn_manager.sync(job, [0], [8])

    def batch_decode_scheduling(self, qkv_head, kn_manager, attrs={}):
        head = int(qkv_head[0])
        block_size = kn_manager.rc.head_dims[0] * 16 * map_of_bytes_width[kn_manager.i_list[1].dtype]
        q_addr_generator = kn_manager.rc.get_addr_generator(kn_manager.i_list[0].addr, head=head)
        o_addr_generator = kn_manager.rc.get_addr_generator(kn_manager.o_list[0].addr, False, head=head)
        job = SHJob()
        job.set_addr_generator(q_addr_generator)
        job.set_addr_generator(o_addr_generator)
        loop_no = Var("loop_no", dtype=SHType.int32)
        head_no = Var("head_no", dtype=SHType.int32)
        job.scalar_set([12])
        with job._for(loop_no, 0, loop_no < kn_manager.rc.batch, 16):
            with job._for(head_no, 0, head_no < head, 1):
                kn_manager.read_q(job, 1, addr_generator=q_addr_generator)
                addr_offset = 0
                for t in range(4):
                    vars = self.var_init(job, loop_no, t, kn_manager)
                    valids = vars[2:]
                    # k_idx, v_idx = vars[:2]
                    lens_list = self.lens_init(valids)
                    len_lefts, len_rights, len_sum = lens_list
                    k_idx = kn_manager.i_list[4].addr + addr_offset * 4
                    v_idx = kn_manager.i_list[5].addr + addr_offset * 4
                    addr_offset = addr_offset + len_sum
                    self.mask_statement(job, valids, len_sum, len_lefts, len_rights, t, kn_manager)
                    with job._if(simplify(len_sum < 32)):
                        self.little_multi_scheduling(kn_manager, job, len_sum, k_idx, v_idx, head_no, t, head, block_size)
                    with job._elif(simplify(len_sum <= 128)):
                        self.middle_multi_scheduling(kn_manager, job, len_sum, k_idx, v_idx, head_no, t, head, block_size)
                    with job._else():
                        self.one_by_one(job, valids, k_idx, v_idx, kn_manager, head_no, t, head, block_size)
                kn_manager.dlt_ofeature(job, 1, [11], [0])
                kn_manager.write_multi(job, [12], [11], head=1, addr_gen=o_addr_generator)
        job.scalar_wait(False, [12])
        return job
