from typing import List
from AGOPS.operator_compiler.base import Context
from AGOPS.operator_compiler.base.sh_task import SHTask
from AGOPS.utility import SHTensor, SHJob
from AGOPS.operator_compiler.task.tensor.attention.schedule import PrefillMLAMemoryInfo, MLAArgs, MLARemapCells, MLAKnGenerator, PrefillMLAScheduler, DecodeMLAScheduler, DecodeMLAMemoryInfo, DecodeMLAGenerator
from AGOPS.operator_compiler.task.tensor.attention.helper import GraphMode
from AGOPS.operator_compiler.task.tensor.attention.schedule import FlashMaskRemapCells, MLFAScheduler, MLFAGenerator


class MLATask(SHTask):

    def parameter_check(self, tensor_in_list: List[SHTensor], tensor_out_list: List[SHTensor], attrs: dict):
        pass

    def load_args(self):
        pass

    def pre_process(self):
        self.i_size = []
        self.o_size = []
        for in_ten in self.tensor_in_list:
            self.i_size.append(in_ten.ele_bytes)

        for out_ten in self.tensor_out_list:
            self.o_size.append(out_ten.ele_bytes)

    """Split specified axis according to the tile_map.

    Parameters
    ----------
    None
        
    Returns
    -------
    None:
    """

    def tile_split(self):
        for t in [*self.tensor_in_list, *self.tensor_out_list]:
            if t.tile_map is not None:
                t.shape = list(t.shape)
                if len(t.shape) == 1:
                    continue
                t.shape[t.tile_map.axis] = t.shape[t.tile_map.axis] // t.tile_map.tile_num

    def prefill_lower(self, mla_args: MLAArgs):
        q_seq_len = self.tensor_in_list[0].shape[-2]
        kv_seq_len = self.tensor_in_list[3].shape[1] * 16
        m64 = (kv_seq_len + 63) / 64 * 64
        var_list = [q_seq_len, kv_seq_len, m64]
        mem_info = PrefillMLAMemoryInfo([q_seq_len, kv_seq_len], mla_args)
        job = SHJob()
        head_dims = [
                mla_args.kv_lora_rank, mla_args.kv_lora_rank, mla_args.qk_rope_head_dim, mla_args.qk_rope_head_dim, mla_args.v_head_dim,
                mla_args.kv_lora_rank
            ]
        with job._if(q_seq_len <= 256):
            norm_m_list = mem_info.run()
            small_limit = mem_info.gen_var_limit()

            stage_flag = GraphMode.PREFILL
            times = self.tensor_in_list[0].shape[1] * self.tensor_in_list[0].shape[-1] // self.attrs['kv_lora_rank']
            rc = MLARemapCells(var_list, head_dims, norm_m_list, self.i_size, self.o_size, times)
            tensor_gen = MLAKnGenerator(self.tensor_in_list, self.tensor_out_list, rc, stage_flag, [None] * 6)
            scheduler = PrefillMLAScheduler(self.tensor_in_list, self.sbarrier, self.wbarrier, self.attrs)
            prefill_job = scheduler.forward(tensor_gen, mem_info, var_limit=small_limit)
            job._job(prefill_job)
        with job._else():
            norm_m_list = mem_info.run(mode=True)
            head_dim = [mla_args.kv_lora_rank, mla_args.qk_rope_head_dim]
            rc = FlashMaskRemapCells([q_seq_len, kv_seq_len, m64], head_dim, norm_m_list, self.i_size, self.o_size, [1, 1, 1], 1)
            generator = MLFAGenerator(self.tensor_in_list, self.tensor_out_list, rc)
            addr_gens = generator.get_addr_generators(4)
            sch = MLFAScheduler(self.tensor_in_list, self.tensor_out_list, self.attrs)
            rc.set_addr_gens(addr_gens)
            huge_prefill_job = sch.forward(rc, mem_info)
            job._job(huge_prefill_job)
        return job

    def set_addr_genrator(self, stage_flag: int = 0):
        if stage_flag == 1:
            times = self.tensor_in_list[0].shape[1] * self.tensor_in_list[0].shape[-1] // self.attrs['kv_lora_rank']
            addr_gen = DecodeMLAGenerator(self.tensor_in_list, self.tensor_out_list, times)
            nope_q_addr_gen = addr_gen.get_io_addr_generator(True, self.tensor_in_list[0], 0)
            rope_q_addr_gen = addr_gen.get_io_addr_generator(True, self.tensor_in_list[1], 1)
            o_addr_gen = addr_gen.get_io_addr_generator(False, self.tensor_out_list[0], 0)
            return [nope_q_addr_gen, rope_q_addr_gen, o_addr_gen]

    def decode_lower(self, mla_args: MLAArgs):
        batch = self.tensor_in_list[0].shape[-2]
        var_list = [batch]
        mem_info = DecodeMLAMemoryInfo(var_list, mla_args)
        norm_m_list = mem_info.run()
        head_dims = [
            mla_args.kv_lora_rank, mla_args.kv_lora_rank, mla_args.qk_rope_head_dim, mla_args.qk_rope_head_dim, mla_args.v_head_dim,
            mla_args.kv_lora_rank
        ]
        stage_flag = GraphMode.DECODE
        times = self.tensor_in_list[0].shape[1] * self.tensor_in_list[0].shape[-1] // self.attrs['kv_lora_rank']
        rc = MLARemapCells(var_list, head_dims, norm_m_list, self.i_size, self.o_size, times)
        addr_gens = self.set_addr_genrator(1)
        tensor_gen = MLAKnGenerator(self.tensor_in_list, self.tensor_out_list, rc, stage_flag, addr_gens)
        scheduler = DecodeMLAScheduler(self.tensor_in_list, self.sbarrier, self.wbarrier, self.attrs)
        decode_job = scheduler.forward(tensor_gen, mem_info, var_limit=None)
        return decode_job

    def lower(self):
        self.parameter_check(self.tensor_in_list, self.tensor_out_list, self.attrs)
        self.pre_process()
        job = SHJob()
        if 'tile_num' not in self.attrs:
            self.attrs['tile_num'] = self.tensor_in_list[0].shape[0]
        self.tile_split()
        '''deal with var address and variable(M, L)'''
        if self.vars_address is not None:
            original_vars_list = self.search_vars()
            job.loading_variable(original_vars_list, self.vars_address)

        stage_flag = self.tensor_in_list[-1].var
        job.scalar_wait(False, self.wbarrier)
        mla_args = MLAArgs(self.attrs['n_heads'], self.attrs['q_lora_rank'], self.attrs['kv_lora_rank'], self.attrs['qk_nope_head_dim'],
                           self.attrs['qk_rope_head_dim'], self.attrs['v_head_dim'])
        with job._if(stage_flag == 0):
            job._job(self.prefill_lower(mla_args))
        with job._else():
            addr_gens = self.set_addr_genrator(1)
            job.set_addr_generator(addr_gens[0])
            job.set_addr_generator(addr_gens[1])
            job.set_addr_generator(addr_gens[2])
            job._job(self.decode_lower(mla_args))   
        job.scalar_set(self.sbarrier)
        return job

    def schedule(self, M_list) -> Context:
        ...
