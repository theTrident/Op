from typing import List
from AGOPS.utility import SHJob, Var, SHTensor, search_vars_list, SHType, L2
from AGOPS.operator_compiler.base import DLTContext
from copy import deepcopy


class SHTask():

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None, work_space_list=None):
        self.name = name
        self.tensor_in_list: List[SHTensor] = tensor_in_list
        self.tensor_out_list: List[SHTensor] = tensor_out_list
        self.attrs = attrs
        self.sbarrier = sbarrier
        self.wbarrier = wbarrier
        self.vars_address = vars_address
        self.tensor_in_list_ = deepcopy(tensor_in_list)
        self.tensor_out_list_ = deepcopy(tensor_out_list)

    def lower(self):
        ...

    def forward(self):
        ...

    def backward(self):
        ...

    def search_vars(self):
        op_info = [self.tensor_in_list_, self.tensor_out_list_, self.attrs, self.vars_address]
        vars_list = search_vars_list(op_info)
        return vars_list

    def __str__(self):
        s = '\n'
        s += f"name: {self.name} \n"
        s += f"sbarrier: {self.sbarrier}\n"
        s += f"wbarrier: {self.wbarrier}\n"
        s += f"in tensors: ["
        for t in self.tensor_in_list:
            s += f"<{t}>, "
        s += "]\n"
        s += f"out tensors: ["
        for t in self.tensor_out_list:
            s += f"<{t}>, "
        s += "]\n"
        s += f"attr: {self.attrs}"
        return s


class DLTTask(SHTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)

    def init_context(self):
        self.ctx = DLTContext(self.name, self.sbarrier, self.wbarrier)
        self.ctx.init_context(self.node_type, self.tensor_in_list, self.tensor_out_list, self.attrs)
        self.ctx.vars_address = self.vars_address
        self.ctx.loops_i = 0
        self.ctx.i_label = "i"
        if 'cast_type' in self.attrs:
            self.ctx.cast_type = self.attrs['cast_type']
        else:
            self.ctx.cast_type = None
        if 'cast_bias' in self.attrs:
            self.ctx.cast_bias = self.attrs['cast_bias']
        else:
            self.ctx.cast_bias = None
        self.ctx.deriv = False
        self.ctx.core_num = L2.CORE_NUM
        return self.ctx

    def gen_kernels(self, ctx, kernel_generator, barrier_allocation):
        """ gen kernels """
        kblock, vars = kernel_generator(ctx).make()
        """ set barrier """
        kblock = barrier_allocation(kblock).make()
        return kblock, vars

    def gen_job(self, kblock, vars):
        """ gen one cycle job """
        job = SHJob()
        for var in vars:
            if hasattr(var, 'addr'):
                job.loading_variable([var], [var.addr])
            else:
                job._var_init(var.label, var.dtype, var.value)
        for key in kblock.kernels.keys():
            job._fn(kblock.kernels[key])
        return job

    def gen_jobs(self, gen_job, kblocks, vars, addr_gens, M, tile, sync_kernel=None, del_rest=False):
        loops_kblock, rest_block = kblocks
        vars_loops, vars_rest = vars
        """ gen pipeline jobs """
        job = SHJob()
        if sync_kernel is not None:
            # job._fn(sync_kernel)
            if self.sbarrier is not None:
                job.scalar_set(self.sbarrier)
            if self.wbarrier is not None:
                job.scalar_wait(False, self.wbarrier)

        for gen in addr_gens:
            if gen is not None:
                job.set_addr_generator(gen)

        if isinstance(M, int):
            loops = M // tile
            if loops != 0:
                loops_inst = True
            else:
                loops_inst = False
        else:
            loops_inst = True
        if loops_inst:
            loops = job._var_init('loops', SHType.int32, M // tile)
            loops_i = Var(self.ctx.i_label, dtype=SHType.int32)
            with job._for(loops_i, 0, loops_i < loops, 1):
                job._job(gen_job(loops_kblock, vars_loops))
        else:
            pass

        if del_rest:
            rest_inst = False
        elif isinstance(M, int):
            rest = M % tile
            if rest != 0:
                rest_inst = True
            else:
                rest_inst = False
        else:
            rest_inst = True

        if rest_inst:
            rest = job._var_init('rest', SHType.int32, M % tile)
            with job._if(rest != 0):
                job._job(gen_job(rest_block, vars_rest))
        else:
            pass
        return job

    def prefill_pipeline(self, limit, tiler, kernel_generator, barrier_allocation):
        M = self.tensor_in_list[0].shape[2]
        """ tiling tensors """
        ctx_loops, ctx_rest, addr_gens = tiler(self.ctx).make_tensors(limit)
        """ gen kernels """
        kblock_loops, vars_loops = self.gen_kernels(ctx_loops, kernel_generator, barrier_allocation)
        kblock_rest, vars_rest = self.gen_kernels(ctx_rest, kernel_generator, barrier_allocation)
        """ pipeline barrier """
        loops_kblock, rest_block, sync_kernel = barrier_allocation(kblock_loops, kblock_rest).single_pipeline(self.sbarrier, self.wbarrier)
        """ gen jobs """
        pipeline_job = self.gen_jobs(
            self.gen_job,
            [loops_kblock, rest_block],
            [vars_loops, vars_rest],
            addr_gens,
            M,
            limit,
            sync_kernel,
        )
        job = SHJob()
        job._job(pipeline_job)
        return job

    def decoder_pipeline(self, GenKernels, SetBarriers):
        """ gen kernels """
        dcod_n16multi = GenKernels(self.ctx)
        dcod_n16multi.store_mode = 'not16multi'
        kblock_n16, vars_n16 = dcod_n16multi.make()

        dcod_16multi = GenKernels(self.ctx)
        dcod_16multi.store_mode = '16multi'
        kblock_16, vars_16 = dcod_16multi.make()
        """ set barrier """
        kblock_n16 = SetBarriers(kblock_n16).make()
        kblock_16 = SetBarriers(kblock_16).make()

        if self.sbarrier is not None:
            kblock_n16.kernels[list(kblock_n16.kernels.keys())[-1]].set_sbarrier(self.sbarrier)
            kblock_16.kernels[list(kblock_16.kernels.keys())[-1]].set_sbarrier(self.sbarrier)
        """ gen job """
        valid_len = self.tensor_in_list[-2].var
        job = SHJob()
        for i in range(len(self.ctx.addr_gens) // 2):
            job.set_addr_generator(self.ctx.addr_gens[i])
        with job._if(valid_len % 16 != 0):
            for var in vars_n16:
                if hasattr(var, 'addr'):
                    job.loading_variable([var], [var.addr])
                else:
                    job._var_init(var.label, var.dtype, var.value)
            for key in kblock_n16.kernels.keys():
                job._fn(kblock_n16.kernels[key])
        with job._elif(valid_len % 16 == 0):
            for var in vars_16:
                if hasattr(var, 'addr'):
                    job.loading_variable([var], [var.addr])
                else:
                    job._var_init(var.label, var.dtype, var.value)
            for key in kblock_16.kernels.keys():
                job._fn(kblock_16.kernels[key])
        return job
