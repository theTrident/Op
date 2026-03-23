# system module
import os

# standard module
from typing import List, Dict, Union
from collections import OrderedDict
from tqdm import tqdm
from copy import deepcopy

# self-build module
from AGOPS.codegen.base import JobName, log_op
from AGOPS.codegen.container import InstCNTR, CfgCNTR, ParamsCNTR, CntrType, OpCNTR
from AGOPS.utility import Block, SHType2CType, Var, SHJob, JobType, GraphMode, NodeType, search_vars_list, \
    map_of_bytes_width, Region2Id
import AGOPS.operator_compiler as OPERATOR_MAPPING
from AGOPS.codegen.base import LLamaVars


class StreamManager():

    def __init__(self, params: ParamsCNTR, check_value: bool = False) -> None:
        self.check_value = check_value
        # data
        self.jobs: Dict[str, SHJob] = None
        self.cfg_cntr = CfgCNTR()
        self.inst_cntr = InstCNTR(params)
        # init
        self._load_params_info(params)
        if self.check_value:
            self.__init_check_value_func()

    def _load_params_info(self, params: ParamsCNTR):
        self.is_dyna = params.hparams.is_dyna
        self.tile_env = params.cparams.tile_env
        self.tile_num = params.cparams.tile_num
        self.dump = params.cparams.dump

    def __init_check_value_func(self):
        # check_value_func
        cur_job = SHJob()
        cur_job.sync_inter_barrier_deriv()
        cfg_data, code = cur_job.build()
        if int(os.getenv("ENABLE_INLINE")) == 1:
            code_func_head = f"__attribute__((always_inline)) static inline void checkInvalidValue(){{\n{code}\n}}\n"
        else:
            code_func_head = f"void checkInvalidValue(){{\n{code}\n}}\n"
        self.cntr.add_head_op_func(code_func_head)
        self.check_value_func_main = f"checkInvalidValue();\n"

    # Public
    def build_stream_info(self, cfg_addr: int = 0x0):
        Block.set_cfg_addr(cfg_addr)
        self._build_modify()
        self._build_job()
        self.cfg_cntr.save()
        self.inst_cntr.save()

    def codegen_node(self, op_cntr: OpCNTR, mode: GraphMode = GraphMode.inference):
        # process
        self.call_start_sync_job()
        self.codegen(op_cntr, jobtype=JobType.NormOpJob, mode=mode)
        self.sync_op_inter_barrier()

    def codegen(
        self,
        op_cntr,
        jobtype: JobType = JobType.NormOpJob,
        loop_info: List[dict] = None,
        mode: GraphMode = GraphMode.inference,
    ):
        assert jobtype in [JobType.NormOpJob, JobType.LoopOpJob]
        assert mode in [GraphMode.forward, GraphMode.backward, GraphMode.inference]
        # log
        log_op(op_cntr)
        if op_cntr.op_type in [NodeType.Reshape, NodeType.FakeSplit, NodeType.FakeConcat]:
            self.add_job(op_cntr.op_name)
            return None
        else:
            op_function = OPERATOR_MAPPING.get_operator(op_cntr.op_type)
            operator = op_function(deepcopy(op_cntr.op_name), deepcopy(op_cntr.input_tensors), deepcopy(op_cntr.output_tensors),
                                   deepcopy(op_cntr.attrs), deepcopy(op_cntr.sbarrier), deepcopy(op_cntr.wbarrier), deepcopy(op_cntr.vars_address))
            op_job = operator.lower()
            op_job.scalar_wait(False, [15])
            op_job.set_type(jobtype)
            if jobtype == JobType.LoopOpJob:
                assert loop_info is not None
                op_job.set_loop_info(loop_info)
            self.add_job(op_cntr.op_name, op_job)
            self.collect_main_args(op_job, op_cntr)
            return op_job

    def codegen_primitive(
        self,
        op_cntr,
        jobtype: JobType = JobType.NormOpJob,
        loop_info: List[dict] = None,
        mode: GraphMode = GraphMode.inference,
    ):
        assert jobtype in [JobType.NormOpJob, JobType.LoopOpJob]
        assert mode in [GraphMode.forward, GraphMode.backward, GraphMode.inference]
        # log
        log_op(op_cntr)
        if op_cntr.op_type in [NodeType.Reshape, NodeType.FakeSplit, NodeType.FakeConcat]:
            self.add_job(op_cntr.op_name)
            return None
        else:
            op_function = OPERATOR_MAPPING.get_operator(op_cntr.op_type)
            operator = op_function(deepcopy(op_cntr.op_name), deepcopy(op_cntr.input_tensors), deepcopy(op_cntr.output_tensors),
                                   deepcopy(op_cntr.attrs), deepcopy(op_cntr.sbarrier), deepcopy(op_cntr.wbarrier), deepcopy(op_cntr.vars_address))
            op_job = operator.lower()
            op_job.scalar_wait(False, [15])
            op_job.set_type(jobtype)
            if jobtype == JobType.LoopOpJob:
                assert loop_info is not None
                op_job.set_loop_info(loop_info)
            self.add_job(op_cntr.op_name, op_job)
            self.collect_main_args(op_job, op_cntr)
            return op_job

    def dump_op_outputs(self, op_job: SHJob, op_cntr: OpCNTR):
        if op_cntr.op_type in [NodeType.RopeK, NodeType.TransConcat]:
            return op_job

        if op_job is None:
            if op_cntr.cntr_type == CntrType.NormOperator:
                op_job = SHJob(JobType.NormOpJob)
            else:
                op_job = SHJob(JobType.LoopOpJob)
            if op_cntr.vars_address:
                op_info = [op_cntr.input_tensors, op_cntr.output_tensors, op_cntr.attrs, op_cntr.vars_address]
                vars_list = search_vars_list(op_info)
                op_job.loading_variable(vars_list, op_cntr.vars_address)
            self.update_job(op_cntr.op_name, op_job)

        def compute_shtensor_size(shtensor, shape):
            size = map_of_bytes_width[shtensor.dtype]
            for dim in shape:
                size *= dim
            return size

        for output_tensor in op_cntr.output_tensors:
            addr = output_tensor.addr
            if output_tensor.shape[0] == self.tile_num:
                size = compute_shtensor_size(output_tensor, output_tensor.shape[1:])
            else:
                size = compute_shtensor_size(output_tensor, output_tensor.shape)
            offset = Region2Id[output_tensor.tcm_region]
            op_job.debug_dump_file(addr, size, offset)
        return op_job

    def sync_op_inter_barrier(self):
        if self.tile_env <= 1:
            return
        last_op_job_name = ""
        for name, job in self.jobs.items():
            if job is not None and job.type in [JobType.NormOpJob, JobType.LoopOpJob]:
                last_op_job_name = name
        for name, job in self.jobs.items():
            if job is not None and job.type in [JobType.NormOpJob, JobType.LoopOpJob]:
                if name != last_op_job_name:
                    job.sync_inter_barrier()
                else:
                    job.sync_inter_barrier(last_op=True)

    def collect_main_args(self, op_job: SHJob, op_cntr: OpCNTR):
        ## 获取idx
        for idx, var_name in enumerate(op_job.vars_info.keys()):
            if var_name in LLamaVars.Var_List and var_name not in LLamaVars.NormVar_List:
                ## TODO
                self.inst_cntr.add_main_args(f"uint32_t* {var_name}")
            else:
                if 'AGOPS_REBORN' in os.environ and os.environ['AGOPS_REBORN'] == "1":
                    self.inst_cntr.add_main_args(f"uint32_t {var_name}")
                else:
                    self.inst_cntr.add_main_head(f"int {var_name} = reg32(Scalar_RW_Online_Offset + {op_cntr.vars_address[idx]});")

    def call_start_sync_job(self):
        start_sync_job = SHJob(JobType.SpcJob)
        start_sync_job._fn(f"// {JobName.start_sync}")
        start_sync_job.sync_inter_barrier()
        self.add_job(JobName.start_sync, start_sync_job)

    def call_total_modify_job(self):
        total_modify_job = SHJob(JobType.SpcJob)
        total_modify_job._fn(f"// {JobName.total_modify}")
        self.add_job(JobName.total_modify, total_modify_job)

    def update_total_modify_job(self):
        pass

    # Private
    def _build_modify(self):
        for name, job in tqdm(self.jobs.items(), desc="GenModify"):
            if job:
                job.build_modify()

        for name, job in self.jobs.items():
            if name == "modify_inst" and job:
                from utility import Register_Inst_Info
                for value in Register_Inst_Info.values():
                    if value is not None and isinstance(value, list):
                        modify_inst = "".join(value)
                        job._fn(modify_inst)
                break

    def _build_job(self):
        for name, job in tqdm(self.jobs.items(), desc="Gencode"):
            if job:
                cfg_data, code = job.build()
                self.cfg_cntr.add_cfg_data(cfg_data)
                if job.type in [JobType.NormOpJob, JobType.LoopOpJob]:
                    func_define = self._get_func_define(name, job, code)
                    func_call = self._get_func_call(name, job)
                    self.inst_cntr.add_op_code(name, func_define, func_call)
                else:
                    self.inst_cntr.add_main_func(code)
                pass
            else:
                self.inst_cntr.add_op_code(name)

    def _get_func_define(self, name: str, job: SHJob, code: str):
        if int(os.getenv("ENABLE_INLINE", 1)) == 1:
            func_define = f"__attribute__((always_inline)) static inline void {name}("
        else:
            func_define = f"void {name}("
        func_define += "uint8_t *ring_map,"
        if job.type == JobType.LoopOpJob and job.loop_info is not None:
            for loop_info in job.loop_info:
                loop_var, loop_num = loop_info['loop_var'], loop_info['loop_num']
                func_define += f"{SHType2CType[loop_var.dtype]} {loop_var.label},"
                if isinstance(loop_num, Var):
                    func_define += f"{SHType2CType[loop_num.dtype]} {loop_num.label},"
        if job.vars_info is not None:
            for job_var in job.vars_info.values():
                if job_var.__class__.__name__ == 'Array':
                    func_define += f"{SHType2CType[job_var.dtype]} * {job_var.label},"
                else:
                    if job_var.label in LLamaVars.Var_List and job_var.label not in LLamaVars.NormVar_List:
                        func_define += f"{SHType2CType[job_var.dtype]}* {job_var.label},"
                    else:
                        func_define += f"{SHType2CType[job_var.dtype]} {job_var.label},"
        func_define = func_define.rstrip(",") + f") {{\n{code}\n}}\n"
        return func_define

    def _get_func_call(self, name: str, job: SHJob):
        func_call = f"{name}("
        func_call += "ring_map,"
        if job.type == JobType.LoopOpJob and job.loop_info is not None:
            for loop_info in job.loop_info:
                loop_var, loop_num = loop_info['loop_var'], loop_info['loop_num']
                func_call += f"{loop_var.label},"
                if isinstance(loop_num, Var):
                    func_call += f"{loop_num.label},"
        if job.vars_info is not None:
            for job_var in job.vars_info.values():
                func_call += f"{job_var.label},"
        func_call = func_call.rstrip(",") + ");\n"
        return func_call

    # Base-add-api
    def add_job(self, name: str, job: SHJob = None):
        if self.jobs is None:
            self.jobs = OrderedDict()
        assert name not in self.jobs
        self.jobs[name] = job

    def update_job(self, name: str, job: SHJob = None):
        if self.jobs is None:
            self.jobs = OrderedDict()
        assert name in self.jobs
        self.jobs[name] = job
