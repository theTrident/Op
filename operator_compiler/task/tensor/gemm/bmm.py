from AGOPS.operator_compiler.base import SHTask
from AGOPS.utility import SHJob
from AGOPS.operator_compiler.task.common.schedule import BMMScheduler, BMMAnalyzer, BMMTiler, BMMMemoryMapping


class BatchMatMulTask(SHTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        b = self.tensor_in_list[1].shape[1]
        self.tensor_in_list[0].shape = (self.tensor_in_list[0].shape[0], b, self.tensor_in_list[0].shape[1] // b, self.tensor_in_list[0].shape[2],
                                        self.tensor_in_list[0].shape[3])
        self.tensor_out_list[0].shape = (self.tensor_out_list[0].shape[0], b, self.tensor_out_list[0].shape[1] // b, self.tensor_out_list[0].shape[2],
                                         self.tensor_out_list[0].shape[3])

    def param_check(self):
        assert len(self.tensor_in_list[0].shape) == 5, "invalid feature shape"
        assert len(self.tensor_in_list[1].shape) == 6, "invalid weight shape"
        assert len(self.tensor_out_list[0].shape) == 5, "invalid output shape"

    def lower(self):
        self.param_check()
        job = SHJob()
        original_vars_list = self.search_vars()
        job.loading_variable(original_vars_list, self.vars_address)
        analyzer = BMMAnalyzer(self.tensor_in_list, self.tensor_out_list, self.attrs)
        op_info, tensor_infos, graph = analyzer.execute()
        tiler = BMMTiler(op_info, tensor_infos, graph)
        tiling_units, vars = tiler.gen_tiling_list()
        mapper = BMMMemoryMapping(op_info, tensor_infos, graph)
        addr_gens, kn_for_tensor_list = mapper.run(tiling_units)
        scheduler = BMMScheduler(tiling_units, vars, self.attrs, addr_gens, kn_for_tensor_list, tensor_infos)
        job.scalar_wait(False, self.wbarrier)
        job._job(scheduler.run())
        job.scalar_set(self.sbarrier)
        return job
