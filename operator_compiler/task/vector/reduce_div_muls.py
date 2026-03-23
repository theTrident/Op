from AGOPS.operator_compiler.base import SHTask
from AGOPS.utility import SHJob
from AGOPS.operator_compiler.task.common.schedule import RDMsAnalyzer, RDMsTiler, RDMsMemoryMapping, RDMsScheduler


class ReduceDivMuls(SHTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)

    def param_check(self):
        ...

    def lower(self):
        self.param_check()
        job = SHJob()
        original_var_list = self.search_vars()
        job.loading_variable(original_var_list, self.vars_address)
        #analayze
        analyzer = RDMsAnalyzer(self.tensor_in_list, self.tensor_out_list, self.attrs)
        op_info, tensor_infos, graph = analyzer.execute()
        #tiler
        tiler = RDMsTiler(op_info, tensor_infos, graph)
        tiling_units, vars = tiler.gen_tiling_list()
        #mapping
        mapper = RDMsMemoryMapping(op_info, tensor_infos, graph)
        addr_gens, kn_for_tensor_list = mapper.run(tiling_units)
        #schduler
        scheduler = RDMsScheduler(tiling_units, vars, self.attrs, addr_gens, kn_for_tensor_list, tensor_infos)
        job.scalar_wait(False, self.wbarrier)
        job._job(scheduler.run())
        job.scalar_set(self.sbarrier)
        return job
