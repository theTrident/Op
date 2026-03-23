from AGOPS.operator_compiler.base import SHTask
from AGOPS.utility import SHJob
from AGOPS.operator_compiler.task.common.schedule import VVVAnalyzer, VVVTiler, VVVMemoryMapping, VVVScheduler


class VVVTask(SHTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None, work_space_list=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address, work_space_list)

    def lower(self):
        job = SHJob()
        original_var_list = self.search_vars()
        job.loading_variable(original_var_list, self.vars_address)
        analyzer = VVVAnalyzer(self.tensor_in_list, self.tensor_out_list, self.attrs)
        op_info, tensor_infos, graph = analyzer.execute()
        tiler = VVVTiler(op_info, tensor_infos, graph, self.attrs)
        tiling_units, vars = tiler.gen_tiling_list()
        mapper = VVVMemoryMapping(op_info, tensor_infos, graph)
        addr_gens, kn_for_tensor_list = mapper.run(tiling_units)
        sch = VVVScheduler(tiling_units, vars, self.attrs, addr_gens, kn_for_tensor_list, tensor_infos)
        job.scalar_wait(False, self.wbarrier)
        job._job(sch.run())
        job.scalar_set(self.sbarrier)
        return job
