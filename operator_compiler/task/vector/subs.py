from AGOPS.operator_compiler.task.vector.vs_task import VSTask
from AGOPS.operator_compiler.kernel import SubsKernel


class SubsTask(VSTask):

    def lower(self):
        return super().lower(SubsKernel)
