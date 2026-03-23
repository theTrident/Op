from AGOPS.operator_compiler.task.vector.vs_task import VSTask
from AGOPS.operator_compiler.kernel import MulsKernel


class DerivMulsaddTask(VSTask):

    def lower(self):
        return super().lower(MulsKernel)
