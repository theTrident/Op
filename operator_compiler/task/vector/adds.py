from AGOPS.operator_compiler.task.vector.vsv_task import VSVTask
# from AGOPS.operator_compiler.kernel import AddsKernel


class AddsTask(VSVTask):

    def lower(self):
        self.attrs['vsv_op'] = 'Adds'
        # return super().lower(AddsKernel)
        return super().lower()
