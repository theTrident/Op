from AGOPS.operator_compiler.task.vector.vector_task import VecTask
from AGOPS.operator_compiler.task.vector.helper import VecSchedule
from AGOPS.utility import L2, SHType
from AGOPS.operator_compiler.kernel import RMSPowReduceKernel


class RMSNormPowReduceTask(VecTask):
    """RMSNorm Stage 1: Compute x^2 and sum along the last dimension

    Input: tensor (tile_num, m, k) or (tile_num, c1, m, k16)
    Output: tensor (tile_num, m, 1) - sum of squares
    """

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs,
                 sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs,
                        sbarrier, wbarrier, vars_address)
        self.in_space = None
        self.out_space = None

    def alloc_l2(self):
        """Allocate L2 memory space"""
        self.in_space = [L2.L2_GROUP_SIZE * i for i in range(4)]
        self.out_space = [L2.L2_GROUP_SIZE * (i + 4) for i in range(4)]

    def lower(self):
        """Generate lowered code"""
        self.alloc_l2()
        self.job.loading_variable(self.search_vars(), self.vars_address)

        # Process tiles
        tensors = []
        tile_map = self.tensor_in_list[0].tile_map
        _shape = list(self.tensor_in_list[0].shape)
        _shape[tile_map.axis] = _shape[tile_map.axis] // tile_map.tile_num
        tensors.append(self.tensor_in_list[0].clone(
            self.tensor_in_list[0].name + '_single_tile', shape=_shape))
        tensors.append(self.tensor_out_list[0].clone(
            self.tensor_out_list[0].name + '_single_tile', shape=_shape))

        # Use VecSchedule to schedule kernels
        vec = VecSchedule()
        # Load input data
        k_load, t_input = vec.load(tensors[0], self.in_space[0], 1, 1)
        # RMS square reduction kernel
        k_pow_reduce, t_reduce = vec.reduce(
            RMSPowReduceKernel,
            t_input.clone(strides=None),
            self.out_space[0],
            self.tensor_out_list[0].dtype,
            attrs=self.attrs
        )
        # Store results
        k_store, _ = vec.store(tensors[-1], self.out_space[0], 4, 1)

        # Set barrier synchronization
        k_load.set_wbarrier(self.wbarrier)
        k_load.set_sbarrier([1])
        k_pow_reduce.set_wbarrier([1])
        k_pow_reduce.set_sbarrier([2])
        k_store.set_wbarrier([2])
        k_store.set_sbarrier(self.sbarrier)

        # Execute kernels
        self.job._fn(k_load)
        self.job._fn(k_pow_reduce)
        self.job._fn(k_store)

        return self.job

    def forward(self, input_data):
        """NumPy reference implementation"""
        import numpy as np
        return np.sum(input_data ** 2, axis=-1, keepdims=True).astype(np.float32)
