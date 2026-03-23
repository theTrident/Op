from AGOPS.operator_compiler.task.vector.vector_task import VecTask
from AGOPS.operator_compiler.task.vector.helper import VecSchedule
from AGOPS.utility import L2, SHType, ParallelDataMap
from AGOPS.operator_compiler.kernel import RMSMulsAddsRsqrtKernel
from AGOPS.utility.task.sh.sh_type import VectorAttrs


class RMSMulsAddsRsqrtTask(VecTask):
    """RMSNorm fused operator: rsqrt(sum * scale + eps)

    Function: Compute rsqrt(sum/valid_length + eps)
    Fused operation: muls (multiply scalar) + adds (add scalar) + rsqrt (reciprocal square root)

    Input: sum of squares tensor (tile_num, m, 1)
    Parameters: eps (attrs), valid_length (attrs)
    Output: rms_factor tensor (tile_num, m, 1)
    """

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs,
                 sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs,
                        sbarrier, wbarrier, vars_address)
        self.eps = attrs.get(VectorAttrs.eps, 1e-5)
        self.valid_length = attrs.get(VectorAttrs.valid_len, 1)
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
        tile_map = self.tensor_in_list[0].tile_map
        _shape = list(self.tensor_in_list[0].shape)
        _shape[tile_map.axis] = _shape[tile_map.axis] // tile_map.tile_num

        t_input = self.tensor_in_list[0].clone(
            self.tensor_in_list[0].name + '_single_tile', shape=_shape)
        t_output = self.tensor_out_list[0].clone(
            self.tensor_out_list[0].name + '_single_tile', shape=_shape)

        # Use VecSchedule to schedule kernels
        vec = VecSchedule()
        # Load input data (sum of squares)
        k_load, t_input_l2 = vec.load(t_input, self.in_space[0], 1, 1)

        # Create scalar tensors
        scale = 1.0 / self.valid_length
        mean_tensor = t_input_l2.clone('mean', scalar=scale)
        eps_tensor = t_input_l2.clone('epsilon', scalar=self.eps)

        # RMS computation kernel: rsqrt(input * scale + eps)
        k_rms, t_rms = vec.compute(
            RMSMulsAddsRsqrtKernel,
            [t_input_l2.clone(strides=None), mean_tensor, eps_tensor],
            self.out_space[0],
            self.tensor_out_list[0].dtype,
            attrs=self.attrs
        )

        # Store results
        k_store, _ = vec.store(t_output, self.out_space[0], 1, 1)

        # Set barrier synchronization
        k_load.set_wbarrier(self.wbarrier)
        k_load.set_sbarrier([1])
        k_rms.set_wbarrier([1])
        k_rms.set_sbarrier([2])
        k_store.set_wbarrier([2])
        k_store.set_sbarrier(self.sbarrier)

        # Execute kernels
        self.job._fn(k_load)
        self.job._fn(k_rms)
        self.job._fn(k_store)

        return self.job

    def forward(self, sum_squared, valid_length, eps=1e-5):
        """NumPy reference implementation"""
        import numpy as np
        mean = sum_squared / valid_length
        return (1.0 / np.sqrt(mean + eps)).astype(np.float32)
