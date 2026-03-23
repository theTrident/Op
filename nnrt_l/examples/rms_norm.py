"""Example: RMS Normalization Task with __core_static__ scheduling.

This example demonstrates how to use NNRT-L to define a RMS normalization
operation using the __core_static__ scheduling pattern.

RMS Norm formula: y = x * rsqrt(mean(x^2) + eps) * weight

The __core_static__ scheduling pattern:
1. All tiles: Load input data with tiling
2. All tiles: Load weight
3. All tiles: Pow reduce - compute sum of squares per core
4. All tiles: Reduce across core dimension
5. All tiles: Pad for 128B alignment and NOC write to tile 0
6. Tile 0 only: Gather all partial sums, reduce, broadcast back
7. All tiles: Receive broadcasted global sum
8. All tiles: Compute RMS and multiply with weight
9. All tiles: Store result

Barrier synchronization (based on AGOPS RMSNorm alloc_static_barrier):
- Barrier 15: Loop iteration sync (store -> next load)
- Barrier 1-3: Pipeline within load/pow_reduce
- Barrier 12: load -> load_weight trigger
- Barrier 14: load_weight completion
- Barrier 5: rms completion
- Inter-barrier 6: NOC gather (non-tile-0 -> tile-0)
- Inter-barrier 7: NOC broadcast (tile-0 -> all tiles)
- Inter-barrier 8: Gather semaphore reset
"""

# Support both standalone and as AGOPS submodule
from AGOPS import nnrt_l as l
from AGOPS.utility import SHTensor, SHType, BufferType


class RMSNormTask:
    """RMS Normalization task with __core_static__ scheduling.

    This implementation follows the AGOPS RMSNormTask.__core_static__ pattern.
    """

    # L2 address allocations
    L2_G0 = 0x0
    L2_G1 = 32 * 1024 * 2
    L2_G2 = 32 * 1024 * 4
    L2_WEIGHT = 32 * 1024 * 5
    L2_G3 = 32 * 1024 * 6
    L2_G4 = 32 * 1024 * 8

    def __init__(self, eps=1e-5):
        self.eps = eps

    @l.function
    def compute(self, TA: SHTensor, TB: SHTensor, TC: SHTensor):
        """Compute RMS normalization using __core_static__ scheduling.

        Args:
            TA: Input tensor [52, 4, m, 16] - data to normalize
            TB: Weight tensor [52, 4, 1, 16] - scaling weights
            TC: Output tensor [52, 4, m, 16] - normalized result
        """
        # Tile-level parallel: split across 52 tiles
        with l.parallel([TA, TB, TC], axis=[0, 0, 0]) as t:
            # After tile parallel: t[0]:(4, m, 16), t[1]:(4, 1, 64), t[2]:(4, m, 16)
            tid = l.get_tile_id()
            # Reshape input for tiling: (4, m, 16) -> (4, m//16, 16, 16)
            c_ta = l.reshape(t[0], [t[0].shape[0], t[0].shape[1] // 16, 16, t[0].shape[2]])
            # Transpose to put tile loop axis first: (4, m//16, 16, 16) -> (m//16, 4, 16, 16)
            c_ta = l.transpose(c_ta, (1, 0, 2, 3))
            # Same for output
            c_tc = l.reshape(t[2], [t[2].shape[0], t[2].shape[1] // 16, 16, t[2].shape[2]])
            c_tc = l.transpose(c_tc, (1, 0, 2, 3))
            l.synchronize(None, sb=15, wb=-1)
            # Core-level parallel: split axis 1 (core_axis=4) across 4 cores
            # After core parallel (new semantic - preserve size=1 dim):
            #   c[0]: (m//16, 1, 16, 16) - core dim preserved as size=1
            #   c[1]: (1, 1, 64) - core dim preserved as size=1
            #   c[2]: (m//16, 1, 16, 16) - core dim preserved as size=1
            with l.core_parallel([c_ta, t[1], c_tc], axis=[1, 0, 1]) as c:
                # Tiling loop over m dimension
                for i in range(c_ta.shape[0]):
                    if tid == 0:
                        l.set_barrier_semaphore(6, 51)
                    # ============================================================
                    # All tiles: Load, compute partial sum
                    # ============================================================

                    # Load input: (1, 16, 16) - 3D with core dim preserved
                    # Barrier: wait 15 (loop sync), set 1 (for pow_reduce)
                    l_input = l.load(self.L2_G0, c[0][i])
                    l.synchronize(l_input, sb=1, wb=15)

                    # Load weight: (1, 1, 64) - 3D with core dim preserved
                    # Barrier: wait 12 (triggered by load), set 14
                    l_weight = l.load(self.L2_WEIGHT, c[1])
                    l.synchronize(l_weight, sb=14)

                    # Pow reduce: x^2 sum along last axis
                    # (1, 16, 16) -> (1, 16, 1)
                    # Barrier: wait 1, set 2
                    l_pow_reduce = l.pow_reduce(self.L2_G1, l_input, axis=[2], keep_axis=True)
                    l.synchronize(l_pow_reduce, sb=2, wb=1)

                    # Reduce across first axis (core portion) - no-op since only 1 element
                    # (1, 16, 1) -> (1, 16, 1)
                    # Barrier: wait 2, set 3
                    l_partial = l.reduce(self.L2_G2, l_pow_reduce, axis=[0], keep_axis=True)
                    l.synchronize(l_partial, sb=3, wb=2)

                    # Pad for 128B alignment: (1, 16, 1) -> (1, 64, 1)
                    l_padded = l.pad(l_partial, axis=1, dst_len=64)

                    # ============================================================
                    # Tile 0 only: Global reduce and broadcast
                    # ============================================================
                    # Create local tensor view to receive broadcasted global sum
                    # All tiles will read from this address after broadcast
                    l_global_sum = l.make_tensor_view(addr=self.L2_G3, shape=[1, 16, 1])
                    if tid != 0:
                        # Non-tile-0: NOC gather to tile 0
                        # wait 3 (partial reduce done), inter_sb=6 (signal tile 0)
                        l_noc_gather = l.noc_gather(self.L2_G2, l_padded, base_id=0)
                        l.synchronize(l_noc_gather, sb=4, wb=3, inter_sb=6, inter_wb=8)

                        # Wait for broadcast from tile 0 (inter_wb=7)
                        l.synchronize(None, sb=9, wb=4, inter_wb=7)
                    else:
                        # Tile 0: Wait for all tiles to gather (inter_wb=6)
                        # 其他 tile 先执行 noc_gather，数据已到达 tile 0 的本地 L2
                        # 用 make_tensor_view 引用本地 L2 中的数据
                        # Shape: (52, 64, 1) - 52 个 tile 各贡献 (1, 64, 1)
                        l_noc_gather = l.make_tensor_view(addr=self.L2_G2, shape=[52, 64, 1])
                        # Reduce across tiles: (52, 64, 1) -> (1, 64, 1)
                        # inter_wb=6: wait for all gather operations from other tiles
                        l.synchronize(None, sb=4, wb=3, inter_sb=8)
                        l_tile_reduce = l.reduce(self.L2_G2, l_noc_gather, axis=[0], keep_axis=True)
                        l.synchronize(l_tile_reduce, sb=5, wb=4, inter_wb=6)

                        # Merge cores: (1, 64, 1) -> (4, 1, 64, 1)
                        l_merged = l.core_merge(self.L2_G2, l_tile_reduce, axis=0)
                        l.synchronize(l_merged, sb=6, wb=5)
                        # Reduce across cores: (4, 1, 64, 1) -> (1, 1, 64, 1)
                        l_core_reduce = l.reduce(self.L2_G3, l_merged, axis=[0], keep_axis=True)
                        l.synchronize(l_core_reduce, sb=7, wb=6)

                        # Broadcast to all cores (4, 1, 64, 1)
                        l_core_bcast = l.core_broadcast(self.L2_G3, l_core_reduce, src_core=0)
                        l.synchronize(l_core_bcast, sb=8, wb=7)

                        # NOC broadcast to all tiles (52, 4, 1, 64, 1)
                        # inter_sb=7: signal all tiles that broadcast is complete
                        l_global_sum = l.noc_broadcast(self.L2_G3, l_core_bcast, base_id=0)
                        l.synchronize(l_global_sum, sb=9, wb=8, inter_sb=7)

                    # ============================================================
                    # All tiles: Wait, compute RMS, multiply, store
                    # ============================================================

                    # Compute RMS: rsqrt(sum/n + eps)
                    # wait 1 (broadcast done), set 5
                    total_elements = 52 * 4 * 16
                    l_rms = l.muls_adds_rsqrt(self.L2_G4, l_global_sum, eps=self.eps, mean=total_elements)
                    l.synchronize(l_rms, sb=10, wb=9)

                    # Reshape weight to match input dimensions: (1, 1, 64) -> (1, 1, 16)
                    # Note: Using depad to extract the first 16 elements from 64
                    l_weight_depad = l.depad(l_weight, axis=2, dst_len=16)

                    # Multiply: input * rms * weight
                    # input: (1, 16, 16), rms: (1, 16, 1), weight: (1, 1, 16)
                    # wait [14, 5] (weight load + rms done), set 6
                    l_result = l.mul_mul_op(self.L2_G3, l_input, l_rms, l_weight_depad)
                    l.synchronize(l_result, sb=11, wb=[14, 10])

                    # Store result
                    # wait 6, set 15 (loop sync for next iteration)
                    l_store = l.store(l_result, self.L2_G3, c[2][i])
                    l.synchronize(l_store, sb=15, wb=11)
                    if tid == 0:
                        l.set_barrier_semaphore(6, 1)

    def generate(self):
        """Generate the IR for this task.

        Args:
            backend: Backend to use - "ir" (default, IR only), "agops", "numpy", or "all"
        """
        var = l.Var("m")
        ta = SHTensor(SHType.fp16, 0, BufferType.TCM, [52, 4, var, 16], None, name="input")
        tb = SHTensor(SHType.fp16, 100000, BufferType.TCM, [52, 4, 1, 64], None, name="weight")
        tc = SHTensor(SHType.fp16, 200000, BufferType.TCM, [52, 4, var, 16], None, name="output")
        return self.compute(ta, tb, tc)


if __name__ == "__main__":
    print("=== RMS Norm with __core_static__ scheduling ===")
    task = RMSNormTask(eps=1e-5)
    result = task.generate()
    print("Generated RMS Norm IR")
    # Dump IR to verify
    result.dump_ir()

    # Generate NumPy script for testing
    # numpy_script = result.dump_numpy_script("test_rms_norm_numpy.py")
    # print(f"Generated NumPy script: {numpy_script}")
