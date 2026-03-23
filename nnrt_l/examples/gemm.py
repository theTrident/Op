"""Example: GEMM with Full Collect pattern using NNRT-L DSL (Pingpong Double-Buffer).

This example demonstrates how to use NNRT-L to define a GEMM operation
using the Tensor Unit hardware, following the pingpong pattern from
full_collect_gemm_op.py (lines 405-442).

Pingpong double-buffer mode:
  - Two sets of L2 buffers alternate by k%2 (ping/pong)
  - Load/Broadcast/Copy for iteration k+1 overlaps with GEMM/Add for iteration k
  - Barrier IDs alternate by k%2 to avoid conflicts between pipeline stages

L2 address layout (pingpong=True):
  Ping (k%2==0):                    Pong (k%2==1):
    L2_COLLECT = 0x00000 (G0)         L2_COLLECT = 0x20000 (G4)
    L2_TEMP    = 0x10000 (G2)         L2_TEMP    = 0x30000 (G6)
    L2_ACC     = 0x38000 (G7)         L2_ACC     = 0x18000 (G3)

GEMM computes: Y = X @ W where:
- X (input):  [tile_num, K // tile_num // 16, M, 16] - activation data
- W (weight): [tile_num, tile_n_num, tile_k_num,
               N // tile_num // tile_n_num // 16,
               K // tile_k_num // 16, 16, 16] - weights
- Y (output): [tile_num, N // tile_num // 16, M, 16] - result

This follows the pattern from AGOPS operator_compiler FullCollectGemmTask.
"""

from AGOPS.operator_compiler.base import SHTask
from AGOPS import nnrt_l as l
from AGOPS.utility import SHTensor, SHType, BufferType


class FullCollectGemmTask(object):
    """GEMM task with full-collect pattern across tiles (pingpong double-buffer).

    Each K-tile iteration (p = k%2):
    1. Load local input slice to L2_TEMP[p] (RDMA: TCM → L2)
    2. noc_all_to_all: broadcast to L2_COLLECT[p] on all tiles (WDMA: L2 → NOC_L2)
    3. copy: fill local slot in L2_COLLECT[p] (TDMA: L2 → L2)
    4. GEMM on collected data with pingpong accumulation
    5. Add: accumulate with previous result (k>0)
    6. Store final result on last K iteration

    Barrier assignments (aligned with full_collect_gemm_op.py 405-442):
      Load[k]:      sb=[p],       wb depends on k
      Broadcast[k]: sb=[2+p],     wb=[p],       inter_sb=[15], inter_wb=[13]
      Copy[k]:      sb=[4+p,6+p], wb=[2+p],     inter_wb=[15]
      GEMM[k]:      sb=[8](k=0) or [10+p](k>0), wb=[6+p]
      Add[k]:       sb=[8+p],     wb=[10+p]      (k>0 only)
      Store:        wb=[8,9,4+p_last]
    """

    def __init__(self):
        self.wbarrier = [15]
        self.sbarrier = [15]
        
        # Pingpong L2 buffer addresses (2 sets, indexed by k%2)
        self.ADDR_G0 = [0x0, 0x20000]         # G0/G4: tensor in addr
        self.ADDR_G1 = [0x10000, 0x30000]     # G2/G6: tensor out addr
        self.ADDR_G2 = [0x18000, 0x38000]     # G3/G7: store addr

    @l.function
    def compute(self, input: SHTensor, weight: SHTensor, output: SHTensor):
        """Compute GEMM with full-collect pingpong pattern.

        Args:
            input: [TILE_NUM, K // TILE_NUM // 16, M, 16] - activation data
            weight: [TILE_NUM, TILE_N_NUM, TILE_K_NUM,
                     N // TILE_NUM // TILE_N_NUM // 16,
                     K // TILE_K_NUM // 16, 16, 16] - weights
            output: [TILE_NUM, N // TILE_NUM // 16, M, 16] - result
        """
        # input: (52, 1, 128, 16)
        # weight: (52, 1, 1, 10, 1, 16, 16)
        # output: (52, 10, 128, 16)
        tile_n_num, _, nh, kh, nl, _ = weight.shape[1:]
        kh_per_tile, m, kl = input.shape[1:]

        m_tile_length = 64
        m_loop_times = m // m_tile_length

        with l.parallel([input, weight, output], axis=[0, 0, 0]) as t:
            f = t[0].reshape((kh_per_tile, m_loop_times, m_tile_length, kl)) # (1, 2, 64, 16)
            o = t[2].reshape((tile_n_num, nh, m_loop_times, m_tile_length, nl)) # (1, 10, 2, 64, 16)

            for m_idx in range(m_loop_times):
                for n_idx in l.static_range(tile_n_num):
                    f_t = f[:, m_idx:m_idx+1] # (1, 1, 64, 16)
                    w_t = t[1][n_idx:n_idx+1] # (1, 1, 10, 1, 16, 16)
                    o_t = o[n_idx:n_idx+1, :, m_idx:m_idx+1] # (1, 10, 1, 64, 16)
                    with l.core_parallel([f_t, o_t], axis=[2, 3]) as c:
                        if n_idx == 0:
                            f_k = l.load(self.ADDR_G2[0], c[0])
                            l.synchronize(f_k, sb=1, wb=self.wbarrier, head_id=6, inter_sb=13)
                            l.noc_all_to_all(self.ADDR_G0[0], f_k, 
                                         wb=1, sb=2, inter_wb=13, inter_sb=15)
                            cp = l.copy(self.ADDR_G0[0] + l.get_tile_id() * (kh * (m_tile_length // 4) * kl * 2), f_k)
                            l.synchronize(cp, wb=2, inter_wb=15, sb=3)
                        f_all = l.make_tensor_view(
                            self.ADDR_G0[0], (kh, m_tile_length // 4, kl), f_k.dtype,
                            split_from_axis=1,
                        )
                        acc = l.gemm(self.ADDR_G2[0], f_all, w_t)
                        l.synchronize(acc, wb=6, sb=8)
                        l_store = l.store(acc, self.ADDR_G2[0], c[1])
                        l.synchronize(l_store, wb=[4], sb=self.sbarrier)

    @l.function
    def compute_tile_k(self, input: SHTensor, weight: SHTensor, output: SHTensor):
        """Compute GEMM with full-collect pingpong pattern.

        Args:
            input: [TILE_NUM, K // TILE_NUM // 16, M, 16] - activation data
            weight: [TILE_NUM, TILE_N_NUM, TILE_K_NUM,
                     N // TILE_NUM // TILE_N_NUM // 16,
                     K // TILE_K_NUM // 16, 16, 16] - weights
            output: [TILE_NUM, N // TILE_NUM // 16, M, 16] - result
        """

        tile_n_num, tile_k_num, nh, kh, nl, _ = weight.shape[1:]

        fkh, m, kl = input.shape[1:]
        fkh_per_k = fkh // tile_k_num

        m_tile_length = 64
        m_loop_times = m // m_tile_length
        f_k_bytes = fkh_per_k * (m_tile_length // 4) * kl * 2  # per core slice bytes

        with l.parallel([input, weight, output], axis=[0, 0, 0]) as t:
            f = t[0].reshape((tile_k_num, fkh_per_k, m_loop_times, m_tile_length, kl))
            o = t[2].reshape((tile_n_num, nh, m_loop_times, m_tile_length, nl))

            tid = l.get_tile_id()
            l.set_barrier_semaphore(13, 52 - 1)
            l.set_barrier_semaphore(15, 52 - 1)

            for m_idx in range(m_loop_times):
                for n in l.static_range(tile_n_num):
                    for k in l.static_range(tile_k_num):
                        p = k % 2
                        f_t = f[k:k+1, :, m_idx:m_idx+1]
                        o_t = o[n:n+1, :, m_idx:m_idx+1]

                        with l.core_parallel([f_t, o_t], axis=[3, 3]) as c:
                            # 1. Load: RDMA TCM → L2_TEMP[p]
                            if k == 0 and k == tile_k_num - 1: # no pingpong
                                f_k = l.load(self.ADDR_G2[p], c[0])
                            else:
                                f_k = l.load(self.ADDR_G1[p], c[0])

                            if k == 0:
                                l.synchronize(f_k, sb=0, wb=self.wbarrier, head_id=6, inter_sb=13)
                            elif k == 1:
                                l.synchronize(f_k, sb=1, wb=4, head_id=6, inter_sb=13)
                            else:
                                l.synchronize(f_k, sb=0 + (k + 1) % 2, wb=[4 + k % 2, 8 + (k + 1) % 2], head_id=6, inter_sb=13)

                            # 2. Broadcast: noc_all_to_all to L2_COLLECT[p] (with barriers)
                            if k == 0:
                                l.noc_all_to_all(self.ADDR_G0[p], f_k,
                                             wb=0, sb=2, inter_wb=13, inter_sb=15)
                            elif k == 1:
                                l.noc_all_to_all(self.ADDR_G0[p], f_k,
                                             wb=1, sb=3, inter_wb=13, inter_sb=15)
                            else:
                                l.noc_all_to_all(self.ADDR_G0[p], f_k,
                                             wb=0 + (k + 1) % 2, sb=2 + (k + 1) % 2, inter_wb=13, inter_sb=15)

                            # 3. Copy: fill local tile's slot in L2_COLLECT[p]
                            cp = l.copy(self.ADDR_G0[p] + tid * f_k_bytes, f_k)
                            if k == 0:
                                l.synchronize(cp, wb=2, inter_wb=15, sb=[6, 4])
                            elif k == 1:
                                l.synchronize(cp, wb=3, inter_wb=15, sb=[7, 5])
                            else:
                                l.synchronize(cp, wb=2 + (k + 1) % 2,
                                              inter_wb=15,
                                              sb=[4 + (k + 1) % 2, 6 + (k + 1) % 2])

                            # 4. View: full collected feature after sync
                            f_all = l.make_tensor_view(
                                self.ADDR_G0[p], (kh, m_tile_length // 4, kl), f_k.dtype,
                                split_from_axis=1,
                            )

                            # 5. GEMM + pingpong accumulation
                            if k == 0:
                                acc = l.gemm(self.ADDR_G2[0], f_all, t[1][n][k])
                                l.synchronize(acc, wb=6, sb=8)
                            else:
                                res = l.gemm(self.ADDR_G1[p], f_all, t[1][n][k])

                                prev_acc = l.make_tensor_view(
                                    self.ADDR_G2[(k - 1) % 2], acc.shape, acc.dtype
                                )
                                acc = l.add(self.ADDR_G2[p], res, prev_acc)
                                if k == tile_k_num - 1:
                                    l.synchronize(res, wb=6 + (tile_k_num - 1) % 2, sb=10 + (tile_k_num - 1) % 2)
                                    l.synchronize(acc, wb=10 + (tile_k_num - 1) % 2, sb=8 + (tile_k_num - 1) % 2)
                                else:
                                    l.synchronize(res, wb=6 + k % 2, sb=10 + k % 2)
                                    l.synchronize(acc, wb=10 + k % 2, sb=8 + k % 2)

                            # 6. Store: last K iteration writes back to TCM
                            if k == tile_k_num - 1:
                                if k == 0: # no pingpong
                                    l.store(acc, self.ADDR_G2[0], c[1])
                                else:
                                    l_store = l.store(acc, self.ADDR_G2[p], c[1])
                                    l.synchronize(l_store, wb=[8, 9, 4 + (tile_k_num - 1) % 2], sb=self.sbarrier)

    def generate(self):
        """Generate IR for this task."""
        var_m = l.Var("m")
        TILE_NUM = 52
        K = 16 * 5 * TILE_NUM
        N = 16 * 10 * TILE_NUM
        TILE_K_NUM = 1
        TILE_N_NUM = 1

        feature = SHTensor(
            SHType.fp16, 0x5000000, BufferType.TCM,
            [TILE_NUM, K // TILE_NUM // 16, var_m, 16],
            None, name="input"
        )

        weight = SHTensor(
            SHType.fp16, 0x1000000, BufferType.TCM,
            [TILE_NUM, TILE_N_NUM, TILE_K_NUM, N // TILE_NUM //
             TILE_N_NUM // 16, K // TILE_K_NUM // 16, 16, 16],
            None, name="weight"
        )

        output_tensor = SHTensor(
            SHType.fp16, 0x6000000, BufferType.TCM,
            [TILE_NUM, N // TILE_NUM // 16, var_m, 16],
            None, name="output"
        )

        return self.compute(feature, weight, output_tensor)
        # return self.compute(feature, weight, output_tensor, _backend='ir')

if __name__ == "__main__":
    from AGOPS.nnrt_l.ir.printer import IRPrinter

    print("=== GEMM with Full Collect ===")
    task = FullCollectGemmTask()
    result = task.generate()
    result.dump_ir()
