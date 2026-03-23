from AGOPS.operator_compiler.base import SHTask
from AGOPS.utility import SHTensor

from AGOPS import nnrt_l as l

class FullCollectGemmTask(SHTask):
    
    def __init__(self,
                 name, 
                 tensor_in_list,
                 tensor_out_list, 
                 attrs, 
                 sbarrier, 
                 wbarrier, 
                 vars_address=None, 
                 work_space_list=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address, work_space_list)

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
            l.set_barrier_semaphore(13, 51)
            l.set_barrier_semaphore(14, 51)
            l.synchronize(None, 15)
            for m_idx in range(m_loop_times):
                l.synchronize(None, wb=15)
                for n_idx in l.static_range(tile_n_num):
                    f_t = f[:, m_idx:m_idx+1] # (1, 1, 64, 16)
                    w_t = t[1][n_idx:n_idx+1] # (1, 1, 10, 1, 16, 16)
                    o_t = o[n_idx:n_idx+1, :, m_idx:m_idx+1] # (1, 10, 1, 64, 16)
                    with l.core_parallel([f_t, o_t], axis=[2, 3]) as c:
                        if n_idx == 0:
                            f_k = l.load(self.ADDR_G2[0], c[0])
                            l.synchronize(f_k, sb=1, head_id=6, inter_sb=13)
                            l.noc_all_to_all(self.ADDR_G0[0], f_k, 
                                         wb=1, sb=2, inter_wb=13, inter_sb=14)
                            cp = l.copy(self.ADDR_G0[0] + l.get_tile_id() * ((m_tile_length // 4) * kl * 2), f_k)
                            l.synchronize(cp, wb=2, inter_wb=14, sb=3)
                        f_all = l.make_tensor_view(
                            self.ADDR_G0[0], (kh, m_tile_length // 4, kl), f_k.dtype,
                            split_from_axis=1,
                        )
                        acc = l.gemm(self.ADDR_G2[0], f_all, w_t)
                        l.synchronize(acc, wb=3, sb=[4])
                        l_store = l.store(acc, self.ADDR_G2[0], c[1])
                        l.synchronize(l_store, wb=[4], sb=6)
                l.synchronize(None, 15, 6)
            l.set_barrier_semaphore(13, 1)
            l.set_barrier_semaphore(14, 1)

    def lower(self):
        self.job = self.compute(self.tensor_in_list[0], self.tensor_in_list[1], self.tensor_out_list[0])
        self.job.loading_variable(self.search_vars(), self.vars_address)
        return self.job
