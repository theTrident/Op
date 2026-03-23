from AGOPS.operator_compiler.task.vector.vector_task import VecTask
from AGOPS.operator_compiler.task.vector.helper import VecSchedule, ConcatMode
from AGOPS.operator_compiler.task.vector.helper.typing import LayoutKind, SplitInfo

from AGOPS.utility import L2, Var, SHType
from AGOPS.operator_compiler.kernel import DitFusedGateAddKernel


class DitFusedGateAdd(VecTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)

    def alloc_l2(self):
        self.input_space = [i * L2.L2_GROUP_SIZE for i in range(2)]
        self.new_spcae = [(i + 2) * L2.L2_GROUP_SIZE for i in range(2)]
        self.gate_spcae = [6 * L2.L2_GROUP_SIZE]
        self.temp_spcae = [7 * L2.L2_GROUP_SIZE]
        self.output_space = [(i + 4) * L2.L2_GROUP_SIZE for i in range(2)]

    def shape_norm(self):
        s = self.tensor_in_list[0].shape
        self.tensor_in_list[0] = self.tensor_in_list[0].clone(shape=(1, s[1] * 2, s[2] // 2, s[3]))
        self.tensor_in_list[1] = self.tensor_in_list[1].clone(shape=self.tensor_in_list[0].shape)
        self.tensor_in_list[2] = self.tensor_in_list[2].clone(shape=(1, s[1] * 2, 1, s[3]))
        self.tensor_out_list[0] = self.tensor_out_list[0].clone(shape=self.tensor_in_list[0].shape)

    def get_tile_sz(self, total_sz: int):
        data_shape = self.tensor_in_list[0].shape
        data_width = self.tensor_in_list[0].ele_bytes
        total_data_sz = self.prod(data_shape[-2:]) * data_width
        if total_data_sz < total_sz:
            return total_sz // data_width // data_shape[-1]
        tile_num = 1
        cur_sz = total_data_sz
        while 1:
            cur_sz = cur_sz // 2
            if cur_sz < total_sz:
                tile_num *= 2
                return total_data_sz // tile_num // data_shape[-1] // data_width // 128 * 128
            else:
                continue

    def lower(self):
        self.job.loading_variable(self.search_vars(), self.vars_address)
        self.shape_norm()
        self.alloc_l2()
        input_shape = self.tensor_in_list[0].shape
        data_width = self.tensor_in_list[0].ele_bytes
        gate_width = self.tensor_in_list[1].ele_bytes
        sch = VecSchedule()
        tile_sz = self.get_tile_sz(2 * 32 * 1024)
        if tile_sz < self.tensor_in_list[0].shape[2]:
            t_1, addr_gen_1 = sch.tilling(self.tensor_in_list[0], 2, tile_sz)
            t_2, addr_gen_2 = sch.tilling(self.tensor_in_list[1], 2, tile_sz)
            s_1, addr_gen_3 = sch.tilling(self.tensor_out_list[0], 2, tile_sz)
            s_in_info = SplitInfo(LayoutKind.K16, [1], addr_gen=addr_gen_1, out_tile_axis=2, before_tilling=self.tensor_in_list[0].shape[2])
            s_new_info = SplitInfo(LayoutKind.K16, [1], addr_gen=addr_gen_2, addr_gen_id=1, out_tile_axis=2, before_tilling=s_in_info.before_tilling)
            s_store_info = SplitInfo(LayoutKind.K16, [1], addr_gen=addr_gen_3, out_tile_axis=2, before_tilling=self.tensor_in_list[0].shape[2])
        else:
            t_1 = self.tensor_in_list[0]
            t_2 = self.tensor_in_list[1]
            s_in_info = SplitInfo(LayoutKind.K16, [1])
            s_new_info = SplitInfo(LayoutKind.K16, [1])
            s_store_info = SplitInfo(LayoutKind.K16, [1])

        k_load_in, t_in1 = sch.load_pattern(t_1, self.input_space[0], s_in_info)
        k_load_new, t_new = sch.load_pattern(t_2, self.new_spcae[0], s_new_info)
        k_load_gate, t_gate = sch.load_pattern(self.tensor_in_list[2], self.gate_spcae[0], SplitInfo(LayoutKind.K16))
        k_pad_gate, t_pad_gate = sch.pad(t_gate, -1, 128 // gate_width, self.temp_spcae[0], fack=False)
        gate = sch.split(t_pad_gate, 1, 1)
        kt_cp_gate_list = []
        for i, t in enumerate(gate[1:]):
            kt_cp_gate_list.append(sch.copy(t, self.gate_spcae[0], 0, i + 1))

        # Get C1 value for correct core mapping (gate's C1 dimension after shape_norm)
        gate_C1 = self.tensor_in_list[2].shape[1]
        t_gate = sch.concat([t[1] for t in kt_cp_gate_list], 1, mode=ConcatMode.concat_core, core_num=gate_C1)
        _, t_gate = sch.depad(t_gate, -1, self.tensor_in_list[2].shape[-1])
        k_compute, t_compute = sch.compute(DitFusedGateAddKernel, [t_in1, t_new, t_gate], self.output_space[0])

        k_store, t_store = sch.store_pattern(t_compute, self.tensor_out_list[0].addr, s_store_info)

        k_load_gate.set_wbarrier(self.wbarrier)
        k_load_gate.set_sbarrier([1])

        k_pad_gate.set_wbarrier([k_load_gate.sbarrier[0]])
        k_pad_gate.set_sbarrier([(k_load_gate.sbarrier[0] + 1) % 14])
        for i, k in enumerate([t[0] for t in kt_cp_gate_list]):
            k.set_wbarrier([(k_pad_gate.sbarrier[0] + i) % 14])
            k.set_sbarrier([(k_pad_gate.sbarrier[0] + i + 1) % 14])

        kt_cp_gate_list[-1][0].set_sbarrier([14])

        body_pip = [k_load_in, k_load_new, k_compute, k_store]

        for i, k in enumerate(body_pip):
            k.set_wbarrier([(14 + i) % 14])
            k.set_sbarrier([(14 + i + 1) % 14])
        k_load_in.set_wbarrier([14])
        k_store.set_sbarrier([14])

        self.job._fn(k_load_gate)
        self.job._fn(k_pad_gate)
        for k in [t[0] for t in kt_cp_gate_list]:
            self.job._fn(k)
        if tile_sz < self.tensor_in_list[0].shape[2]:
            self.job.set_addr_generator(addr_gen_1)
            self.job.set_addr_generator(addr_gen_2)
            self.job.set_addr_generator(addr_gen_3)

        i = Var('i', dtype=SHType.int32)
        with self.job._for(i, 0, i < max(self.tensor_in_list[0].shape[2] // tile_sz, 1), 1):
            self.job._fn(k_load_in)
            self.job._fn(k_load_new)
            self.job._fn(k_compute)
            self.job._fn(k_store)

        self.job.scalar_wait(False, [14])
        self.job.scalar_set(self.sbarrier)

        return self.job
