import numpy as np
from AGOPS.operator_compiler.task.tensor.attention.schedule.kernel_pool import KernelPool
from AGOPS.utility import SHType, Var, BufferType
from AGOPS.operator_compiler.task.tensor.attention.schedule.buffer_manage import L2BufferManager
from AGOPS.utility import ParallelDataMap, L2, map_of_bytes_width, RemapCell
from AGOPS.operator_compiler.task.tensor.attention.helper import SplitMode, GraphMode, SideMode


def create_data_map(core_idx, cores):
    return ParallelDataMap(core_idx, cores, list(range(cores)))


def calucalte_tensor_size(shape, element_size):
    num_elements = np.prod(shape)
    return num_elements * element_size


class DMAParameterConfig(object):

    def __init__(self, addr_gens, stage_flag=0, use_batch=False, paged_prefill=False, is_stand=True, rounds=[False] * 3):
        self.addr_gens = addr_gens
        self.stage_flag = stage_flag
        self.use_batch = use_batch
        self.paged_prefill = paged_prefill
        self.is_stand = is_stand
        self.rounds = rounds


class BaseTensorGenerator(object):

    def __init__(self, i_list, o_list, remap_cell, config) -> None:
        self.i_list = i_list
        self.o_list = o_list
        self.lm = L2BufferManager()
        self.rc = remap_cell
        self.param = DMAParameterConfig(config.addr_gens, config.stage_flag, config.use_batch, config.paged_prefill, config.is_stand, config.rounds)

    def _compute_per_tile_head_dim(self, idx, need_tiling = False, is_compute = False):
        if idx < 2:
            if self.param.rounds[idx]:
                return int(self.rc.heads[idx] * self.rc.head_dim)
            elif self.param.is_stand and not need_tiling:
                return int(self.rc.heads[idx] * self.rc.head_dim)
            else:
                return self.rc.head_dim
        elif idx == 2:
            if is_compute:
                if (self.param.is_stand and self.param.rounds[0]):
                    return int(self.rc.heads[idx] * self.rc.head_dim)
                else:
                    return self.rc.head_dim
            else:
                if self.param.rounds[idx]:
                    return int(self.rc.heads[idx] * self.rc.head_dim)
                elif self.param.is_stand and (not need_tiling or self.param.rounds[0]):
                    return int(self.rc.heads[idx] * self.rc.head_dim)
                else:
                    return self.rc.head_dim
        else:
            if self.param.is_stand:
                if self.param.rounds[0] or not need_tiling:
                    return int(self.rc.heads[2] * self.rc.head_dim)
                else:
                    return self.rc.head_dim
            else:
                if self.param.rounds[0]:
                    return int(self.rc.heads[0] * self.rc.head_dim)
                else:
                    return self.rc.head_dim

    def gen_addr_gens(self, idx):
        return self.param.addr_gens[idx]

    def gen_ld_kv_idx(self, position, tcm_kv_idx_addr, var_unit):
        ten = self.i_list[position]
        shape = (var_unit,)
        data_map = ParallelDataMap(1, L2.CORE_NUM, [i for i in range(L2.CORE_NUM)])
        tcm_kv_idx = self.lm.gen_tcm_tensor(ten, '', shape, None, None, addr=tcm_kv_idx_addr, dtype=self.i_list[position].dtype)
        l2_kv_idx = self.lm.gen_l2_tensor(ten, '', 0, shape, data_map, dtype=self.i_list[position].dtype)
        return [tcm_kv_idx, l2_kv_idx]

    def gen_ld_lut_tens(self):
        tcm_ten = self.i_list[-1].clone("tcm_lut", loc=BufferType.TCM, dtype=SHType.uint8)
        l2_lut = tcm_ten.clone("l2_lut", loc=BufferType.LUT, addr=0, dtype=SHType.uint8)
        return [tcm_ten, l2_lut]

    def gen_full_collect_q_tens(self, addr_q, lid, norm_or_remain = True):
        q_ten = self.i_list[0]
        data_map = create_data_map(core_idx=1, cores=L2.CORE_NUM)
        pertile_head_dim = self._compute_per_tile_head_dim(0, need_tiling=True)
        var = self.rc.normal_vars[0] if norm_or_remain else self.rc.remain_vars[0]
        shape = (pertile_head_dim // 16, var, self.rc.c16)

        strides = self.rc.gen_q_l2_dst_strides(self.param.stage_flag, norm_or_remain)
        tensor_size = calucalte_tensor_size(shape, q_ten.ele_bytes)
        cur_q = self.lm.gen_l2_tensor(q_ten, '', addr_q, shape, data_map, strides)
        other_q = self.lm.gen_noc_tensor(q_ten, '', addr_q + lid * tensor_size // L2.CORE_NUM, shape, data_map, strides)
        return [cur_q, other_q]

    def gen_dlt_q_tens(self, loc_map, need_tiling):
        q_ten = self.i_list[0]
        data_map = create_data_map(0, L2.CORE_NUM)
        var = L2.CORE_NUM
        per_tile_head_dim = self._compute_per_tile_head_dim(0, need_tiling)
        shape = (per_tile_head_dim // self.rc.c16, var, self.rc.c16)
        # if need_tiling:
        dst_strides = [[2, var, (per_tile_head_dim // self.rc.c16), 1], [1, (per_tile_head_dim // self.rc.c16) * 2, 2, 0]]
        src_q = self.lm.gen_l2_tensor(q_ten, '', loc_map['dlt_q_i'], shape, data_map, None)
        dst_q = self.lm.gen_l2_tensor(q_ten, '', loc_map['dlt_q_o'], shape, data_map, dst_strides)
        return [src_q, dst_q]

    def gen_load_q_tens(self, addr_q, norm_or_remain = True, need_tiling = False, batch=None):
        q_ten = self.i_list[0]
        data_map = create_data_map(core_idx=1, cores=L2.CORE_NUM)
        var = self.rc.normal_vars[0] if norm_or_remain else self.rc.remain_vars[0]
        per_tile_head_dim = self._compute_per_tile_head_dim(0, need_tiling)
        shape = (per_tile_head_dim // self.rc.c16, var, self.rc.c16)
        # if need_tiling:
        src_str = self.rc.gen_q_tcm_src_strides(q_ten, self.param.stage_flag, norm_or_remain, batch=batch)
        tcm_q = self.lm.gen_tcm_tensor(q_ten,
                                       '',
                                       shape,
                                       self.param.addr_gens[0] if (need_tiling or self.param.stage_flag == 1) else None,
                                       src_str if (need_tiling or self.param.stage_flag == 1) else None,
                                       addr=0 if (need_tiling or self.param.stage_flag == 1) else q_ten.addr)
        dst_str = self.rc.gen_q_l2_dst_strides(self.param.stage_flag, norm_or_remain)
        l2_q = self.lm.gen_l2_tensor(q_ten, '', addr_q, shape, data_map, dst_str)
        return [tcm_q, l2_q]

    def gen_load_mask_tens(self, mask_addr, norm_or_remain = True, need_tiling = False, head_mask_diff = True):
        mask_ten = self.i_list[3]
        if need_tiling or not (head_mask_diff):
            var = self.rc.normal_vars[0] if norm_or_remain else self.rc.remain_vars[0]
            shape = (var, self.rc.var_list[2])
        else:
            shape = (int(np.ceil(self.rc.heads[0])), self.rc.var_list[0], self.rc.var_list[2])
        data_map = create_data_map(core_idx=0, cores=L2.CORE_NUM)
        tcm_mask = self.lm.gen_tcm_tensor(mask_ten,
                                          '',
                                          shape,
                                          self.param.addr_gens[3] if need_tiling else None,
                                          None,
                                          addr=0 if need_tiling else mask_ten.addr)
        dst_str = self.rc.gen_mask_l2_dst_strides(self.param.stage_flag, norm_or_remain, need_tiling)
        l2_mask = self.lm.gen_l2_tensor(mask_ten, '', mask_addr, shape, data_map, dst_str)
        return [tcm_mask, l2_mask]

    def gen_load_k_tens(self, k_addr, norm_or_remain = True, need_tiling = False, dynamic_len = None, need_idx = True):
        k_ten = self.i_list[1]
        if self.param.stage_flag == 0:
            var = self.rc.normal_vars[1] if norm_or_remain else self.rc.remain_vars[1]
        else:
            var = dynamic_len
        per_tile_head_dim = self._compute_per_tile_head_dim(1, need_tiling)
        shape = (var // 16, per_tile_head_dim // 16, 16, 16)
        if need_idx:
            src_str = self.rc.gen_k_tcm_src_strides(self.param.stage_flag, norm_or_remain, self.param.paged_prefill, var)
        else:
            src_str = self.rc.gen_k_tcm_src_transpose_strides(self.rc.var_list[1], self.param.stage_flag, norm_or_remain, var)
        data_map = create_data_map(2, L2.CORE_NUM)
        tcm_k = self.lm.gen_tcm_tensor(k_ten,
                                       '',
                                       shape,
                                       self.param.addr_gens[1] if need_tiling else None,
                                       src_str if (need_tiling or self.param.paged_prefill) else None,
                                       addr=0 if (need_tiling or self.param.paged_prefill) else k_ten.addr)
        dst_str = self.rc.gen_k_l2_dst_strides(self.param.stage_flag, norm_or_remain, need_tiling, dynamic_var=var)
        l2_k = self.lm.gen_l2_tensor(k_ten, 'l2_k', k_addr, shape, data_map, dst_str, dtype=self.i_list[0].dtype)
        return [tcm_k, l2_k]

    def gen_load_v_tens(self, v_addr, norm_or_remain = True, need_tiling = False, dynamic_len=None, need_idx = True):
        v_ten = self.i_list[2]
        if self.param.stage_flag == 0:
            var = self.rc.normal_vars[2] if norm_or_remain else self.rc.remain_vars[2]
        else:
            var = dynamic_len * 16
        per_tile_head_dim = self._compute_per_tile_head_dim(2, need_tiling)
        shape = (var // 16, per_tile_head_dim // 16, 16, 16)

        src_str = self.rc.gen_v_tcm_src_strides(self.param.stage_flag, norm_or_remain, True, dynamic_len) if (need_tiling or
                                                                                                              self.param.paged_prefill) else None
        data_map = create_data_map(2, L2.CORE_NUM)
        tcm_v = self.lm.gen_tcm_tensor(v_ten,
                                       '',
                                       shape,
                                       self.param.addr_gens[2] if need_tiling else None,
                                       src_str if need_tiling else None,
                                       addr=0 if (need_tiling or self.param.paged_prefill) else v_ten.addr)
        if need_idx:
            dst_str = self.rc.gen_v_l2_dst_strides(self.param.stage_flag, norm_or_remain, dynamic_len)
        else:
            dst_str = self.rc.gen_v_l2_no_transpose_dst_strides(norm_or_remain)
        l2_v = self.lm.gen_l2_tensor(v_ten, 'l2_v', v_addr, shape, data_map, dst_str, dtype=self.o_list[0].dtype)
        return [tcm_v, l2_v]

    def gen_mm1_tens(self, buffer, norm_or_remain_list, need_tiling = False, o_dtype=SHType.fp32, auto_weight=True, dynamic_len=None):
        f_addr = buffer['ifeature_mm_1']
        w_addr = buffer['weight_mm_1']
        o_addr = buffer['ofeature_mm_1']
        ten = self.i_list[0]
        var0 = self.rc.normal_vars[0] if norm_or_remain_list[0] else self.rc.remain_vars[0]
        if self.param.stage_flag == 0:
            var1 = self.rc.normal_vars[1] if norm_or_remain_list[1] else self.rc.remain_vars[1]
        else:
            var1 = dynamic_len
            var0 = 16

        f_shape = (self.rc.head_dim // 16, var0, 16)
        w_shape = (var1 // 16, self.rc.head_dim // 16, 16, 16)
        o_shape = (var1 // 16, var0, 16)

        feature_data_map = create_data_map(1, L2.CORE_NUM)
        wt_data_map = create_data_map(2, L2.CORE_NUM)
        res = []
        if not need_tiling:
            if_size = self.rc.head_dim * var0 * ten.ele_bytes // L2.CORE_NUM
            of_size = var1 * map_of_bytes_width[o_dtype] * var0 // L2.CORE_NUM
            w_size = self.rc.head_dim * var1 * ten.ele_bytes // L2.CORE_NUM
            for i in range(int(np.ceil(self.rc.heads[0]))):
                f = self.lm.gen_l2_tensor(ten, '', f_addr + i * if_size, f_shape, feature_data_map)
                if auto_weight:
                    w = self.lm.gen_l2_tensor(ten, '', w_addr + i * w_size, w_shape, wt_data_map)
                else:
                    w = self.lm.gen_weight_tensor(ten, '', w_shape, dtype=ten.dtype)
                o = self.lm.gen_l2_tensor(ten, ' ', o_addr + i * of_size, o_shape, feature_data_map, dtype=o_dtype)
                res.append([f, w, o])
        return res

    def gen_softmax_kn(self, loc_map, norm_or_remain, scalar=1.0, dynamic_len=None):
        if self.param.stage_flag == 0:
            lhs_addr = loc_map['softmax_src']
        else:
            lhs_addr = loc_map['softmax_src']
        rhs_addr = loc_map['mask_addr']
        o_addr = loc_map['softmax_dst']
        ten = self.i_list[3]
        if self.param.stage_flag == 0:
            var = self.rc.normal_vars[0] if norm_or_remain else self.rc.remain_vars[0]
            shape = (var, self.rc.var_list[1])
        else:
            var = 1
            shape = (var, dynamic_len)
        if self.param.stage_flag == 0:
            rhs_str = self.rc.gen_mask_src_strides(self.param.stage_flag, norm_or_remain)
            data_map = create_data_map(0, L2.CORE_NUM)
        else:
            rhs_str = None
            data_map = create_data_map(0, 1)
        lhs_str = None
        lhs = self.lm.gen_l2_tensor(ten, '', lhs_addr, shape, data_map, strides=lhs_str, dtype=SHType.fp32)
        rhs = self.lm.gen_l2_tensor(ten, '', rhs_addr, shape, data_map, strides=rhs_str, dtype=self.i_list[3].dtype)
        scalar_tensor = self.lm.gen_scalar_tensor(ten, 'scalar', scalar=float(1 / np.sqrt(self.rc.head_dim)))
        dst_str = self.rc.gen_mulsadd_src_strides(self.param.stage_flag, [norm_or_remain, True], self.o_list[0].dtype, dynamic_len)
        if self.param.stage_flag == 1:
            dst_str = None
        o = self.lm.gen_l2_tensor(ten, ' ', o_addr, shape, data_map, strides=dst_str, dtype=self.o_list[0].dtype)
        return [lhs, scalar_tensor, rhs, o]

    def gen_vv_tens(self, i_addr, o_addr, i_dtype):
        ten = self.i_list[0]
        softmax_iter = Var('softmax_iter', dtype=SHType.uint32)
        shape = (L2.CORE_NUM, self.rc.var_list[1])
        data_map = create_data_map(0, L2.CORE_NUM)
        f = self.lm.gen_l2_tensor(ten, '', i_addr + softmax_iter * self.rc.var_list[1] * map_of_bytes_width[i_dtype], shape, data_map, dtype=i_dtype)

        o = self.lm.gen_l2_tensor(ten, ' ', o_addr, shape, data_map, dtype=SHType.fp32)
        return [f, o]

    def gen_vvv_tens(self, lhs_addr, rhs_addr, o_addr, i_dtype, o_dtype, dst_strides=None):
        softmax_iter = Var('softmax_iter', dtype=SHType.uint32)
        ten = self.i_list[0]
        shape = (L2.CORE_NUM, self.rc.var_list[1])
        data_map = create_data_map(0, L2.CORE_NUM)
        lhs = self.lm.gen_l2_tensor(ten, '', lhs_addr, shape, data_map, dtype=i_dtype[0])
        rhs = self.lm.gen_l2_tensor(ten,
                                    '',
                                    rhs_addr + softmax_iter * self.rc.var_list[1] * map_of_bytes_width[i_dtype[1]],
                                    shape,
                                    data_map,
                                    dtype=i_dtype[1])
        o = self.lm.gen_l2_tensor(ten,
                                  ' ',
                                  o_addr + softmax_iter * self.rc.var_list[1] * map_of_bytes_width[o_dtype],
                                  shape,
                                  data_map,
                                  strides=dst_strides,
                                  dtype=o_dtype)
        return [lhs, rhs, o]

    def gen_add_tens(self, lhs_addr, rhs_addr, o_addr, norm_or_remain, need_tiling, is_last):
        per_tile_head_dim = self._compute_per_tile_head_dim(3, need_tiling)
        ten = self.i_list[0]
        var = self.rc.normal_vars[0] if norm_or_remain else self.rc.remain_vars[0]
        shape = (per_tile_head_dim // 16, var, 16)
        data_map = create_data_map(1, L2.CORE_NUM)
        lhs = self.lm.gen_l2_tensor(ten, '', lhs_addr, shape, data_map, dtype=SHType.fp32)
        rhs = self.lm.gen_l2_tensor(ten, '', rhs_addr, shape, data_map, dtype=SHType.fp32)
        o = self.lm.gen_l2_tensor(ten, ' ', o_addr, shape, data_map, dtype=self.o_list[0].dtype if is_last else SHType.fp32)
        return [lhs, rhs, o]

    def gen_pad_depad_tens(self, i_addr, o_addr, norm_or_remain, depad_or_pad, valid_len):
        ten = self.i_list[0]
        var = self.rc.normal_vars[0] // L2.CORE_NUM if norm_or_remain else self.rc.remain_vars[0] // L2.CORE_NUM
        if depad_or_pad:
            src_shape = (var, self.rc.var_list[1])
            dst_shape = (var, valid_len)
        else:
            src_shape = (var, valid_len)
            dst_shape = (var, self.rc.var_list[1])
        data_map = create_data_map(0, L2.CORE_NUM)
        i_ten = self.lm.gen_l2_tensor(ten, '', i_addr, src_shape, data_map, strides=None)
        o_ten = self.lm.gen_l2_tensor(ten, ' ', o_addr, dst_shape, data_map, strides=None)
        return [i_ten, o_ten]

    def gen_mm2_tens(self, buffer, norm_or_remain_list, need_tiling = False, partition = 1, dynamic_var=None, batch_no=None):
        f_addr = buffer['ifeature_mm_2']
        w_addr = buffer['V_addr']
        o_addr = buffer['ofeature_mm_2']
        ten = self.o_list[0]
        per_tile_head_dim = self._compute_per_tile_head_dim(2, need_tiling, is_compute=True)
        if self.param.stage_flag == 0:
            var0 = self.rc.normal_vars[0] if norm_or_remain_list[0] else self.rc.remain_vars[0]
            var1 = self.rc.normal_vars[2] if norm_or_remain_list[1] else self.rc.remain_vars[2]
        else:
            var0 = L2.CORE_NUM
            if partition != -1:
                var1 = dynamic_var
                per_tile_head_dim = per_tile_head_dim // partition
        f_shape = (var1 // 16, var0, 16)
        w_shape = (per_tile_head_dim // 16, var1 // 16, 16, 16)
        o_shape = (per_tile_head_dim // 16, var0, 16)
        feature_data_map = create_data_map(1, L2.CORE_NUM)
        wt_data_map = create_data_map(2, L2.CORE_NUM)
        res = []
        if self.param.stage_flag == 0:
            if not need_tiling:
                if_size = var0 * var1 * ten.ele_bytes // L2.CORE_NUM
                of_size = var0 * ten.ele_bytes * self.rc.head_dim // L2.CORE_NUM
                w_size = self.rc.head_dim * var1 * ten.ele_bytes // L2.CORE_NUM
                if not self.param.is_stand:
                    w_size = 0
                for i in range(int(np.ceil(self.rc.heads[0]))):
                    f = self.lm.gen_l2_tensor(ten, '', f_addr + i * if_size, f_shape, feature_data_map)
                    w = self.lm.gen_l2_tensor(ten, '', w_addr + i * w_size, w_shape, wt_data_map)
                    o = self.lm.gen_l2_tensor(ten, ' ', o_addr + i * of_size, o_shape, feature_data_map)
                    res.append([f, w, o])
                return res
        else:
            o_addr = buffer['ofeature_mm_2'] + batch_no * 16 * self.rc.o_size[0]
            o_str = self.rc.gen_mm2_dst_strides(per_tile_head_dim)
            f = self.lm.gen_l2_tensor(ten, '', f_addr, f_shape, feature_data_map)
            w = self.lm.gen_l2_tensor(ten, '', w_addr, w_shape, wt_data_map)
            o = self.lm.gen_l2_tensor(ten, ' ', o_addr, o_shape, feature_data_map, strides=o_str)
            return [f, w, o]

    def gen_all2all_trans_k_tens(self, need_tiling = False, batch_no=0, need_noc=False):
        per_tile_head_dim = self._compute_per_tile_head_dim(1, need_tiling)
        src_shape = (per_tile_head_dim // 16, self.rc.var_list[0] // 16, 16, 16)
        dst_shape = (self.rc.var_list[0] // 16, per_tile_head_dim // 16, 16, 16)
        src_strides = None
        src_addr = batch_no * self.rc.var_list[1] * self.rc.i_size[1] * self.rc.c16 + self.i_list[1].addr
        f = self.lm.gen_tcm_tensor(self.i_list[1], '', src_shape, None, src_strides, addr=src_addr)
        dst_strides = self.rc.gen_k_tcm2tcm_strides(mode='dst')
        lid = Var('lid', dtype=SHType.int32)
        offset = self.rc.var_list[0] * self.rc.i_size[0] * self.rc.head_dim + lid * per_tile_head_dim * 16 * self.rc.i_size[1]
        dst_loc = BufferType.NOC_TCM if need_noc else BufferType.TCM
        w = self.lm.gen_tcm_tensor(self.o_list[1], '', dst_shape, None, dst_strides, addr=self.o_list[1].addr + offset, loc=dst_loc)
        return [f, w]

    def gen_all2all_trans_q_tens(self, need_tiling = False, batch_no=0, need_noc=False):
        per_tile_head_dim = self._compute_per_tile_head_dim(1, need_tiling)
        shape = (per_tile_head_dim // 16, self.rc.var_list[0], 16)
        src_strides = None
        src_addr = batch_no * self.rc.var_list[0] * self.rc.i_size[0] * self.rc.c16 + self.i_list[0].addr
        f = self.lm.gen_tcm_tensor(self.i_list[0], '', shape, None, src_strides, addr=src_addr)
        dst_strides = None
        lid = Var('lid', dtype=SHType.int32)
        offset = lid * per_tile_head_dim * self.rc.var_list[0] * self.rc.i_size[0]
        dst_loc = BufferType.NOC_TCM if need_noc else BufferType.TCM
        w = self.lm.gen_tcm_tensor(self.o_list[1], '', shape, None, dst_strides, addr=self.o_list[1].addr + offset, loc=dst_loc)
        return [f, w]

    def gen_noc_q_tens(self, buffer, norm_or_remain = True, round_idx = 0):
        q_ten = self.i_list[0]
        data_map = create_data_map(core_idx=1, cores=L2.CORE_NUM)
        pertile_head_dim = self._compute_per_tile_head_dim(0, False)
        var = self.rc.normal_vars[0] if norm_or_remain else self.rc.remain_vars[0]
        shape = (pertile_head_dim // 16, var, self.rc.c16)
        strides = self.rc.gen_q_l2_dst_strides(self.param.stage_flag, norm_or_remain)
        cur_q = self.lm.gen_l2_tensor(q_ten, '', buffer['Q_addr'] + L2.L2_GROUP_SIZE * round_idx, shape, data_map, strides)
        other_q = self.lm.gen_noc_tensor(q_ten, '', buffer['noc_Q_addr'] + L2.L2_GROUP_SIZE * round_idx, shape, data_map, strides)
        return [cur_q, other_q]

    def gen_noc_q_kn(self, buffer, norm_or_remain = True, round_idx = 0):
        q_ten = self.i_list[0]
        data_map = create_data_map(core_idx=1, cores=L2.CORE_NUM)
        pertile_head_dim = self._compute_per_tile_head_dim(0, False)
        var = self.rc.normal_vars[0] if norm_or_remain else self.rc.remain_vars[0]
        shape = (pertile_head_dim // 16, var, self.rc.c16)
        strides = self.rc.gen_q_l2_dst_strides(self.param.stage_flag, norm_or_remain)
        cur_idx = (buffer['Q_addr'] // L2.L2_GROUP_SIZE + round_idx) % L2.L2_GROUP_NUM
        other_idx = (buffer['Q_addr'] // L2.L2_GROUP_SIZE + round_idx + 1) % L2.L2_GROUP_NUM
        cur_q = self.lm.gen_l2_tensor(q_ten, '', L2.L2_GROUP_SIZE * cur_idx, shape, data_map, strides)
        other_q = self.lm.gen_noc_tensor(q_ten, '', L2.L2_GROUP_SIZE * other_idx, shape, data_map, strides)
        return [cur_q, other_q]

    def gen_mv_q_tens(self, buffer, norm_or_remain = True):
        q_ten = self.i_list[0]
        data_map = create_data_map(core_idx=1, cores=L2.CORE_NUM)
        pertile_head_dim = self._compute_per_tile_head_dim(0, False)
        var = (self.rc.normal_vars[0] if norm_or_remain else self.rc.remain_vars[0]) // L2.CORE_NUM
        round_times = int(1 / self.rc.heads[0])
        shape = (pertile_head_dim * (round_times - 1) // 16, var, self.rc.c16)
        if round_times > 1:
            src_strides = self.rc.gen_mv_q_src_strides(norm_or_remain)
        else:
            src_strides = None
        dst_strides = None
        cur_q = self.lm.gen_l2_tensor(q_ten, '', buffer['dlt_q_i'], shape, data_map, src_strides)
        dst_addr = var * pertile_head_dim * q_ten.ele_bytes + buffer['Q_addr']
        other_q = self.lm.gen_l2_tensor(q_ten, '', dst_addr, shape, data_map, dst_strides)
        return [cur_q, other_q]

    def gen_noc_k_tens(self,
                       buffer,
                       norm_or_remain = True,
                       round_idx = 0,
                       need_tiling = False,
                       dynamic_var=None,
                       k_or_v = True):
        k_ten = self.i_list[1]
        data_map = create_data_map(core_idx=2, cores=L2.CORE_NUM)
        pertile_head_dim = self._compute_per_tile_head_dim(1, need_tiling)
        if self.param.stage_flag == 0:
            var = self.rc.normal_vars[1] if norm_or_remain else self.rc.remain_vars[1]
        else:
            var = dynamic_var
        shape = (var // 16, pertile_head_dim // 16, self.rc.c16, self.rc.c16)
        if k_or_v:
            cur_addr = buffer['K_addr'] + round_idx * L2.L2_GROUP_SIZE
            other_addr = buffer['noc_K_addr'] + round_idx * L2.L2_GROUP_SIZE
        else:
            cur_addr = buffer['V_addr'] + round_idx * L2.L2_GROUP_SIZE
            other_addr = buffer['noc_V_addr'] + round_idx * L2.L2_GROUP_SIZE
        strides = self.rc.gen_k_l2_dst_strides(self.param.stage_flag, norm_or_remain, need_tiling, dynamic_var=dynamic_var)
        cur_k = self.lm.gen_l2_tensor(k_ten, '', cur_addr, shape, data_map, strides, dtype=self.i_list[0].dtype)
        other_k = self.lm.gen_noc_tensor(k_ten, '', other_addr, shape, data_map, strides, dtype=self.i_list[0].dtype)
        return [cur_k, other_k]

    def gen_mv_k_tens(self, buffer, norm_or_remain = True, dynamic_var=None, k_or_v = True):
        k_ten = self.i_list[1]
        data_map = create_data_map(core_idx=2, cores=L2.CORE_NUM)
        if self.param.stage_flag == 0:
            var = self.rc.normal_vars[1] if norm_or_remain else self.rc.remain_vars[1]
        else:
            var = dynamic_var
        shape = (var // 16, self.rc.head_dim // 16, self.rc.c16, self.rc.c16)
        if k_or_v:
            addr = buffer['K_addr']
            strides = self.rc.gen_k_l2_src_strides(self.param.stage_flag, norm_or_remain, dynamic_var=dynamic_var)
        else:
            strides = self.rc.gen_v_l2_src_strides(self.param.stage_flag, norm_or_remain, dynamic_var)
            addr = buffer['V_addr']
        cur_k = self.lm.gen_l2_tensor(k_ten, '', addr, shape, data_map, strides, dtype=self.i_list[0].dtype)
        other_k = self.lm.gen_weight_tensor(k_ten, '', shape, self.i_list[0].dtype)
        return [cur_k, other_k]

    def gen_mv_wt_tens(self, buffer, norm_or_remain = True):
        k_ten = self.i_list[1]
        data_map = create_data_map(core_idx=2, cores=L2.CORE_NUM)
        var = self.rc.normal_vars[1] if norm_or_remain else self.rc.remain_vars[1]
        shape = (var // 16, self.rc.head_dim // 16, 4, self.rc.c16)
        src_addr = buffer['K_addr']
        dst_addr = 5 * L2.L2_GROUP_SIZE
        strides = [[int(self.rc.head_dim * self.rc.heads[1]) // 2, 2, var // 16, 1],
                   [1, L2.L2_GROUP_SIZE // L2.DLT_UNITS, int(self.rc.head_dim * self.rc.heads[1]) // 2, 0]]
        cur_k = self.lm.gen_l2_tensor(k_ten, '', src_addr, shape, data_map, strides, dtype=self.i_list[0].dtype)
        other_k = self.lm.gen_l2_tensor(k_ten, '', dst_addr, shape, data_map, None, dtype=self.i_list[0].dtype)
        return [cur_k, other_k]

    def gen_store_tens(self, o_addr, norm_or_remain = True, need_tiling = False, batch=None):

        o_ten = self.o_list[0]
        var = self.rc.normal_vars[0] if norm_or_remain else self.rc.remain_vars[0]
        per_tile_head_dim = self._compute_per_tile_head_dim(3, need_tiling)
        shape = (per_tile_head_dim // self.rc.c16, var, self.rc.c16)

        src_str = self.rc.gen_out_src_strides(self.param.stage_flag, norm_or_remain, need_tiling)
        data_map = create_data_map(1, L2.CORE_NUM)

        dst_str = self.rc.gen_out_tcm_dst_strides(self.param.stage_flag, norm_or_remain, batch)
        l2_o = self.lm.gen_l2_tensor(o_ten, 'l2_o', o_addr, shape, data_map, src_str)
        tcm_o = self.lm.gen_tcm_tensor(o_ten,
                                       '',
                                       shape,
                                       self.param.addr_gens[-1] if (need_tiling or self.param.stage_flag == 1) else None,
                                       dst_str if (need_tiling or self.param.stage_flag == 1) else None,
                                       addr=0 if (need_tiling or self.param.stage_flag == 1) else o_ten.addr)
        return [l2_o, tcm_o]

    def gen_softmax_tens(self,
                         buffer,
                         lhs_dtype,
                         norm_or_remain_list,
                         need_tiling = False,
                         scalar=1.0,
                         dirt_mask = False,
                         dynamic_len=None,
                         batch_no=None):
        if self.param.stage_flag == 0:
            lhs_base_addr = buffer['ofeature_mm_1']
        else:
            lhs_base_addr = buffer['ofeature_mm_1'] + batch_no * 16 * map_of_bytes_width[lhs_dtype]
        rhs_base_addr = buffer['mask_addr']
        o_base_addr = buffer['softmax_dst']
        ten = self.i_list[3]
        if self.param.stage_flag == 0:
            var = self.rc.normal_vars[0] if norm_or_remain_list[0] else self.rc.remain_vars[0]
            shape = (var, self.rc.var_list[1])
        else:
            var = L2.CORE_NUM
            shape = (var, dynamic_len)
        data_map = create_data_map(0, L2.CORE_NUM)
        res = []
        if not need_tiling:
            size = var * self.rc.var_list[1] // L2.CORE_NUM
            for i in range(int(np.ceil(self.rc.heads[0]))):
                lhs_str = self.rc.gen_mulsadd_src_strides(self.param.stage_flag, norm_or_remain_list, lhs_dtype, dynamic_len)
                lhs_addr = lhs_base_addr + i * size * map_of_bytes_width[lhs_dtype]
                o_addr = o_base_addr + i * size * self.o_list[0].ele_bytes
                if dirt_mask and self.param.stage_flag == 0:
                    rhs_str = self.rc.gen_mask_src_strides(0, True)
                    # lhs_addr = lhs_base_addr
                    # o_addr = o_base_addr
                else:
                    rhs_str = None
                rhs_addr = rhs_base_addr
                lhs = self.lm.gen_l2_tensor(ten, '', lhs_addr, shape, data_map, strides=lhs_str, dtype=lhs_dtype)
                rhs = self.lm.gen_l2_tensor(ten, '', rhs_addr, shape, data_map, strides=rhs_str, dtype=self.i_list[3].dtype)
                scalar_tensor = self.lm.gen_scalar_tensor(ten, 'scalar', scalar=scalar)
                dst_str = self.rc.gen_mulsadd_src_strides(self.param.stage_flag, norm_or_remain_list, self.o_list[0].dtype, dynamic_len)
                if self.param.stage_flag == 1:
                    dst_str = None
                o = self.lm.gen_l2_tensor(ten, ' ', o_addr, shape, data_map, strides=dst_str, dtype=self.o_list[0].dtype)
                res.append([lhs, scalar_tensor, rhs, o])
        else:
            strides = self.rc.gen_mulsadd_src_strides(self.param.stage_flag, norm_or_remain_list, self.i_list[0].dtype, dynamic_len)
            lhs = self.lm.gen_l2_tensor(ten, '', lhs_base_addr, shape, data_map, strides=None, dtype=self.i_list[0].dtype)
            o = self.lm.gen_l2_tensor(ten, ' ', o_base_addr, shape, data_map, strides=strides, dtype=self.o_list[0].dtype)
            res.append([lhs, o])
        return res

    def gen_mask(self, l2_buffer, cur_kv_len, core_id = 0):
        l2_addr = l2_buffer['mask_addr'] + core_id * L2.L2_SIZE
        ten = self.i_list[3]
        shape = (1, ((cur_kv_len * 16) + 63) / 64 * 64)
        data_map = ParallelDataMap(1, L2.CORE_NUM, [i for i in range(L2.CORE_NUM)])
        nop = self.lm.gen_l2_tensor(
            ten,
            'nop',
            l2_addr,
            shape,
            data_map,
        )
        l2_mask = self.lm.gen_l2_tensor(
            ten,
            'l2_mask_',
            l2_addr,
            shape,
            data_map,
        )
        return [nop, l2_mask]

    def gen_mm1_kn(self, buffer, norm_or_remain_list, dynamic_len = None, batch_no = None):
        f_addr = buffer['ifeature_mm_1']
        o_addr = buffer['ofeature_mm_1']
        w_addr = buffer['weight_mm_1']

        ten = self.i_list[0]
        if self.param.stage_flag == 0:
            var0 = self.rc.remain_vars[0] if norm_or_remain_list[0] else self.rc.normal_vars[0]
            var1 = self.rc.remain_vars[1] if norm_or_remain_list[1] else self.rc.normal_vars[1]
        else:
            var0 = 1
            var1 = dynamic_len
            f_addr = buffer['ifeature_mm_1'] + batch_no * int(self.rc.head_dim * self.rc.heads[0]) * self.rc.i_size[0]

        f_shape = (int(self.rc.head_dim * self.rc.heads[0]) // 16, var0, 16)
        w_shape = (var1 // 16, int(self.rc.head_dim * self.rc.heads[0]) // 16, 16, 16)
        o_shape = (var1 // 16, var0, 16)

        if self.param.stage_flag == 0:
            feature_data_map = create_data_map(1, L2.CORE_NUM)
        else:
            feature_data_map = create_data_map(0, 1)
        wt_data_map = create_data_map(2, L2.CORE_NUM)
        f = self.lm.gen_l2_tensor(ten, ' ', f_addr, f_shape, feature_data_map)
        w = self.lm.gen_l2_tensor(ten, ' ', w_addr, w_shape, wt_data_map)
        if self.param.stage_flag == 0:
            dst_str = self.rc.gen_mm_dst_strides(map_of_bytes_width[SHType.fp32], 0, norm_or_remain_list)
        else:
            dst_str = None
        o = self.lm.gen_l2_tensor(ten, ' ', o_addr, o_shape, feature_data_map, dst_str, dtype=SHType.fp32)
        return [f, w, o]

    def gen_mm2_kn(self, buffer, norm_or_remain_list, dynamic_len = None, batch_no = None):
        f_addr = buffer['ifeature_mm_2']
        o_addr = buffer['ofeature_mm_2']
        w_addr = buffer['V_addr']

        ten = self.i_list[0]
        if self.param.stage_flag == 0:
            var0 = self.rc.normal_vars[0] if norm_or_remain_list[0] else self.rc.remain_vars[0]
            var1 = self.rc.normal_vars[1] if norm_or_remain_list[1] else self.rc.remain_vars[1]
        else:
            var0 = 1
            var1 = dynamic_len
            o_addr = buffer['ofeature_mm_2'] + batch_no * self.rc.c16 * self.rc.o_size[0]

        f_shape = (var1 // 16, var0, 16)
        w_shape = (int(self.rc.head_dim * self.rc.heads[0]) // 16, var1 // 16, 16, 16)
        o_shape = (int(self.rc.head_dim * self.rc.heads[0]) // 16, var0, 16)

        feature_data_map = create_data_map(1, L2.CORE_NUM)
        wt_data_map = create_data_map(2, L2.CORE_NUM)
        f = self.lm.gen_l2_tensor(ten, ' ', f_addr, f_shape, feature_data_map)
        w = self.lm.gen_l2_tensor(ten, ' ', w_addr, w_shape, wt_data_map)
        if self.param.stage_flag == 1:
            w1 = int(self.rc.head_dim * self.rc.heads[2])
            dst_strides = [[1, 1, w1 // 16, 1], [1, 0, 4, 0]]
        else:
            dst_strides = None
        o = self.lm.gen_l2_tensor(ten, ' ', o_addr, o_shape, feature_data_map, strides=dst_strides)
        return [f, w, o]

    def gen_mulsadd_tens(self, loc_map, norm_or_remain, scalar=1.0, dynamic_len=None):
        if self.param.stage_flag == 0:
            lhs_addr = loc_map['mulsadd_a']
        else:
            lhs_addr = loc_map['mulsadd_a']
        rhs_addr = loc_map['mask_addr']
        o_addr = loc_map['mulsadd_c']
        ten = self.i_list[3]
        if self.param.stage_flag == 0:
            var = self.rc.normal_vars[0] if norm_or_remain else self.rc.remain_vars[0]
            rhs_str = self.rc.gen_mask_src_strides(0, True)
            shape = (var, self.rc.var_list[1])
            data_map = create_data_map(0, L2.CORE_NUM)
        else:
            var = 1
            rhs_str = None
            shape = (var, dynamic_len)
            data_map = create_data_map(0, 1)
        lhs_str = None
        lhs = self.lm.gen_l2_tensor(ten, '', lhs_addr, shape, data_map, strides=lhs_str, dtype=SHType.fp32)
        rhs = self.lm.gen_l2_tensor(ten, '', rhs_addr, shape, data_map, strides=rhs_str, dtype=self.i_list[3].dtype)
        scalar_tensor = self.lm.gen_scalar_tensor(ten, 'scalar', scalar=float(1 / np.sqrt(self.rc.head_dim)))
        o = self.lm.gen_l2_tensor(ten, ' ', o_addr, shape, data_map, dtype=SHType.fp32)
        return [lhs, rhs, scalar_tensor, o]

    def gen_reducemax_tens(self, loc_map, pp_iter, dynamic_len=None):
        if self.param.stage_flag == 0:
            i_addr = loc_map['reducemax_i'] + pp_iter * self.rc.var_list[1] * 4
        else:
            i_addr = loc_map['reducemax_i']
        o_addr = loc_map['reducemax_o']
        ten = self.i_list[3]
        if self.param.stage_flag == 0:
            i_shape = (L2.CORE_NUM, self.rc.var_list[1])
            o_shape = (L2.CORE_NUM, 1)
            data_map = create_data_map(0, L2.CORE_NUM)
        else:
            i_shape = (1, dynamic_len)
            o_shape = (1, 1)
            data_map = create_data_map(0, 1)
        i_tensor = self.lm.gen_l2_tensor(ten, '', i_addr, i_shape, data_map, dtype=SHType.fp32)
        o_tensor = self.lm.gen_l2_tensor(ten, ' ', o_addr, o_shape, data_map, dtype=SHType.fp32)
        return [i_tensor, o_tensor]

    def gen_p1_tens(self, loc_map, pp_iter, dynamic_len=None, batch_no=None):
        if self.param.stage_flag == 0:
            i_addr = loc_map['p1_i'] + pp_iter * self.rc.var_list[1] * 4
        else:
            i_addr = loc_map['p1_i']
        o_addr = loc_map['p1_o']
        ten = self.i_list[3]
        if self.param.stage_flag == 0:
            shape = (L2.CORE_NUM, self.rc.var_list[1])
            data_map = create_data_map(0, L2.CORE_NUM)
        else:
            shape = (1, dynamic_len)
            data_map = create_data_map(0, 1)
        i_tensor = self.lm.gen_l2_tensor(ten, '', i_addr, shape, data_map, dtype=SHType.fp32)
        o_tensor = self.lm.gen_l2_tensor(ten, ' ', o_addr, shape, data_map, dtype=SHType.fp32)
        return [i_tensor, o_tensor]

    def gen_mul_tens(self, loc_map, pp_iter, norm_or_remain, dynamic_len=None, batch_no=None):
        lhs_addr = loc_map['mul_a']
        if self.param.stage_flag == 0:
            rhs_addr = loc_map['mul_b'] + pp_iter * self.rc.var_list[1] * map_of_bytes_width[SHType.fp32]
            o_addr = loc_map['mul_o'] + self.rc.c16 * 2 * pp_iter
        else:
            rhs_addr = loc_map['mul_b']
            o_addr = loc_map['mul_o']
        ten = self.i_list[3]
        if self.param.stage_flag == 0:
            shape = (L2.CORE_NUM, self.rc.var_list[1])
            str1 = (self.rc.normal_vars[0] // L2.CORE_NUM) if norm_or_remain else (self.rc.remain_vars[0] // L2.CORE_NUM)
            data_map = create_data_map(0, L2.CORE_NUM)
            dst_str = [[1, self.rc.var_list[1] // 16, 1, 1], [1, str1, 0, 0]]
        else:
            shape = (1, dynamic_len)
            data_map = create_data_map(0, 1)
            dst_str = None
        lhs_tensor = self.lm.gen_l2_tensor(ten, '', lhs_addr, shape, data_map, dtype=SHType.fp32)
        rhs_tensor = self.lm.gen_l2_tensor(ten, '', rhs_addr, shape, data_map, dtype=SHType.fp32)
        o_tensor = self.lm.gen_l2_tensor(ten, ' ', o_addr, shape, data_map, dst_str, dtype=self.o_list[0].dtype)
        return [lhs_tensor, rhs_tensor, o_tensor]


class StandRoundTensorGenerator(BaseTensorGenerator):

    def __init__(self, i_list, o_list, remap_cell, config) -> None:
        super().__init__(i_list, o_list, remap_cell, config)

    def gen_noc_add_tens(self, loc_map, norm_or_remain_list, pp = 0, dynamic_len = None):
        add_a_addr = loc_map['add_a'][pp]
        add_b_addr = loc_map['add_b'][pp]
        add_o_addr = loc_map['add_c'][pp]

        ten = self.i_list[0]
        if self.param.stage_flag == 0:
            var0 = self.rc.normal_vars[0] if norm_or_remain_list[0] else self.rc.remain_vars[0]
            var1 = self.rc.normal_vars[1] if norm_or_remain_list[1] else self.rc.remain_vars[1]
        else:
            var0 = 1
            var1 = dynamic_len

        shape = (var0, var1)
        if self.param.stage_flag == 0:
            data_map = create_data_map(0, L2.CORE_NUM)
        else:
            data_map = create_data_map(0, 1)
        f = self.lm.gen_l2_tensor(ten, ' ', add_a_addr, shape, data_map, dtype=SHType.fp32)
        w = self.lm.gen_l2_tensor(ten, ' ', add_b_addr, shape, data_map, dtype=SHType.fp32)
        o = self.lm.gen_l2_tensor(ten, ' ', add_o_addr, shape, data_map, dtype=SHType.fp32)
        return [f, w, o]

    def gen_noc_score_tens(self, loc_map, norm_or_remains, pp = 0, dynamic_len = None, core_id = 0):
        if self.param.stage_flag == 0:
            var0 = self.rc.normal_vars[0] if norm_or_remains[0] else self.rc.remain_vars[0]
            var1 = self.rc.normal_vars[1] if norm_or_remains[1] else self.rc.remain_vars[1]
            src_addr = loc_map['noc_i'][pp]
            dst_addr = loc_map['noc_o'][pp]
        else:
            var0 = 1
            var1 = dynamic_len
            src_addr = loc_map['noc_i'][pp] + L2.L2_SIZE * core_id
            dst_addr = loc_map['noc_o'][pp] + L2.L2_SIZE * core_id
        if self.param.stage_flag == 0:
            data_map = create_data_map(0, L2.CORE_NUM)
        else:
            data_map = create_data_map(0, 1)
        shape = (var0, var1)
        ten = self.o_list[0]
        if self.param.stage_flag == 0:
            strides = [[2, L2.CORE_NUM, var0 // 16 * var1 // 16, 1], [1, L2.L2_SIZE // L2.DMA_UNITS, 2, 0]]
        else:
            strides = None
        src_ten = self.lm.gen_l2_tensor(ten, '', src_addr, shape, data_map, strides, dtype=SHType.fp32)
        dst_ten = self.lm.gen_noc_tensor(ten, '', dst_addr, shape, data_map, strides, dtype=SHType.fp32)
        return [src_ten, dst_ten]

    def gen_softmax_fused_tens(self, loc_map, norm_or_remains, pp = 0, dynamic_len = None):
        if self.param.stage_flag == 0:
            var0 = self.rc.normal_vars[0] if norm_or_remains[0] else self.rc.norm_or_remains[0]
            var1 = self.rc.normal_vars[1] if norm_or_remains[1] else self.rc.norm_or_remains[1]
        else:
            var0 = 1
            var1 = dynamic_len
        src_addr = loc_map['softmax_src']
        dst_addr = loc_map['softmax_dst']
        if self.param.stage_flag == 0:
            data_map = create_data_map(0, L2.CORE_NUM)
        else:
            data_map = create_data_map(0, 1)
        shape = (var0, var1)
        ten = self.o_list[0]
        strides = [[2, L2.CORE_NUM, var0 // 16 * var1 // 16, 1], [1, L2.L2_SIZE // L2.DMA_UNITS, 2, 0]]
        src_ten = self.lm.gen_l2_tensor(ten, '', src_addr, shape, data_map, strides, dtype=SHType.fp32)
        dst_ten = self.lm.gen_noc_tensor(ten, '', dst_addr, shape, data_map, strides, dtype=SHType.fp32)
        return [src_ten, dst_ten]

    def gen_mm1_tens(self,
                     buffer,
                     norm_or_remain_list,
                     need_tiling = False,
                     o_dtype=SHType.fp32,
                     auto_weight=True,
                     dynamic_len = None):
        f_addr = buffer['ifeature_mm_1']
        o_addr = buffer['ofeature_mm_1']
        w_addr = buffer['weight_mm_1']
        mm1_iter = Var('mm1_iter', dtype=SHType.uint32)

        ten = self.i_list[0]
        if self.param.stage_flag == 0:
            var0 = self.rc.normal_vars[0] if norm_or_remain_list[0] else self.rc.remain_vars[0]
            var1 = self.rc.normal_vars[1] if norm_or_remain_list[1] else self.rc.remain_vars[1]
        else:
            var0 = 16
            var1 = dynamic_len

        f_shape = (self.rc.head_dim // 16, var0, 16)
        w_shape = (var1 // 16, self.rc.head_dim // 16, 16, 16)
        o_shape = (var1 // 16, var0, 16)

        feature_data_map = create_data_map(1, L2.CORE_NUM)
        wt_data_map = create_data_map(2, L2.CORE_NUM)
        if self.param.stage_flag == 0:
            if not need_tiling:
                f = self.lm.gen_l2_tensor(ten, '', f_addr, f_shape, feature_data_map)
                w = self.lm.gen_weight_tensor(ten, '', w_shape, ten.dtype)
                o = self.lm.gen_l2_tensor(ten, ' ', o_addr, o_shape, feature_data_map, dtype=o_dtype)
            else:
                f = self.lm.gen_l2_tensor(ten, '', f_addr, f_shape, feature_data_map)
                if auto_weight:
                    w = self.lm.gen_l2_tensor(ten, '', w_addr, w_shape, wt_data_map)
                else:
                    w = self.lm.gen_weight_tensor(ten, '', w_shape, ten.dtype)
                o_dstr = map_of_bytes_width[o_dtype]
                dst_str = self.rc.gen_mm_dst_strides(o_dstr, 0, norm_or_remain_list)
                if not norm_or_remain_list[1]:
                    o_addr = o_addr + int(self.rc.loop_times_list[1]) * self.rc.normal_vars[1] * o_dstr
                else:
                    o_addr = o_addr + mm1_iter * self.rc.normal_vars[1] * o_dstr
                o = self.lm.gen_l2_tensor(ten, ' ', o_addr, o_shape, feature_data_map, dst_str, dtype=o_dtype)
        else:
            f = self.lm.gen_l2_tensor(ten, '', f_addr, f_shape, feature_data_map)
            if auto_weight:
                w = self.lm.gen_l2_tensor(ten, '', w_addr, w_shape, wt_data_map)
            else:
                w = self.lm.gen_weight_tensor(ten, '', w_shape, ten.dtype)
            if not need_tiling:
                dst_str = None
            o = self.lm.gen_l2_tensor(ten, ' ', o_addr, o_shape, feature_data_map, dst_str, dtype=o_dtype)
        return [f, w, o]


class GQAMultiTensorGenerator(BaseTensorGenerator):

    def __init__(self, i_list, o_list, remap_cell, config) -> None:
        super().__init__(i_list, o_list, remap_cell, config)

    def gen_mm1_tens(self,
                     buffer,
                     norm_or_remain_list,
                     need_tiling = False,
                     o_dtype=SHType.fp32,
                     auto_weight=True,
                     dynamic_len = None):
        f_addr = buffer['ifeature_mm_1']
        w_addr = buffer['weight_mm_1']
        o_addr = buffer['ofeature_mm_1']

        ten = self.i_list[0]
        if self.param.stage_flag == 0:
            var0 = self.rc.normal_vars[0] if norm_or_remain_list[0] else self.rc.remain_vars[0]
            var1 = self.rc.normal_vars[1] if norm_or_remain_list[1] else self.rc.remain_vars[1]
        else:
            var0 = 16
            var1 = dynamic_len

        f_shape = (self.rc.head_dim // 16, var0, 16)
        w_shape = (var1 // 16, self.rc.head_dim // 16, 16, 16)
        o_shape = (var1 // 16, var0, 16)

        feature_data_map = create_data_map(1, L2.CORE_NUM)
        wt_data_map = create_data_map(2, L2.CORE_NUM)
        res = []
        if not need_tiling:
            f = self.lm.gen_l2_tensor(ten, '', f_addr, f_shape, feature_data_map)
            w = self.lm.gen_l2_tensor(ten, '', w_addr, w_shape, wt_data_map)
            o = self.lm.gen_l2_tensor(ten, ' ', o_addr, o_shape, feature_data_map, dtype=o_dtype)
            res.append([f, w, o])
        return res


class GQARoundKnGenerator(BaseTensorGenerator):

    def __init__(self, i_list, o_list, remap_cell, config) -> None:
        super().__init__(i_list, o_list, remap_cell, config)

    def gen_noc_k_tens(self, loc_map, norm_or_remain, pp = 0, dynamic_len = None):
        if self.param.stage_flag == 0:
            var = self.rc.normal_vars[1] if norm_or_remain else self.rc.remain_vars[1]
        else:
            var = dynamic_len
        src_addr = loc_map['noc_k_i'][pp]
        dst_addr = loc_map['noc_k_o'][pp]
        data_map = create_data_map(2, L2.CORE_NUM)
        shape = (var // 16, int(self.rc.heads[1] * self.rc.head_dim) // 16, 16, 16)
        ten = self.i_list[1]
        strides = self.rc.gen_k_noc_strides(self.param.stage_flag, norm_or_remain, dynamic_len)
        src_ten = self.lm.gen_l2_tensor(ten, '', src_addr, shape, data_map, strides, dtype=self.i_list[0].dtype)
        dst_ten = self.lm.gen_noc_tensor(ten, '', dst_addr, shape, data_map, strides, dtype=self.i_list[0].dtype)
        return [src_ten, dst_ten]

    def gen_noc_v_tens(self, loc_map, norm_or_remain, pp = 0, dynamic_len = None):
        if self.param.stage_flag == 0:
            var = self.rc.normal_vars[2] if norm_or_remain else self.rc.remain_vars[2]
        else:
            var = dynamic_len
        src_addr = loc_map['noc_v_i'][pp]
        dst_addr = loc_map['noc_v_o'][pp]
        data_map = create_data_map(2, L2.CORE_NUM)
        shape = (int(self.rc.heads[2] * self.rc.head_dim) // 16, var // 16, 16, 16)
        ten = self.i_list[2]
        strides = self.rc.gen_v_noc_strides(self.param.stage_flag, norm_or_remain, dynamic_len)
        src_ten = self.lm.gen_l2_tensor(ten, '', src_addr, shape, data_map, strides, dtype=self.o_list[0].dtype)
        dst_ten = self.lm.gen_noc_tensor(ten, '', dst_addr, shape, data_map, strides, dtype=self.o_list[0].dtype)
        return [src_ten, dst_ten]

    def gen_add_score_kn(self, loc_map, norm_or_remains, pp = 0, dynamic_len = None):
        if self.param.stage_flag == 0:
            var0 = self.rc.normal_vars[0] if norm_or_remains[0] else self.rc.remain_vars[0]
            var1 = self.rc.normal_vars[1] if norm_or_remains[1] else self.rc.remain_vars[1]
            data_map = create_data_map(0, L2.CORE_NUM)
        else:
            var0 = 1
            var1 = dynamic_len
            data_map = create_data_map(0, 1)

        lhs_addr = loc_map['add_a'][pp]
        rhs_addr = loc_map['add_b'][pp]
        out_addr = loc_map['add_c'][pp]
        ten = self.i_list[0]

        shape = (var0, var1)
        lhs = self.lm.gen_l2_tensor(ten, '', lhs_addr, shape, data_map, dtype=SHType.fp32)
        rhs = self.lm.gen_l2_tensor(ten, '', rhs_addr, shape, data_map, dtype=SHType.fp32)
        o = self.lm.gen_l2_tensor(ten, '', out_addr, shape, data_map, dtype=SHType.fp32)
        return [lhs, rhs, o]

    def gen_mm1_kn(self, buffer, norm_or_remain_list, dynamic_len = None, idx = 0, batch_no = None):
        o_addr = buffer['ofeature_mm_1'][idx]
        w_addr = buffer['weight_mm_1'][idx]

        ten = self.i_list[0]
        if self.param.stage_flag == 0:
            var0 = self.rc.remain_vars[0] if norm_or_remain_list[0] else self.rc.normal_vars[0]
            var1 = self.rc.remain_vars[1] if norm_or_remain_list[1] else self.rc.normal_vars[1]
            f_addr = buffer['ifeature_mm_1'] + idx * int(self.rc.head_dim * self.rc.heads[1]) * self.rc.i_size[0] * var0 // L2.CORE_NUM
        else:
            var0 = 1
            var1 = dynamic_len
            f_addr = buffer['ifeature_mm_1'] + idx * int(self.rc.head_dim * self.rc.heads[1]) * self.rc.i_size[0] * var0 + \
            batch_no * self.rc.head_dim * self.rc.i_size[0]

        f_shape = (int(self.rc.head_dim * self.rc.heads[1]) // 16, var0, 16)
        w_shape = (var1 // 16, int(self.rc.head_dim * self.rc.heads[1]) // 16, 16, 16)
        o_shape = (var1 // 16, var0, 16)
        if self.param.stage_flag == 0:
            feature_data_map = create_data_map(1, L2.CORE_NUM)
        else:
            feature_data_map = create_data_map(0, 1)
        wt_data_map = create_data_map(2, L2.CORE_NUM)
        f = self.lm.gen_l2_tensor(ten, ' ', f_addr, f_shape, feature_data_map)
        w = self.lm.gen_l2_tensor(ten, ' ', w_addr, w_shape, wt_data_map)
        if self.param.stage_flag == 0:
            dst_str = self.rc.gen_mm_dst_strides(map_of_bytes_width[SHType.fp32], 0, norm_or_remain_list)
        else:
            dst_str = None
        o = self.lm.gen_l2_tensor(ten, ' ', o_addr, o_shape, feature_data_map, dst_str, dtype=SHType.fp32)
        return [f, w, o]

    def gen_mm2_kn(self, buffer, norm_or_remain_list, pp = 1, dynamic_var=None, batch_no = None):
        f_addr = buffer['ifeature_mm_2']
        w_addr = buffer['weight_mm_2'][pp]
        ten = self.o_list[0]
        if self.param.stage_flag == 0:
            var0 = self.rc.normal_vars[0] if norm_or_remain_list[0] else self.rc.remain_vars[0]
            var1 = self.rc.normal_vars[2] if norm_or_remain_list[1] else self.rc.remain_vars[2]
            o_addr = buffer['ofeature_mm_2'] + pp * var0 * int(self.rc.head_dim * self.rc.heads[2]) * self.rc.o_size[0] // L2.CORE_NUM
            feature_data_map = create_data_map(1, L2.CORE_NUM)
        else:
            var0 = 1
            var1 = dynamic_var
            feature_data_map = create_data_map(0, 1)
            o_addr = buffer['ofeature_mm_2'] + pp * L2.CORE_NUM * int(
                self.rc.head_dim * self.rc.heads[2]) * self.rc.o_size[0] + batch_no * self.rc.c16 * self.rc.o_size[0]
        f_shape = (var1 // 16, var0, 16)
        w_shape = (int(self.rc.head_dim * self.rc.heads[2]) // 16, var1 // 16, 16, 16)
        o_shape = (int(self.rc.head_dim * self.rc.heads[2]) // 16, var0, 16)
        w_data_map = create_data_map(2, L2.CORE_NUM)
        f = self.lm.gen_l2_tensor(ten, '', f_addr, f_shape, feature_data_map)
        w = self.lm.gen_l2_tensor(ten, '', w_addr, w_shape, w_data_map)
        if self.param.stage_flag == 1:
            w1 = int(self.rc.head_dim * self.rc.heads[2])
            dst_strides = [[1, 1, w1 // 16, 1], [1, 0, 4, 0]]
        else:
            dst_strides = None
        o = self.lm.gen_l2_tensor(ten, ' ', o_addr, o_shape, feature_data_map, strides=dst_strides)
        return [f, w, o]


class GQAAllRoundTensorGenerator(GQARoundKnGenerator):

    def __init__(self, i_list, o_list, remap_cell, config) -> None:
        super().__init__(i_list, o_list, remap_cell, config)

    def gen_dlt_q_tens(self, loc_map, need_tiling):
        q_ten = self.i_list[0]
        data_map = create_data_map(0, L2.CORE_NUM)
        var = L2.CORE_NUM
        per_tile_head_dim = self.rc.head_dim
        shape = (per_tile_head_dim // self.rc.c16, var, self.rc.c16)
        # if need_tiling:
        dst_strides = [[2, var, (per_tile_head_dim // self.rc.c16), 1], [1, (per_tile_head_dim // self.rc.c16) * 2, 2, 0]]
        src_q = self.lm.gen_l2_tensor(q_ten, '', loc_map['trans_q_i'], shape, data_map, None)
        dst_q = self.lm.gen_l2_tensor(q_ten, '', loc_map['trans_q_o'], shape, data_map, dst_strides)
        return [src_q, dst_q]

    def noc_out_tens(self, buffer, norm_or_remain, round_idx):
        if self.param.stage_flag == 0:
            var = self.rc.normal_vars[0] if norm_or_remain else self.rc.remain_vars[0]
        else:
            var = 16
        k_pie = self.rc.head_dim // self.rc.c16
        src_addr = (buffer['noc_attn_o_i'] // L2.L2_GROUP_SIZE + round_idx) % L2.L2_GROUP_NUM * L2.L2_GROUP_SIZE
        dst_addr = (buffer['noc_attn_o_o'] // L2.L2_GROUP_SIZE + round_idx) % L2.L2_GROUP_NUM * L2.L2_GROUP_SIZE
        feature_data_map = create_data_map(1, L2.CORE_NUM)
        shape = (k_pie, var, self.rc.c16)
        ten = self.o_list[0]
        strides = [[L2.CORE_NUM, k_pie * var // 16, 1, 1], [L2.L2_SIZE // L2.DMA_UNITS, 1, 0, 0]]
        src_ten = self.lm.gen_l2_tensor(ten, '', src_addr, shape, feature_data_map, strides)
        dst_ten = self.lm.gen_noc_tensor(ten, '', dst_addr, shape, feature_data_map, strides)
        return [src_ten, dst_ten]

    def gen_store_tens(self, o_addr, norm_or_remain = True, need_tiling = False, batch=None):
        o_ten = self.o_list[0]
        var = self.rc.normal_vars[0] if norm_or_remain else self.rc.remain_vars[0]
        per_tile_head_dim = self._compute_per_tile_head_dim(3, need_tiling)
        shape = (per_tile_head_dim // self.rc.c16, var, self.rc.c16)

        src_str = self.rc.gen_out_src_strides(self.param.stage_flag, norm_or_remain, need_tiling)
        data_map = create_data_map(1, L2.CORE_NUM)
        k_pie = self.o_list[0].shape[1]
        lid = Var('lid', dtype=SHType.int32)
        round_times = int((self.rc.head_dim // self.rc.c16) // k_pie)
        base_addr = ((o_addr // L2.L2_GROUP_SIZE) + (lid % round_times)) % L2.L2_GROUP_NUM * L2.L2_GROUP_SIZE
        o_addr = base_addr + (lid % round_times) * (var // L2.CORE_NUM * k_pie * self.rc.c16 * self.rc.o_size[0])
        dst_str = self.rc.gen_out_tcm_dst_strides(self.param.stage_flag, norm_or_remain, batch)
        l2_o = self.lm.gen_l2_tensor(o_ten, 'l2_o', o_addr, shape, data_map, src_str)
        tcm_o = self.lm.gen_tcm_tensor(o_ten,
                                       '',
                                       shape,
                                       self.param.addr_gens[-1] if (need_tiling or self.param.stage_flag == 1) else None,
                                       dst_str if (need_tiling or self.param.stage_flag == 1) else None,
                                       addr=0 if (need_tiling or self.param.stage_flag == 1) else o_ten.addr)
        return [l2_o, tcm_o]


class FAKnGenerator(BaseTensorGenerator):

    def __init__(self, i_list, o_list, remap_cell, config) -> None:
        super().__init__(i_list, o_list, remap_cell, config)
        self.kp = KernelPool(i_list)

    def gen_pre_load_q_kn(self, addr_q, norm_or_remain = True, need_tiling = False, batch=None, i=0):
        q_ten = self.i_list[0]
        data_map = create_data_map(core_idx=1, cores=L2.CORE_NUM)
        var = self.rc.normal_vars[3] if norm_or_remain else (self.rc.var_list[0] % self.rc.normal_vars[3])
        per_tile_head_dim = self._compute_per_tile_head_dim(0, need_tiling)
        shape = (per_tile_head_dim // self.rc.c16, var, self.rc.c16)
        src_str = self.rc.gen_pre_q_tcm_strides(norm_or_remain)
        tcm_q = self.lm.gen_tcm_tensor(q_ten,
                                       '',
                                       shape,
                                       None,
                                       src_str if (need_tiling or self.param.stage_flag == 1) else None,
                                       addr=q_ten.addr + batch * self.rc.var_list[0] * 16 * 2 + i * self.rc.normal_vars[3] * 16 * 2)
        dst_str = self.rc.gen_pre_q_l2_dst_strides(norm_or_remain)
        l2_q = self.lm.gen_l2_tensor(q_ten, '', addr_q, shape, data_map, dst_str)
        kn = self.kp.gen_kernel('RDMA', [tcm_q, l2_q], name='pre_load_q')
        return kn

    def gen_pre_store_q_kn(self, norm_or_remain = True, i=0):
        q_ten = self.o_list[1]
        data_map = create_data_map(core_idx=1, cores=L2.CORE_NUM)
        var = self.rc.normal_vars[3] if norm_or_remain else (self.rc.var_list[0] % self.rc.normal_vars[3])
        shape = (self.rc.head_dim // self.rc.c16, var, self.rc.c16)
        src_str = self.rc.gen_pre_q_l2_src_strides(norm_or_remain)
        l2_q = self.lm.gen_l2_tensor(q_ten, '', 0, shape, data_map, src_str)
        len1 = self.rc.head_dim // self.rc.c16
        len0 = var * self.rc.c16 * 2 // L2.DMA_UNITS
        str0 = 1
        str1 = self.rc.var_list[0] * 2 * self.rc.c16 // L2.DMA_UNITS
        dst_strides = [[len0, len1, 1, 1], [str0, str1, 0, 0]]
        tcm_q = self.lm.gen_tcm_tensor(q_ten, '', shape, None, dst_strides, addr=self.o_list[1].addr + i * self.rc.normal_vars[3] * 16 * 2)
        kn = self.kp.gen_kernel('WDMA', [l2_q, tcm_q], name='pre_store_q')
        return kn

    def gen_noc_pre_q_kn(self, norm_or_remain = True, round_idx = 0):
        q_ten = self.i_list[0]
        data_map = create_data_map(core_idx=1, cores=L2.CORE_NUM)
        pertile_head_dim = self._compute_per_tile_head_dim(0, False)
        var = self.rc.normal_vars[3] if norm_or_remain else (self.rc.var_list[0] % self.rc.normal_vars[3])
        shape = (pertile_head_dim // 16, var, self.rc.c16)
        strides = self.rc.gen_pre_q_l2_dst_strides(norm_or_remain)
        per_group_size = int(L2.L2_GROUP_NUM * L2.L2_GROUP_SIZE * self.rc.heads[0])
        cur_q = self.lm.gen_l2_tensor(q_ten, '', 0 + per_group_size * round_idx, shape, data_map, strides)
        other_q = self.lm.gen_noc_tensor(q_ten, '', per_group_size * (round_idx + 1), shape, data_map, strides)
        kn = self.kp.gen_kernel('WDMA', [cur_q, other_q], name='pre_noc_q')
        return kn

    def gen_sp_trans_v_kn(self, norm_or_remain, need_tiling = False, batch_no = 0):
        per_tile_head_dim = self._compute_per_tile_head_dim(2, need_tiling)
        norm_var = self.rc.var_list[0] // self.rc.normal_vars[2] * self.rc.normal_vars[2]
        var = norm_var if norm_or_remain else (self.rc.var_list[0] % self.rc.normal_vars[2])
        src_shape = (per_tile_head_dim // 16, var, 16)
        dst_shape = (per_tile_head_dim // 16, var, 16)
        src_offset_var = 0 if norm_or_remain else norm_var
        base_src_offset = batch_no * self.rc.var_list[0] * self.rc.c16 * self.rc.i_size[2]
        src_offset = base_src_offset + src_offset_var * self.rc.c16 * self.rc.i_size[2]
        src_strides = self.rc.gen_sp_v_tcm2tcm_strides(norm_or_remain, mode='src')
        f = self.lm.gen_tcm_tensor(self.i_list[2], '', src_shape, None, src_strides, addr=self.i_list[2].addr + src_offset)
        dst_strides = self.rc.gen_sp_v_tcm2tcm_strides(norm_or_remain, mode='dst')
        dst_offset = self.rc.var_list[0] * self.rc.i_size[0] * self.rc.head_dim * 2 + src_offset_var * self.rc.head_dim * self.rc.i_size[2]
        w = self.lm.gen_tcm_tensor(self.o_list[1], '', dst_shape, None, dst_strides, addr=self.o_list[1].addr + dst_offset)
        kn = self.kp.gen_kernel('TDMA', [f, w], name='trans_v')
        return kn

    def gen_trans_v_kn(self, norm_or_remain, need_tiling = False, batch_no = 0, full_head=False):
        per_tile_head_dim = self._compute_per_tile_head_dim(2, need_tiling)
        norm_var = self.rc.var_list[0] // self.rc.normal_vars[2] * self.rc.normal_vars[2]
        var = norm_var if norm_or_remain else (self.rc.var_list[0] % self.rc.normal_vars[2])
        src_shape = (per_tile_head_dim // 16, var, 16)
        dst_shape = (per_tile_head_dim // 16, var, 16)
        src_offset_var = 0 if norm_or_remain else norm_var
        base_src_offset = batch_no * self.rc.var_list[0] * self.rc.c16 * self.rc.i_size[2]
        src_offset = base_src_offset + src_offset_var * self.rc.c16 * self.rc.i_size[2]
        src_strides = self.rc.gen_v_tcm2tcm_strides(norm_or_remain, mode='src')
        f = self.lm.gen_tcm_tensor(self.i_list[2], '', src_shape, None, src_strides, addr=self.i_list[2].addr + src_offset)
        dst_strides = self.rc.gen_v_tcm2tcm_strides(norm_or_remain, mode='dst')
        if full_head:
            dst_offset = self.rc.var_list[0] * self.rc.i_size[0] * self.rc.head_dim + src_offset_var * per_tile_head_dim * self.rc.i_size[2]
        else:
            dst_offset = self.rc.var_list[0] * self.rc.i_size[0] * self.rc.head_dim * 2 + src_offset_var * per_tile_head_dim * self.rc.i_size[2]
        w = self.lm.gen_tcm_tensor(self.o_list[1], '', dst_shape, None, dst_strides, addr=self.o_list[1].addr + dst_offset)
        kn = self.kp.gen_kernel('TDMA', [f, w], name='trans_v')
        return kn

    def gen_rd_v_kn(self, norm_or_remain, need_tiling = False, batch_no = 0, full_head=False):
        per_tile_head_dim = self._compute_per_tile_head_dim(2, need_tiling)
        norm_var = self.rc.var_list[0] // self.rc.normal_vars[2] * self.rc.normal_vars[2] // 2
        var = norm_var if norm_or_remain else (self.rc.var_list[0] % self.rc.normal_vars[2])
        src_shape = (per_tile_head_dim // 16, var, 16)
        dst_shape = (per_tile_head_dim // 16, var, 16)
        base_src_offset = batch_no * norm_var * self.rc.c16 * self.rc.i_size[2]
        src_offset = base_src_offset
        src_len0 = norm_var * 16 * 2 // L2.DMA_UNITS
        src_str1 = self.rc.var_list[0] * 16 * 2 // L2.DMA_UNITS
        src_strides = [[src_len0, per_tile_head_dim // 16, 1, 1], [1, src_str1, 0, 0]]
        f = self.lm.gen_tcm_tensor(self.i_list[2], '', src_shape, None, src_strides, addr=self.i_list[2].addr + src_offset)
        dst_len0 = norm_var // L2.CORE_NUM * 16 * 2 // L2.DMA_UNITS
        dst_strides = [[dst_len0, L2.CORE_NUM, per_tile_head_dim // 16, 1], [1, 2048, dst_len0, 0]]
        w = self.lm.gen_l2_tensor(self.o_list[1], '', 0, dst_shape, None, dst_strides)
        kn = self.kp.gen_kernel('RDMA', [f, w], name='trans_v')
        return kn

    def gen_dlt_trans_v_kn(self):
        norm_var = self.rc.var_list[0] // self.rc.normal_vars[2] * self.rc.normal_vars[2] // 2
        x = norm_var // L2.CORE_NUM // self.rc.normal_vars[2]
        src_shape = (2, x, 8, 16, 16)
        dst_shape = (x, 2, 8, 16, 16)
        src_strides = None
        f = self.lm.gen_l2_tensor(self.o_list[1], '', 0, src_shape, None, src_strides)
        dst_strides = [[256, x, 2, 1], [1, 512, 256, 0]]
        w = self.lm.gen_l2_tensor(self.o_list[1], '', 4 * 32768, dst_shape, None, dst_strides)
        kn = self.kp.gen_kernel('DLT', [f, w], name='dlt_v')
        return kn

    def gen_dlt2_trans_v_kn(self):
        norm_var = self.rc.var_list[0] // self.rc.normal_vars[2] * self.rc.normal_vars[2] // 2
        x = norm_var // L2.CORE_NUM // self.rc.normal_vars[2]
        src_shape = (x, 2, 8, 16, 16)
        dst_shape = (x, 2, 8, 16, 16)
        src_strides = None
        rm = RemapCell(2, 16)
        strides = rm.trans_021((16 * x, 16, 16), (16 * x, 16, 16))
        src_strides = [strides[0], strides[1]]
        dst_strides = [strides[2], strides[3]]
        f = self.lm.gen_l2_tensor(self.o_list[1], '', 4 * 32768, src_shape, None, src_strides)
        w = self.lm.gen_l2_tensor(self.o_list[1], '', 0, dst_shape, None, dst_strides)
        kn = self.kp.gen_kernel('DLT', [f, w], name='dlt_v', attrs={'dlt_mode': 'trans'})
        return kn

    def gen_wr_v_kn(self, norm_or_remain, need_tiling = False, batch_no = 0, full_head=False):
        per_tile_head_dim = self._compute_per_tile_head_dim(2, need_tiling)
        norm_var = self.rc.var_list[0] // self.rc.normal_vars[2] * self.rc.normal_vars[2] // 2
        var = norm_var if norm_or_remain else (self.rc.var_list[0] % self.rc.normal_vars[2])
        src_shape = (per_tile_head_dim // 16, var, 16)
        dst_shape = (per_tile_head_dim // 16, var, 16)
        base_src_offset = batch_no * norm_var * per_tile_head_dim * self.rc.i_size[2] + self.rc.var_list[0] * self.rc.head_dim * 2 * 2
        src_offset = base_src_offset
        src_strides = [[norm_var // L2.CORE_NUM * per_tile_head_dim * 2 // L2.DMA_UNITS, 4, 1, 1], [1, 2048, 0, 0]]
        dst_strides = None
        w = self.lm.gen_tcm_tensor(self.o_list[1], '', src_shape, None, dst_strides, addr=self.o_list[1].addr + src_offset)
        f = self.lm.gen_l2_tensor(self.o_list[1], '', 0, dst_shape, None, src_strides)
        kn = self.kp.gen_kernel('WDMA', [f, w], name='trans_v')
        return kn

    def gen_noc_trans_v_kn(self, norm_or_remain, need_tiling = False, batch_no = 0):
        per_tile_head_dim = self._compute_per_tile_head_dim(2, need_tiling)
        norm_var = self.rc.var_list[0] // self.rc.normal_vars[2] * self.rc.normal_vars[2]
        var = norm_var if norm_or_remain else (self.rc.var_list[0] % self.rc.normal_vars[2])
        src_shape = (per_tile_head_dim // 16, var, 16)
        dst_shape = (per_tile_head_dim // 16, var, 16)
        src_offset_var = 0 if norm_or_remain else norm_var
        base_src_offset = batch_no * self.rc.var_list[0] * self.rc.c16 * self.rc.i_size[2]
        src_offset = base_src_offset + src_offset_var * self.rc.c16 * self.rc.i_size[2]
        src_strides = self.rc.gen_sp_v_tcm2tcm_strides(norm_or_remain, mode='src')
        f = self.lm.gen_tcm_tensor(self.i_list[2], '', src_shape, None, src_strides, addr=self.i_list[2].addr + src_offset)
        dst_strides = self.rc.gen_sp_v_tcm2tcm_strides(norm_or_remain, mode='dst')
        noc_base_offset = per_tile_head_dim * self.rc.normal_vars[2] * self.rc.i_size[2] if norm_or_remain else (per_tile_head_dim *
                                                                                                                 self.rc.remain_vars[2] *
                                                                                                                 self.rc.i_size[2])
        dst_offset = self.rc.var_list[0] * self.rc.i_size[0] * self.rc.head_dim * 2 + src_offset_var * self.rc.head_dim * self.rc.i_size[
            2] + noc_base_offset
        w = self.lm.gen_tcm_tensor(self.o_list[1], '', dst_shape, None, dst_strides, addr=self.o_list[1].addr + dst_offset, loc=BufferType.NOC_TCM)
        kn = self.kp.gen_kernel('TDMA', [f, w], name='noc_trans_v')
        return kn

    def gen_pre_load_k_kn(self, k_addr, norm_or_remain = True, need_tiling = False, batch = 0, i = 0):
        k_ten = self.i_list[1]
        var = self.rc.normal_vars[4] if norm_or_remain else (self.rc.var_list[1] % self.rc.normal_vars[4])
        per_tile_head_dim = self._compute_per_tile_head_dim(1, need_tiling)
        shape = (var // 16, per_tile_head_dim // 16, 16, 16)
        src_str = self.rc.gen_k_tcm_src_strides(self.param.stage_flag, norm_or_remain, self.param.paged_prefill, var)
        data_map = create_data_map(2, L2.CORE_NUM)
        tcm_k = self.lm.gen_tcm_tensor(k_ten,
                                       '',
                                       shape,
                                       None,
                                       src_str,
                                       addr=k_ten.addr + batch * self.rc.var_list[1] * 16 * 2 + i * self.rc.normal_vars[4] * 16 * 2)
        dst_str = self.rc.gen_k_l2_dst_strides(self.param.stage_flag, norm_or_remain, need_tiling, dynamic_var=var)
        l2_k = self.lm.gen_l2_tensor(k_ten, '', k_addr, shape, data_map, dst_str, dtype=self.i_list[0].dtype)
        kn = self.kp.gen_kernel('RDMA', [tcm_k, l2_k], name='pre_load_k')
        return kn

    def gen_load_k_kn(self, k_addr, norm_or_remain = True, need_tiling = False, batch = 0, idx=0):
        k_ten = self.i_list[1]
        var = self.rc.normal_vars[4] if norm_or_remain else (self.rc.var_list[1] % self.rc.normal_vars[4])
        per_tile_head_dim = self._compute_per_tile_head_dim(1, need_tiling)
        shape = (var // 16, per_tile_head_dim // 16, 16, 16)
        src_str = self.rc.gen_k_tcm_src_strides(self.param.stage_flag, norm_or_remain, self.param.paged_prefill, var)
        data_map = create_data_map(2, L2.CORE_NUM)
        offset = (idx * self.rc.normal_vars[4] + batch * self.rc.var_list[1]) * self.rc.c16 * self.rc.i_size[1]
        tcm_k = self.lm.gen_tcm_tensor(k_ten, '', shape, None, src_str, addr=k_ten.addr + offset)
        dst_str = self.rc.gen_k_l2_dst_strides(self.param.stage_flag, norm_or_remain, need_tiling, dynamic_var=var)
        l2_k = self.lm.gen_l2_tensor(k_ten, '', k_addr, shape, data_map, dst_str, dtype=self.i_list[0].dtype)
        kn = self.kp.gen_kernel('RDMA', [tcm_k, l2_k], name='load_k')
        return kn

    def gen_pre_store_k_kn(self, norm_or_remain = True, i = 0):
        k_ten = self.o_list[1]
        data_map = create_data_map(core_idx=1, cores=L2.CORE_NUM)
        var = self.rc.normal_vars[4] if norm_or_remain else (self.rc.var_list[1] % self.rc.normal_vars[4])
        shape = (self.rc.head_dim // self.rc.c16, var, self.rc.c16)
        src_str = self.rc.gen_pre_k_l2_src_strides(norm_or_remain)
        l2_k = self.lm.gen_l2_tensor(k_ten, '', 0, shape, data_map, src_str)
        tcm_k = self.lm.gen_tcm_tensor(k_ten,
                                       '',
                                       shape,
                                       None,
                                       None,
                                       addr=self.o_list[1].addr + self.rc.head_dim * self.rc.var_list[0] * k_ten.ele_bytes +
                                       i * self.rc.head_dim * k_ten.ele_bytes * self.rc.normal_vars[4])
        kn = self.kp.gen_kernel('WDMA', [l2_k, tcm_k], name='pre_store_k')
        return kn

    def gen_store_k_kn(self, norm_or_remain = True, need_tiling = True, idx = 0):
        k_ten = self.o_list[1]
        data_map = create_data_map(core_idx=1, cores=L2.CORE_NUM)
        var = self.rc.normal_vars[4] if norm_or_remain else (self.rc.var_list[1] % self.rc.normal_vars[4])
        shape = (self.rc.head_dim // self.rc.c16, var, self.rc.c16)
        src_str = self.rc.gen_k_l2_dst_strides(self.param.stage_flag, norm_or_remain, need_tiling, dynamic_var=var)
        l2_k = self.lm.gen_l2_tensor(k_ten, '', 0, shape, data_map, src_str)
        offset = idx * self.rc.normal_vars[4] * self.rc.head_dim * self.rc.i_size[1]
        tcm_k = self.lm.gen_tcm_tensor(k_ten, '', shape, None, None, addr=self.o_list[1].addr + offset)
        kn = self.kp.gen_kernel('WDMA', [l2_k, tcm_k], name='pre_store_k')
        return kn

    def gen_pre_noc_k_kn(self, norm_or_remain = True, round_idx = 0, need_tiling = False, dynamic_var=None):
        k_ten = self.i_list[1]
        data_map = create_data_map(core_idx=2, cores=L2.CORE_NUM)
        pertile_head_dim = self._compute_per_tile_head_dim(1, need_tiling)
        var = self.rc.normal_vars[4] if norm_or_remain else (self.rc.var_list[1] % self.rc.normal_vars[4])
        shape = (var // 16, pertile_head_dim // 16, self.rc.c16, self.rc.c16)
        per_group_size = int(L2.L2_GROUP_NUM * L2.L2_GROUP_SIZE * self.rc.heads[0])
        cur_addr = 0 + round_idx * per_group_size
        other_addr = per_group_size + round_idx * per_group_size
        strides = self.rc.gen_k_l2_dst_strides(self.param.stage_flag, norm_or_remain, need_tiling, dynamic_var=dynamic_var)
        cur_k = self.lm.gen_l2_tensor(k_ten, '', cur_addr, shape, data_map, strides, dtype=self.i_list[0].dtype)
        other_k = self.lm.gen_noc_tensor(k_ten, '', other_addr, shape, data_map, strides, dtype=self.i_list[0].dtype)
        kn = self.kp.gen_kernel('WDMA', [cur_k, other_k], name='pre_noc_k')
        return kn

    def gen_load_q_kn(self, addr_q, norm_or_remain = True, need_tiling = False, batch=None):
        q_ten = self.o_list[1]
        data_map = create_data_map(core_idx=1, cores=L2.CORE_NUM)
        var = self.rc.normal_vars[0] if norm_or_remain else self.rc.remain_vars[0]
        shape = (self.rc.head_dim // self.rc.c16, var, self.rc.c16)
        src_str = self.rc.gen_q_tcm_src_strides(self.i_list[0], self.param.stage_flag, norm_or_remain, batch=batch)
        tcm_q = self.lm.gen_tcm_tensor(q_ten,
                                       '',
                                       shape,
                                       self.param.addr_gens[0] if (need_tiling or self.param.stage_flag == 1) else None,
                                       src_str if (need_tiling or self.param.stage_flag == 1) else None,
                                       addr=0 if (need_tiling or self.param.stage_flag == 1) else q_ten.addr)
        dst_str = self.rc.gen_q_l2_dst_strides(self.param.stage_flag, norm_or_remain)
        l2_q = self.lm.gen_l2_tensor(q_ten, '', addr_q, shape, data_map, dst_str)
        kn = self.kp.gen_kernel('RDMA', [tcm_q, l2_q], name='load_q')
        return kn

    def gen_sp_load_q_kn(self, addr_q, norm_or_remain = True, need_tiling = False, gens=None):
        q_ten = self.o_list[1]
        data_map = create_data_map(core_idx=1, cores=L2.CORE_NUM)
        var = self.rc.normal_vars[0] if norm_or_remain else self.rc.remain_vars[0]
        shape = (self.rc.head_dim // self.rc.c16, var, self.rc.c16)
        src_str = self.rc.gen_q_tcm_src_strides(self.i_list[0], self.param.stage_flag, norm_or_remain)
        tcm_q = self.lm.gen_tcm_tensor(q_ten, '', shape, gens, src_str, addr=0)
        dst_str = self.rc.gen_q_l2_dst_strides(self.param.stage_flag, norm_or_remain)
        l2_q = self.lm.gen_l2_tensor(q_ten, '', addr_q, shape, data_map, dst_str)
        kn = self.kp.gen_kernel('RDMA', [tcm_q, l2_q], name='load_q')
        return kn

    def gen_mm1_kn(self, buffer, norm_or_remain_list, iter_no, full_head = False):
        f_addr = buffer.Q_addr
        o_addr = buffer.first_S_cur
        ten = self.i_list[0]
        var0 = self.rc.normal_vars[0] if norm_or_remain_list[0] else self.rc.remain_vars[0]
        var1 = self.rc.normal_vars[1] if norm_or_remain_list[1] else self.rc.remain_vars[1]

        f_shape = (self.rc.head_dim // 16, var0, 16)
        w_shape = (var1 // 16, self.rc.head_dim // 16, 16, 16)
        o_shape = (var1 // 16, var0, 16)

        feature_data_map = create_data_map(1, L2.CORE_NUM)
        wt_ten = self.o_list[0]
        if full_head:
            offset = self.rc.head_dim * self.rc.i_size[1] * iter_no * self.rc.normal_vars[1]
        else:
            offset = self.rc.var_list[0] * self.rc.head_dim * self.rc.i_size[0] + self.rc.head_dim * self.rc.i_size[
                1] * iter_no * self.rc.normal_vars[1]
        f = self.lm.gen_l2_tensor(ten, '', f_addr, f_shape, feature_data_map)
        w = self.lm.gen_tcm_tensor(wt_ten, '', w_shape, None, None, self.o_list[1].addr + offset, wt_ten.dtype)
        dst_str = self.rc.gen_mm_dst_strides((var0, var1), 4)
        o = self.lm.gen_l2_tensor(ten, ' ', o_addr, o_shape, feature_data_map, dst_str, dtype=SHType.fp32)
        mm1_kn = self.kp.gen_kernel('Gemm', [f, w, o], name='mm1')
        return mm1_kn

    def gen_rdm_kn(self, i_addr, o_addr, norm_or_remain_list):
        ten = self.i_list[0]
        var0 = self.rc.normal_vars[0] if norm_or_remain_list[0] else self.rc.remain_vars[0]
        var1 = self.rc.normal_vars[1] if norm_or_remain_list[1] else self.rc.remain_vars[1]
        shape = (var0, var1)
        feature_data_map = create_data_map(0, L2.CORE_NUM)
        in_tensor = self.lm.gen_l2_tensor(ten, '', i_addr, shape, feature_data_map, dtype=SHType.fp32)
        out_tensor = self.lm.gen_l2_tensor(ten, '', o_addr, (var0, 1), feature_data_map, dtype=SHType.fp32)
        rdm_kn = self.kp.gen_kernel('ReduceMax', [in_tensor, out_tensor], name='rdm')
        return rdm_kn

    def gen_max_kn(self, i_addrs, o_addr, norm_or_remain_list):
        ten = self.i_list[0]
        var0 = self.rc.normal_vars[0] if norm_or_remain_list[0] else self.rc.remain_vars[0]
        shape = (var0, 1)
        feature_data_map = create_data_map(0, L2.CORE_NUM)
        in0_tensor = self.lm.gen_l2_tensor(ten, '', i_addrs[0], shape, feature_data_map, dtype=SHType.fp32)
        in1_tensor = self.lm.gen_l2_tensor(ten, '', i_addrs[1], shape, feature_data_map, dtype=SHType.fp32)
        out_tensor = self.lm.gen_l2_tensor(ten, '', o_addr, shape, feature_data_map, dtype=SHType.fp32)
        max_kn = self.kp.gen_kernel('Max', [in0_tensor, in1_tensor, out_tensor], name='max')
        return max_kn

    def gen_subexp_kn(self, i_addrs, o_addr, norm_or_remain_list, is_vector = False):
        ten = self.i_list[0]
        var0 = self.rc.normal_vars[0] if norm_or_remain_list[0] else self.rc.remain_vars[0]
        var1 = self.rc.normal_vars[1] if norm_or_remain_list[1] else self.rc.remain_vars[1]
        if is_vector:
            var1 = 1
        shape = (1, var0, var1)
        max_shape = (1, var0, 1)
        feature_data_map = create_data_map(1, L2.CORE_NUM)
        max_data_map = create_data_map(0, L2.CORE_NUM)
        in0_tensor = self.lm.gen_l2_tensor(ten, '', i_addrs[0], shape, feature_data_map, dtype=SHType.fp32)
        in1_tensor = self.lm.gen_l2_tensor(ten, '', i_addrs[1], max_shape, max_data_map, dtype=SHType.fp32)
        if is_vector:
            o_dtype = SHType.fp32
        else:
            o_dtype = ten.dtype
        out_tensor = self.lm.gen_l2_tensor(ten, '', o_addr, shape, feature_data_map, dtype=o_dtype)
        sub_exp_kn = self.kp.gen_kernel('SubExp', [in0_tensor, in1_tensor, out_tensor], name='sub_exp')
        return sub_exp_kn

    def gen_rds_kn(self, i_addr, o_addr, norm_or_remain_list):
        ten = self.i_list[0]
        var0 = self.rc.normal_vars[0] if norm_or_remain_list[0] else self.rc.remain_vars[0]
        var1 = self.rc.normal_vars[1] if norm_or_remain_list[1] else self.rc.remain_vars[1]
        i_shape = (var0, var1)
        o_shape = (var0, 1)
        feature_data_map = create_data_map(0, L2.CORE_NUM)
        in_tensor = self.lm.gen_l2_tensor(ten, '', i_addr, i_shape, feature_data_map, dtype=ten.dtype)
        out_tensor = self.lm.gen_l2_tensor(ten, '', o_addr, o_shape, feature_data_map, dtype=SHType.fp32)
        rds_kn = self.kp.gen_kernel('ReduceSum', [in_tensor, out_tensor], name='rds')
        return rds_kn

    def gen_v2t_kn(self, i_addr, o_addr, norm_or_remain_list):
        ten = self.i_list[0]
        var0 = self.rc.normal_vars[0] if norm_or_remain_list[0] else self.rc.remain_vars[0]
        var1 = self.rc.normal_vars[1] if norm_or_remain_list[1] else self.rc.remain_vars[1]
        i_shape = (var0 // L2.CORE_NUM, var1)
        o_shape = (var1 // 16, var0 // L2.CORE_NUM, 16)
        feature_data_map = create_data_map(0, L2.CORE_NUM)
        in_tensor = self.lm.gen_l2_tensor(ten, '', i_addr, i_shape, feature_data_map)
        dst_str = self.rc.gen_v2t_strides(2, i_shape, L2.DLT_UNITS)
        out_tensor = self.lm.gen_l2_tensor(ten, '', o_addr, o_shape, feature_data_map, strides=dst_str)
        kn = self.kp.gen_kernel('DLT', [in_tensor, out_tensor], name='dlt')
        return kn

    def gen_last_v2t_kn(self, i_addr, o_addr, norm_or_remain_list):
        ten = self.i_list[0]
        var0 = self.rc.normal_vars[0] if norm_or_remain_list[0] else self.rc.remain_vars[0]
        var1 = self._compute_per_tile_head_dim(2, True, is_compute=True)
        i_shape = (var0 // L2.CORE_NUM, var1)
        o_shape = (var1 // 16, var0 // L2.CORE_NUM, 16)
        feature_data_map = create_data_map(0, L2.CORE_NUM)
        in_tensor = self.lm.gen_l2_tensor(ten, '', i_addr, i_shape, feature_data_map)
        dst_str = self.rc.gen_v2t_strides(2, i_shape, L2.DLT_UNITS)
        out_tensor = self.lm.gen_l2_tensor(ten, '', o_addr, o_shape, feature_data_map, strides=dst_str)
        kn = self.kp.gen_kernel('DLT', [in_tensor, out_tensor], name='dlt')
        return kn

    def gen_sp_last_v2t_kn(self, i_addr, o_addr, norm_or_remain_list):
        ten = self.i_list[0]
        var0 = self.rc.normal_vars[0] if norm_or_remain_list[0] else self.rc.remain_vars[0]
        var1 = self.rc.head_dim
        i_shape = (var0 // L2.CORE_NUM, var1)
        o_shape = (var1 // 16, var0 // L2.CORE_NUM, 16)
        feature_data_map = create_data_map(0, L2.CORE_NUM)
        in_tensor = self.lm.gen_l2_tensor(ten, '', i_addr, i_shape, feature_data_map)
        dst_str = self.rc.gen_v2t_strides(2, i_shape, L2.DLT_UNITS)
        out_tensor = self.lm.gen_l2_tensor(ten, '', o_addr, o_shape, feature_data_map, strides=dst_str)
        kn = self.kp.gen_kernel('DLT', [in_tensor, out_tensor], name='dlt')
        return kn

    def gen_mm2_kn(self, i_addr, o_addr, norm_or_remain_list, iter_no, full_head = False):
        ten = self.i_list[0]
        var0 = self.rc.normal_vars[0] if norm_or_remain_list[0] else self.rc.remain_vars[0]
        var1 = self.rc.normal_vars[1] if norm_or_remain_list[1] else self.rc.remain_vars[1]
        per_tile_head_dim = self._compute_per_tile_head_dim(2, True, is_compute=True)
        f_shape = (var1 // 16, var0, 16)
        w_shape = (per_tile_head_dim // 16, var1 // 16, 16, 16)
        o_shape = (per_tile_head_dim // 16, var0, 16)

        feature_data_map = create_data_map(1, L2.CORE_NUM)
        wt_ten = self.o_list[0]
        if full_head:
            offset = self.rc.var_list[0] * self.rc.head_dim * self.rc.i_size[0] + iter_no * self.rc.normal_vars[
                2] * per_tile_head_dim * self.rc.i_size[2]
        else:
            offset = self.rc.var_list[0] * self.rc.head_dim * self.rc.i_size[0] * 2 + iter_no * self.rc.normal_vars[
                2] * per_tile_head_dim * self.rc.i_size[2]
        f = self.lm.gen_l2_tensor(ten, '', i_addr, f_shape, feature_data_map)
        w = self.lm.gen_tcm_tensor(wt_ten, '', w_shape, None, None, self.o_list[1].addr + offset, wt_ten.dtype)
        dst_str = self.rc.gen_mm_dst_strides((var0, per_tile_head_dim), 4)
        o = self.lm.gen_l2_tensor(ten, ' ', o_addr, o_shape, feature_data_map, dst_str, dtype=SHType.fp32)
        mm2_kn = self.kp.gen_kernel('Gemm', [f, w, o], name='mm2')
        return mm2_kn

    def gen_sp_mm2_kn(self, i_addr, o_addr, norm_or_remain_list, iter_no):
        ten = self.i_list[0]
        var0 = self.rc.normal_vars[0] if norm_or_remain_list[0] else self.rc.remain_vars[0]
        var1 = self.rc.normal_vars[1] if norm_or_remain_list[1] else self.rc.remain_vars[1]
        per_tile_head_dim = self.rc.head_dim
        f_shape = (var1 // 16, var0, 16)
        w_shape = (per_tile_head_dim // 16, var1 // 16, 16, 16)
        o_shape = (per_tile_head_dim // 16, var0, 16)

        feature_data_map = create_data_map(1, L2.CORE_NUM)
        wt_ten = self.o_list[0]
        offset = self.rc.var_list[0] * self.rc.head_dim * self.rc.i_size[0] * 2 + iter_no * self.rc.normal_vars[
            2] * per_tile_head_dim * self.rc.i_size[2]
        f = self.lm.gen_l2_tensor(ten, '', i_addr, f_shape, feature_data_map)
        w = self.lm.gen_tcm_tensor(wt_ten, '', w_shape, None, None, self.o_list[1].addr + offset, wt_ten.dtype)
        dst_str = self.rc.gen_mm_dst_strides((var0, per_tile_head_dim), 4)
        o = self.lm.gen_l2_tensor(ten, ' ', o_addr, o_shape, feature_data_map, dst_str, dtype=SHType.fp32)
        mm2_kn = self.kp.gen_kernel('Gemm', [f, w, o], name='mm2')
        return mm2_kn

    def gen_update_global_max_kn(self, i_addrs, o_addr, norm_or_remain_list):
        ten = self.i_list[0]
        var0 = self.rc.normal_vars[0] if norm_or_remain_list[0] else self.rc.remain_vars[0]
        var1 = self.rc.normal_vars[1] if norm_or_remain_list[1] else self.rc.remain_vars[1]
        i_shape = (var0, var1)
        o_shape = (var0, 1)
        feature_data_map = create_data_map(0, L2.CORE_NUM)
        in0_tensor = self.lm.gen_l2_tensor(ten, '', i_addrs[0], i_shape, feature_data_map, dtype=SHType.fp32)
        in1_tensor = self.lm.gen_l2_tensor(ten, '', i_addrs[1], o_shape, feature_data_map, dtype=SHType.fp32)
        out_tensor = self.lm.gen_l2_tensor(ten, '', o_addr, o_shape, feature_data_map, dtype=SHType.fp32)
        kn = self.kp.gen_kernel('UpdateGlobalMax', [in0_tensor, in1_tensor, out_tensor], name='update')
        return kn

    def gen_mul_add_kn(self, i_addrs, o_addr, norm_or_remain):
        ten = self.i_list[0]
        var0 = self.rc.normal_vars[0] if norm_or_remain else self.rc.remain_vars[0]
        shape = (var0, 1)
        data_map = create_data_map(0, L2.CORE_NUM)
        in0_tensor = self.lm.gen_l2_tensor(ten, '', i_addrs[0], shape, data_map, dtype=SHType.fp32)
        in1_tensor = self.lm.gen_l2_tensor(ten, '', i_addrs[1], shape, data_map, dtype=SHType.fp32)
        in2_tensor = self.lm.gen_l2_tensor(ten, '', i_addrs[2], shape, data_map, dtype=SHType.fp32)
        out_tensor = self.lm.gen_l2_tensor(ten, '', o_addr, shape, data_map, dtype=SHType.fp32)
        add_mul_kn = self.kp.gen_kernel('MulAdd', [in0_tensor, in1_tensor, in2_tensor, out_tensor], name='muladd')
        return add_mul_kn

    def gen_add_mul_kn(self, i_addrs, o_addr, norm_or_remain):
        ten = self.i_list[0]
        var0 = self.rc.normal_vars[0] if norm_or_remain else self.rc.remain_vars[0]
        per_tile_head_dim = self._compute_per_tile_head_dim(2, True, is_compute=True)
        data_map = create_data_map(0, L2.CORE_NUM)
        in0_tensor = self.lm.gen_l2_tensor(ten, '', i_addrs[0], (var0, per_tile_head_dim), data_map, dtype=SHType.fp32)
        in1_tensor = self.lm.gen_l2_tensor(ten, '', i_addrs[1], (var0, per_tile_head_dim), data_map, dtype=SHType.fp32)
        in2_tensor = self.lm.gen_l2_tensor(ten, '', i_addrs[2], (var0, 1), data_map, dtype=SHType.fp32)
        out_tensor = self.lm.gen_l2_tensor(ten, '', o_addr, (var0, per_tile_head_dim), data_map, dtype=SHType.fp32)
        add_mul_kn = self.kp.gen_kernel('AddMul', [in0_tensor, in1_tensor, in2_tensor, out_tensor], name='AddMul')
        return add_mul_kn

    def gen_sp_add_mul_kn(self, i_addrs, o_addr, norm_or_remain):
        ten = self.i_list[0]
        var0 = self.rc.normal_vars[0] if norm_or_remain else self.rc.remain_vars[0]
        per_tile_head_dim = self.rc.head_dim
        data_map = create_data_map(0, L2.CORE_NUM)
        in0_tensor = self.lm.gen_l2_tensor(ten, '', i_addrs[0], (var0, per_tile_head_dim), data_map, dtype=SHType.fp32)
        in1_tensor = self.lm.gen_l2_tensor(ten, '', i_addrs[1], (var0, per_tile_head_dim), data_map, dtype=SHType.fp32)
        in2_tensor = self.lm.gen_l2_tensor(ten, '', i_addrs[2], (var0, 1), data_map, dtype=SHType.fp32)
        out_tensor = self.lm.gen_l2_tensor(ten, '', o_addr, (var0, per_tile_head_dim), data_map, dtype=SHType.fp32)
        add_mul_kn = self.kp.gen_kernel('AddMul', [in0_tensor, in1_tensor, in2_tensor, out_tensor], name='AddMul')
        return add_mul_kn

    def gen_mul_kn(self, i_addrs, o_addr, norm_or_remain):
        ten = self.i_list[0]
        var0 = self.rc.normal_vars[0] if norm_or_remain else self.rc.remain_vars[0]
        per_tile_head_dim = self._compute_per_tile_head_dim(2, True, is_compute=True)
        io_shape = (var0, per_tile_head_dim)
        vec_shape = (var0, 1)
        data_map = create_data_map(0, L2.CORE_NUM)
        i0_tensor = self.lm.gen_l2_tensor(ten, '', i_addrs[0], io_shape, data_map, dtype=SHType.fp32)
        i1_tensor = self.lm.gen_l2_tensor(ten, '', i_addrs[1], vec_shape, data_map, dtype=SHType.fp32)
        o_tensor = self.lm.gen_l2_tensor(ten, '', o_addr, io_shape, data_map, dtype=SHType.fp32)
        kn = self.kp.gen_kernel('Mul', [i0_tensor, i1_tensor, o_tensor], name='mul', attrs={'broadcast': 'm_packed'})
        return kn

    def gen_sp_mul_kn(self, i_addrs, o_addr, norm_or_remain):
        ten = self.i_list[0]
        var0 = self.rc.normal_vars[0] if norm_or_remain else self.rc.remain_vars[0]
        per_tile_head_dim = self.rc.head_dim
        io_shape = (var0, per_tile_head_dim)
        vec_shape = (var0, 1)
        data_map = create_data_map(0, L2.CORE_NUM)
        i0_tensor = self.lm.gen_l2_tensor(ten, '', i_addrs[0], io_shape, data_map, dtype=SHType.fp32)
        i1_tensor = self.lm.gen_l2_tensor(ten, '', i_addrs[1], vec_shape, data_map, dtype=SHType.fp32)
        o_tensor = self.lm.gen_l2_tensor(ten, '', o_addr, io_shape, data_map, dtype=SHType.fp32)
        kn = self.kp.gen_kernel('Mul', [i0_tensor, i1_tensor, o_tensor], name='mul', attrs={'broadcast': 'm_packed'})
        return kn

    def gen_div_kn(self, i_addrs, o_addr, norm_or_remain):
        ten = self.i_list[0]
        var0 = self.rc.normal_vars[0] if norm_or_remain else self.rc.remain_vars[0]
        per_tile_head_dim = self._compute_per_tile_head_dim(2, True, is_compute=True)
        io_shape = (var0, per_tile_head_dim)
        vec_shape = (var0, 1)
        data_map = create_data_map(0, L2.CORE_NUM)
        i0_tensor = self.lm.gen_l2_tensor(ten, '', i_addrs[0], io_shape, data_map, dtype=SHType.fp32)
        i1_tensor = self.lm.gen_l2_tensor(ten, '', i_addrs[1], vec_shape, data_map, dtype=SHType.fp32)
        o_tensor = self.lm.gen_l2_tensor(ten, '', o_addr, io_shape, data_map, dtype=self.o_list[0].dtype)
        kn = self.kp.gen_kernel('Div', [i0_tensor, i1_tensor, o_tensor], name='div', attrs={'broadcast': 'm_packed'})
        return kn

    def gen_sp_div_kn(self, i_addrs, o_addr, norm_or_remain):
        ten = self.i_list[0]
        var0 = self.rc.normal_vars[0] if norm_or_remain else self.rc.remain_vars[0]
        per_tile_head_dim = self.rc.head_dim
        io_shape = (var0, per_tile_head_dim)
        vec_shape = (var0, 1)
        data_map = create_data_map(0, L2.CORE_NUM)
        i0_tensor = self.lm.gen_l2_tensor(ten, '', i_addrs[0], io_shape, data_map, dtype=SHType.fp32)
        i1_tensor = self.lm.gen_l2_tensor(ten, '', i_addrs[1], vec_shape, data_map, dtype=SHType.fp32)
        o_tensor = self.lm.gen_l2_tensor(ten, '', o_addr, io_shape, data_map, dtype=self.o_list[0].dtype)
        kn = self.kp.gen_kernel('Div', [i0_tensor, i1_tensor, o_tensor], name='div', attrs={'broadcast': 'm_packed'})
        return kn

    def gen_add_kn(self, i_addrs, o_addr, norm_or_remain):
        ten = self.i_list[0]
        var0 = self.rc.normal_vars[0] if norm_or_remain else self.rc.remain_vars[0]
        per_tile_head_dim = self._compute_per_tile_head_dim(2, True, is_compute=True)
        shape = (var0, per_tile_head_dim)
        data_map = create_data_map(0, L2.CORE_NUM)
        i0_tensor = self.lm.gen_l2_tensor(ten, '', i_addrs[0], shape, data_map, dtype=SHType.fp32)
        i1_tensor = self.lm.gen_l2_tensor(ten, '', i_addrs[1], shape, data_map, dtype=SHType.fp32)
        o_tensor = self.lm.gen_l2_tensor(ten, '', o_addr, shape, data_map, dtype=SHType.fp32)
        kn = self.kp.gen_kernel('Add', [i0_tensor, i1_tensor, o_tensor], name='add')
        return kn

    def gen_mask_add_kn(self, i_addrs, o_addr, norm_or_remain):
        ten = self.i_list[0]
        var0 = self.rc.normal_vars[0] if norm_or_remain else self.rc.remain_vars[0]
        var1 = self.rc.normal_vars[1] if norm_or_remain else self.rc.remain_vars[1]
        i0_shape = (var0, var1)
        i1_shape = (L2.CORE_NUM, var1)
        o_shape = (var0, var1)
        data_map = create_data_map(0, L2.CORE_NUM)
        i0_tensor = self.lm.gen_l2_tensor(ten, '', i_addrs[0], i0_shape, data_map, dtype=SHType.fp32)
        i1_tensor = self.lm.gen_l2_tensor(ten, '', i_addrs[1], i1_shape, data_map, dtype=self.i_list[0].dtype)
        o_tensor = self.lm.gen_l2_tensor(ten, '', o_addr, o_shape, data_map, dtype=SHType.fp32)
        kn = self.kp.gen_kernel('Add', [i0_tensor, i1_tensor, o_tensor], name='add', attrs={'broadcast': 'n'})
        return kn

    def gen_load_mask_kn(self, mask_addr, norm_or_remain = True, addr_gens=None):
        mask_ten = self.i_list[3]
        var = self.rc.normal_vars[1] if norm_or_remain else self.rc.remain_vars[1]
        shape = (1, var)
        data_map = create_data_map(core_idx=0, cores=L2.CORE_NUM)
        tcm_mask = self.lm.gen_tcm_tensor(mask_ten, '', shape, addr_gens, None, addr=0)
        dst_str = None
        l2_mask = self.lm.gen_l2_tensor(mask_ten, '', mask_addr, shape, data_map, dst_str)
        kn = self.kp.gen_kernel('RDMA', [tcm_mask, l2_mask], name='load_mask', attrs='broadcast')
        return kn

    def gen_sp_add_kn(self, i_addrs, o_addr, norm_or_remain):
        ten = self.i_list[0]
        var0 = self.rc.normal_vars[0] if norm_or_remain else self.rc.remain_vars[0]
        per_tile_head_dim = self.rc.head_dim
        shape = (var0, per_tile_head_dim)
        data_map = create_data_map(0, L2.CORE_NUM)
        i0_tensor = self.lm.gen_l2_tensor(ten, '', i_addrs[0], shape, data_map, dtype=SHType.fp32)
        i1_tensor = self.lm.gen_l2_tensor(ten, '', i_addrs[1], shape, data_map, dtype=SHType.fp32)
        o_tensor = self.lm.gen_l2_tensor(ten, '', o_addr, shape, data_map, dtype=SHType.fp32)
        kn = self.kp.gen_kernel('Add', [i0_tensor, i1_tensor, o_tensor], name='add')
        return kn

    def gen_noc_store_kn(self, o_addr, norm_or_remain = True, need_tiling = False, batch=None, addr_gen=None):
        o_ten = self.o_list[0]
        var = self.rc.normal_vars[0] if norm_or_remain else self.rc.remain_vars[0]
        per_tile_head_dim = self._compute_per_tile_head_dim(3, need_tiling)
        offset = per_tile_head_dim * var // L2.CORE_NUM * self.rc.o_size[0]
        shape = (per_tile_head_dim // self.rc.c16, var, self.rc.c16)

        src_str = self.rc.gen_out_src_strides(self.param.stage_flag, norm_or_remain, need_tiling)
        data_map = create_data_map(1, L2.CORE_NUM)

        dst_str = self.rc.gen_out_tcm_dst_strides(self.param.stage_flag, norm_or_remain, batch)
        l2_o = self.lm.gen_l2_tensor(o_ten, '', o_addr + offset, shape, data_map, src_str)
        tcm_o = self.lm.gen_tcm_tensor(o_ten, '', shape, addr_gen, dst_str, addr=0, loc=BufferType.NOC_TCM)
        kn = self.kp.gen_kernel('WDMA', [l2_o, tcm_o], name='noc_store')
        return kn


class MLAKnGenerator(object):

    def __init__(self, i_list, o_list, remap_cell, stage_flag, addr_gens) -> None:
        self.i_list = i_list
        self.o_list = o_list
        self.rc = remap_cell
        self.kp = KernelPool(i_list)
        self.lm = L2BufferManager()
        self.addr_gens = addr_gens
        self.stage_flag = stage_flag

    def gen_load_nope_q_kn(self, loc_map, tiling_status, head_no = 0):
        nope_q_ten = self.i_list[0]
        data_map = create_data_map(core_idx=1, cores=L2.CORE_NUM)
        var = self.rc.normal_vars[0] if (tiling_status == SplitMode.NORMAL) else self.rc.remain_vars[0]
        per_tile_head_dim = self.rc.head_dims[0]
        offset = self.rc.var_list[0] * per_tile_head_dim * self.rc.i_size[0]
        shape = (per_tile_head_dim // self.rc.c16, var, self.rc.c16)
        src_str = self.rc.gen_nope_q_tcm_strides(nope_q_ten, SplitMode.NORMAL, self.stage_flag)
        tcm_nope_q = self.lm.gen_tcm_tensor(nope_q_ten,
                                            '',
                                            shape,
                                            self.addr_gens[0] if self.stage_flag == GraphMode.DECODE else None,
                                            src_str,
                                            addr=0 if (self.stage_flag == GraphMode.DECODE) else nope_q_ten.addr + head_no * offset)
        dst_str = self.rc.gen_nope_q_l2_strides(self.stage_flag, tiling_status)
        l2_nope_q = self.lm.gen_l2_tensor(nope_q_ten, '', loc_map['q_nope_addr'], shape, data_map, dst_str)
        kn = self.kp.gen_kernel('RDMA', [tcm_nope_q, l2_nope_q], name='load_nope_q')
        return kn

    def gen_load_rope_q_kn(self, loc_map, tiling_status, head_no = 0):
        rope_q_ten = self.i_list[1]
        data_map = create_data_map(core_idx=1, cores=L2.CORE_NUM)
        var = self.rc.normal_vars[0] if (tiling_status == SplitMode.NORMAL) else self.rc.remain_vars[0]
        per_tile_head_dim = self.rc.head_dims[2]
        offset = self.rc.var_list[0] * per_tile_head_dim * self.rc.i_size[0]
        shape = (per_tile_head_dim // self.rc.c16, var, self.rc.c16)
        src_str = self.rc.gen_rope_q_tcm_strides(rope_q_ten, SplitMode.NORMAL, self.stage_flag)
        tcm_rope_q = self.lm.gen_tcm_tensor(rope_q_ten,
                                            '',
                                            shape,
                                            self.addr_gens[1] if self.stage_flag == GraphMode.DECODE else None,
                                            src_str,
                                            addr=0 if (self.stage_flag == GraphMode.DECODE) else rope_q_ten.addr + head_no * offset)
        dst_str = self.rc.gen_rope_q_l2_strides(self.stage_flag, tiling_status)
        l2_rope_q = self.lm.gen_l2_tensor(rope_q_ten, '', loc_map['q_rope_addr'], shape, data_map, dst_str)
        kn = self.kp.gen_kernel('RDMA', [tcm_rope_q, l2_rope_q], name='load_rope_q')
        return kn
    def gen_load_latent_kv_kn(self, loc_map, tiling_status, past_kv_len=None):
        k_ten = self.i_list[3]
        addr = loc_map['latent_kv_addr']
        per_tile_head_dim = self.rc.head_dims[1]
        if tiling_status == SplitMode.NORMAL:
            var = self.rc.normal_vars[1]
        else:
            var = self.rc.remain_vars[1]
        shape = (var // 16, per_tile_head_dim // 16, 16, 16)
        if past_kv_len != None:
            var = past_kv_len
            shape = (past_kv_len, per_tile_head_dim // 16, 16, 16)
        src_str = self.rc.gen_latent_kv_tcm_strides(self.stage_flag, tiling_status, True, var)
        data_map = create_data_map(2, L2.CORE_NUM)
        tcm_kv = self.lm.gen_tcm_tensor(k_ten, '', shape, None, src_str, addr=0)
        dst_str = self.rc.gen_latent_kv_l2_strides(self.stage_flag, tiling_status, dynamic_var=var)
        l2_kv = self.lm.gen_l2_tensor(k_ten, '', addr, shape, data_map, dst_str, dtype=self.i_list[0].dtype)
        kn = self.kp.gen_kernel('RDMA', [tcm_kv, l2_kv], name='load_latent_kv')
        return kn

    def gen_load_rope_k_kn(self, loc_map, tiling_status, past_kv_len=None):
        k_ten = self.i_list[2]
        addr = loc_map['pe_cache_addr']
        per_tile_head_dim = self.rc.head_dims[3]
        if tiling_status == SplitMode.NORMAL:
            var = self.rc.normal_vars[1]
        else:
            var = self.rc.remain_vars[1]
        shape = (var // 16, per_tile_head_dim // 16, 16, 16)
        if past_kv_len != None:
            var = past_kv_len
            shape = (past_kv_len, per_tile_head_dim // 16, 16, 16)
        src_str = self.rc.gen_rope_k_tcm_strides(self.stage_flag, tiling_status, True, var)
        data_map = create_data_map(2, L2.CORE_NUM)
        tcm_rope_k = self.lm.gen_tcm_tensor(k_ten, '', shape, None, src_str, addr=0)
        dst_str = self.rc.gen_rope_k_l2_strides(self.stage_flag, tiling_status, dynamic_var=var)
        l2_k = self.lm.gen_l2_tensor(k_ten, '', addr, shape, data_map, dst_str, dtype=self.i_list[1].dtype)
        kn = self.kp.gen_kernel('RDMA', [tcm_rope_k, l2_k], name='load_rope_k')
        return kn

    def gen_load_kv_idx_kn(self, position, tcm_kv_idx_addr, var_unit):
        ten = self.i_list[position]
        shape = (var_unit,)
        data_map = ParallelDataMap(1, L2.CORE_NUM, [i for i in range(L2.CORE_NUM)])
        tcm_kv_idx = self.lm.gen_tcm_tensor(ten, '', shape, None, None, addr=tcm_kv_idx_addr, dtype=self.i_list[position].dtype)
        l2_kv_idx = self.lm.gen_l2_tensor(ten, '', 0, shape, data_map, dtype=self.i_list[position].dtype)
        kn = self.kp.gen_kernel('RDMA', [tcm_kv_idx, l2_kv_idx], name='load_idx')
        return kn

    def gen_noc_latent_kv_kn(self, loc_map, tiling_status, past_kv_len=None):
        k_ten = self.i_list[3]
        addr = loc_map['latent_kv_addr']
        per_tile_head_dim = self.rc.head_dims[1]
        if tiling_status == SplitMode.NORMAL:
            var = self.rc.normal_vars[1]
        else:
            var = self.rc.remain_vars[1]
        shape = (var // 16, per_tile_head_dim // 16, 16, 16)
        if past_kv_len != None:
            var = past_kv_len
            shape = (var, per_tile_head_dim // 16, 16, 16)
        strides = self.rc.gen_latent_kv_l2_strides(self.stage_flag, tiling_status, dynamic_var=var)
        data_map = create_data_map(2, L2.CORE_NUM)
        cur_kv = self.lm.gen_l2_tensor(k_ten, '', addr, shape, data_map, strides, dtype=self.i_list[0].dtype)
        other_kv = self.lm.gen_noc_tensor(k_ten, '', addr, shape, data_map, strides, dtype=self.i_list[0].dtype)
        kn = self.kp.gen_kernel('WDMA', [cur_kv, other_kv], name='noc_latent_kv')
        return kn

    def gen_noc_rope_k_kn(self, loc_map, tiling_status, past_kv_len=None):
        k_ten = self.i_list[2]
        addr = loc_map['pe_cache_addr']
        per_tile_head_dim = self.rc.head_dims[3]
        if tiling_status == SplitMode.NORMAL:
            var = self.rc.normal_vars[1]
        else:
            var = self.rc.remain_vars[1]
        shape = (var // 16, per_tile_head_dim // 16, 16, 16)
        if past_kv_len != None:
            var = past_kv_len
            shape = (var, per_tile_head_dim // 16, 16, 16)
        strides = self.rc.gen_rope_k_l2_strides(self.stage_flag, tiling_status, dynamic_var=var)
        data_map = create_data_map(2, L2.CORE_NUM)
        cur_kv = self.lm.gen_l2_tensor(k_ten, '', addr, shape, data_map, strides, dtype=self.i_list[1].dtype)
        other_kv = self.lm.gen_noc_tensor(k_ten, '', addr, shape, data_map, strides, dtype=self.i_list[1].dtype)
        kn = self.kp.gen_kernel('WDMA', [cur_kv, other_kv], name='noc_rope_k')
        return kn

    def gen_nope_mm1_kn(self, loc_map, q_tiling_status, k_tiling_status, core_id=0, past_kv_len=None, batch_no=None):
        ifeature_addr = loc_map['q_nope_addr']
        wt_addr = loc_map['latent_kv_addr']
        ofeature_addr = loc_map['nope_score_addr']
        ten = self.i_list[0]
        if self.stage_flag == GraphMode.PREFILL:
            var0 = self.rc.normal_vars[0] if q_tiling_status == SplitMode.NORMAL else self.rc.remain_vars[0]
            var1 = self.rc.normal_vars[1] if k_tiling_status == SplitMode.NORMAL else self.rc.remain_vars[1]
        else:
            var0 = 1
            var1 = past_kv_len * 16
            ifeature_addr = loc_map['q_nope_real_addr'] + batch_no * ten.ele_bytes * self.rc.head_dims[0]

        f_shape = (self.rc.head_dims[0] // 16, var0, 16)
        w_shape = (var1 // 16, self.rc.head_dims[1] // 16, 16, 16)
        o_shape = (var1 // 16, var0, 16)

        if self.stage_flag == 0:
            feature_data_map = create_data_map(1, L2.CORE_NUM)
        else:
            feature_data_map = create_data_map(0, 1)
        wt_data_map = create_data_map(2, L2.CORE_NUM)
        f = self.lm.gen_l2_tensor(ten, '', ifeature_addr, f_shape, feature_data_map)
        w = self.lm.gen_l2_tensor(ten, '', wt_addr, w_shape, wt_data_map)
        if self.stage_flag == GraphMode.PREFILL:
            dst_str = self.rc.gen_mm_dst_strides((var0, var1), 2)
        else:
            dst_str = None
        o = self.lm.gen_l2_tensor(ten, ' ', ofeature_addr, o_shape, feature_data_map, dst_str)
        mm1_kn = self.kp.gen_kernel('Gemm', [f, w, o], name='nope_mm1')
        if self.stage_flag == GraphMode.DECODE:
            mm1_kn.set_core_id([core_id])
        return mm1_kn

    def gen_rope_mm1_kn(self, loc_map, q_tiling_status, k_tiling_status, core_id=0, past_kv_len=None, batch_no=None):
        ifeature_addr = loc_map['q_rope_addr']
        wt_addr = loc_map['pe_cache_addr']
        ofeature_addr = loc_map['rope_score_addr']
        ten = self.i_list[0]
        if self.stage_flag == GraphMode.PREFILL:
            var0 = self.rc.normal_vars[0] if q_tiling_status == SplitMode.NORMAL else self.rc.remain_vars[0]
            var1 = self.rc.normal_vars[1] if k_tiling_status == SplitMode.NORMAL else self.rc.remain_vars[1]
        else:
            var0 = 1
            var1 = past_kv_len * 16
            ifeature_addr = loc_map['q_rope_real_addr']
            ifeature_addr = ifeature_addr + batch_no * ten.ele_bytes * self.rc.head_dims[3]

        f_shape = (self.rc.head_dims[2] // 16, var0, 16)
        w_shape = (var1 // 16, self.rc.head_dims[3] // 16, 16, 16)
        o_shape = (var1 // 16, var0, 16)

        feature_data_map = create_data_map(1, L2.CORE_NUM)
        wt_data_map = create_data_map(2, L2.CORE_NUM)
        f = self.lm.gen_l2_tensor(ten, '', ifeature_addr, f_shape, feature_data_map)
        w = self.lm.gen_l2_tensor(ten, '', wt_addr, w_shape, wt_data_map)
        if self.stage_flag == GraphMode.PREFILL:
            dst_str = self.rc.gen_mm_dst_strides((var0, var1), 2)
        else:
            dst_str = None
        o = self.lm.gen_l2_tensor(ten, ' ', ofeature_addr, o_shape, feature_data_map, dst_str)
        mm1_kn = self.kp.gen_kernel('Gemm', [f, w, o], name='rope_mm1')
        if self.stage_flag == GraphMode.DECODE:
            mm1_kn.set_core_id([core_id])
        return mm1_kn

    def gen_add_score_kn(self, loc_map, q_tiling_status, k_tiling_status, core_id=0, past_kv_len=None):
        lhs_addr = loc_map['nope_score_addr']
        rhs_addr = loc_map['rope_score_addr']
        out_addr = loc_map['add_score_addr']
        ten = self.i_list[0]
        var0 = self.rc.normal_vars[0] if q_tiling_status == SplitMode.NORMAL else self.rc.remain_vars[0]
        var1 = self.rc.normal_vars[1] if k_tiling_status == SplitMode.NORMAL else self.rc.remain_vars[1]

        shape = (var0, var1)
        if self.stage_flag == GraphMode.DECODE:
            data_map = create_data_map(0, 1)
            var0 = 1
            shape = (var0, past_kv_len * 16)
        else:
            data_map = create_data_map(0, L2.CORE_NUM)
        lhs = self.lm.gen_l2_tensor(ten, '', lhs_addr, shape, data_map)
        rhs = self.lm.gen_l2_tensor(ten, '', rhs_addr, shape, data_map)
        o = self.lm.gen_l2_tensor(ten, '', out_addr, shape, data_map)
        add_kn = self.kp.gen_kernel('Add', [lhs, rhs, o], name='add')
        if self.stage_flag == GraphMode.DECODE:
            add_kn.set_core_id([core_id])
        return add_kn

    def gen_muls_kn(self, loc_map, q_tiling_status, k_tiling_status, scale=1.0, core_id=0, past_kv_len=None):
        in_addr = loc_map['add_score_addr']
        out_addr = loc_map['scale_score_addr']
        ten = self.i_list[0]
        var0 = self.rc.normal_vars[0] if q_tiling_status == SplitMode.NORMAL else self.rc.remain_vars[0]
        var1 = self.rc.normal_vars[1] if k_tiling_status == SplitMode.NORMAL else self.rc.remain_vars[1]

        shape = (var0, var1)
        if self.stage_flag == GraphMode.DECODE:
            data_map = create_data_map(0, 1)
            var0 = 1
            shape = (var0, past_kv_len * 16)
        else:
            data_map = create_data_map(0, L2.CORE_NUM)
        in_tensor = self.lm.gen_l2_tensor(ten, '', in_addr, shape, data_map)
        scalar = self.lm.gen_scalar_tensor(ten, '', scalar=scale)
        out_tensor = self.lm.gen_l2_tensor(ten, '', out_addr, shape, data_map)
        muls_kn = self.kp.gen_kernel('Muls', [in_tensor, scalar, out_tensor], name='muls')
        if self.stage_flag == GraphMode.DECODE:
            muls_kn.set_core_id([core_id])
        return muls_kn

    def gen_load_mask_kn(self, loc_map, q_tiling_status, k_tiling_status):
        mask_ten = self.i_list[4]
        data_map = create_data_map(core_idx=1, cores=L2.CORE_NUM)
        var0 = self.rc.normal_vars[0] if q_tiling_status == SplitMode.NORMAL else self.rc.remain_vars[0]
        var1 = self.rc.var_list[2]

        shape = (var0, var1)
        src_str = None
        tcm_mask = self.lm.gen_tcm_tensor(mask_ten, '', shape, None, src_str, addr=self.i_list[4].addr)
        dst_str = self.rc.gen_mask_l2_strides(q_tiling_status)
        l2_mask = self.lm.gen_l2_tensor(mask_ten, '', loc_map['mask_addr'], shape, data_map, dst_str)
        kn = self.kp.gen_kernel('RDMA', [tcm_mask, l2_mask], name='load_mask')
        return kn

    def gen_add_mask_kn(self, loc_map, q_tiling_status, k_tiling_status, core_id=0, past_kv_len=None):
        lhs_addr = loc_map['scale_score_addr']
        rhs_addr = loc_map['mask_addr']
        out_addr = loc_map['masked_score_addr']
        ten = self.i_list[4]
        var0 = self.rc.normal_vars[0] if q_tiling_status == SplitMode.NORMAL else self.rc.remain_vars[0]
        var1 = self.rc.normal_vars[1] if k_tiling_status == SplitMode.NORMAL else self.rc.remain_vars[1]

        if self.stage_flag == GraphMode.DECODE:
            shape = (1, past_kv_len * 16)
            data_map = create_data_map(0, 1)
            rhs_strides = None
        else:
            shape = (var0, var1)
            data_map = create_data_map(0, L2.CORE_NUM)
            rhs_strides = self.rc.gen_mask_src_strides(var0, var1)
        lhs = self.lm.gen_l2_tensor(ten, '', lhs_addr, shape, data_map)
        rhs = self.lm.gen_l2_tensor(ten, '', rhs_addr, shape, data_map, strides=rhs_strides, dtype=ten.dtype)
        o = self.lm.gen_l2_tensor(ten, '', out_addr, shape, data_map)
        add_kn = self.kp.gen_kernel('Add', [lhs, rhs, o], name='add_mask')
        if self.stage_flag == GraphMode.DECODE:
            add_kn.set_core_id([core_id])
        return add_kn

    def gen_softmax_kn(self, loc_map, q_tiling_status, k_tiling_status, core_id=0, past_kv_len=None):
        in_addr = loc_map['masked_score_addr']
        out_addr = loc_map['attn_weight_addr']
        ten = self.i_list[4]
        var0 = self.rc.normal_vars[0] if q_tiling_status == SplitMode.NORMAL else self.rc.remain_vars[0]
        var1 = self.rc.normal_vars[1] if k_tiling_status == SplitMode.NORMAL else self.rc.remain_vars[1]
        if self.stage_flag == GraphMode.DECODE:
            shape = (1, past_kv_len * 16)
            data_map = create_data_map(0, 1)
            dst_strides = None
        else:
            shape = (var0, var1)
            data_map = create_data_map(0, L2.CORE_NUM)
            dst_strides = self.rc.gen_v2t_strides(q_tiling_status, k_tiling_status, SideMode.DST)
        in_ten = self.lm.gen_l2_tensor(ten, '', in_addr, shape, data_map)
        out_ten = self.lm.gen_l2_tensor(ten, '', out_addr, shape, data_map, strides=dst_strides, dtype=self.o_list[0].dtype)
        sm_kn = self.kp.gen_kernel('SoftMax', [in_ten, out_ten], name='softmax')
        if self.stage_flag == GraphMode.DECODE:
            sm_kn.set_core_id([core_id])
        return sm_kn

    def gen_tranpose_v_kn(self, loc_map, tiling_status, past_kv_len=None):
        in_addr = loc_map['latent_kv_addr']
        out_addr = loc_map['tranpose_v_addr']
        ten = self.i_list[4]
        if tiling_status == SplitMode.NORMAL:
            var = self.rc.normal_vars[1]
        else:
            var = self.rc.remain_vars[1]
        per_tile_head_dim = self.rc.head_dims[-1]
        if past_kv_len != None:
            var = past_kv_len
            shape = (past_kv_len, per_tile_head_dim // 16, 4, 16)
        else:
            shape = (var // 16, per_tile_head_dim // 16, 4, 16)
        data_map = create_data_map(2, L2.CORE_NUM)
        dst_strides = self.rc.gen_tranpose_v_strides(tiling_status, SideMode.DST, past_kv_len)
        in_ten = self.lm.gen_l2_tensor(ten, '', in_addr, shape, data_map, dtype=self.o_list[0].dtype)
        out_ten = self.lm.gen_l2_tensor(ten, '', out_addr, shape, data_map, strides=dst_strides, dtype=self.o_list[0].dtype)
        dlt_kn = self.kp.gen_kernel('DLT', [in_ten, out_ten], name='transpose_v')
        return dlt_kn

    def gen_mm2_kn(self, loc_map, q_tiling_status, v_tiling_status, core_id=0, past_kv_len=None, batch_no=None):
        ifeature_addr = loc_map['attn_weight_addr']
        wt_addr = loc_map['tranpose_v_addr']
        ofeature_addr = loc_map['out_addr']
        ten = self.o_list[0]
        if self.stage_flag == GraphMode.PREFILL:
            var0 = self.rc.normal_vars[0] if q_tiling_status == SplitMode.NORMAL else self.rc.remain_vars[0]
            var1 = self.rc.normal_vars[1] if v_tiling_status == SplitMode.NORMAL else self.rc.remain_vars[1]
        else:
            var0 = 1
            var1 = past_kv_len * 16
            ofeature_addr = ofeature_addr + +batch_no * self.rc.c16 * self.rc.o_size[0]

        f_shape = (var1 // 16, var0, 16)
        w_shape = (self.rc.head_dims[-1] // 16, var1 // 16, 16, 16)
        o_shape = (self.rc.head_dims[-1] // 16, var0, 16)
        feature_data_map = create_data_map(1, L2.CORE_NUM)
        wt_data_map = create_data_map(2, L2.CORE_NUM)
        f = self.lm.gen_l2_tensor(ten, '', ifeature_addr, f_shape, feature_data_map)
        w = self.lm.gen_l2_tensor(ten, '', wt_addr, w_shape, wt_data_map)
        if self.stage_flag == GraphMode.DECODE:
            w1 = self.rc.head_dims[-1]
            dst_strides = [[1, 1, w1 // 16, 1], [1, 0, 4, 0]]
        else:
            dst_strides = None
        o = self.lm.gen_l2_tensor(ten, ' ', ofeature_addr, o_shape, feature_data_map, strides=dst_strides)
        mm2_kn = self.kp.gen_kernel('Gemm', [f, w, o], name='mm2')
        if self.stage_flag == GraphMode.DECODE:
            mm2_kn.set_core_id([core_id])
        return mm2_kn

    def gen_store_kn(self, loc_map, tiling_status, head_no = 0):
        ten = self.o_list[0]
        data_map = create_data_map(core_idx=1, cores=L2.CORE_NUM)
        var = self.rc.normal_vars[0] if (tiling_status == SplitMode.NORMAL) else self.rc.remain_vars[0]
        per_tile_head_dim = self.rc.head_dims[0]
        offset = self.rc.var_list[0] * per_tile_head_dim * self.rc.i_size[0]
        shape = (per_tile_head_dim // self.rc.c16, var, self.rc.c16)
        src_str = self.rc.gen_out_l2_src_strides(self.stage_flag, SplitMode.NORMAL)
        l2_o = self.lm.gen_l2_tensor(ten, '', loc_map['out_addr'], shape, data_map, src_str)
        dst_str = self.rc.gen_out_tcm_dst_strides(self.stage_flag, tiling_status)
        tcm_o = self.lm.gen_tcm_tensor(ten,
                                       '',
                                       shape,
                                       self.addr_gens[-1] if self.stage_flag == GraphMode.DECODE else None,
                                       dst_str,
                                       addr=0 if (self.stage_flag == GraphMode.DECODE) else ten.addr + head_no * offset)
        kn = self.kp.gen_kernel('WDMA', [l2_o, tcm_o], name='store')
        return kn

    def gen_mask(self, l2_buffer, cur_kv_len, core_id = 0):
        l2_addr = l2_buffer['mask_addr'] + core_id * L2.L2_SIZE
        ten = self.i_list[3]
        shape = (1, ((cur_kv_len * 16) + 63) / 64 * 64)
        data_map = ParallelDataMap(1, L2.CORE_NUM, [i for i in range(L2.CORE_NUM)])
        nop = self.lm.gen_l2_tensor(
            ten,
            'nop',
            l2_addr,
            shape,
            data_map,
        )
        l2_mask = self.lm.gen_l2_tensor(
            ten,
            'l2_mask_',
            l2_addr,
            shape,
            data_map,
        )
        return [nop, l2_mask]

    def gen_dlt_feature_kn(self, i_addr, o_addr, k):
        q_ten = self.i_list[0]
        data_map = create_data_map(0, L2.CORE_NUM)
        var = L2.CORE_NUM
        shape = (k // self.rc.c16, var, self.rc.c16)
        # if need_tiling:
        dst_strides = [[2, var, (k // self.rc.c16), 1], [1, (k // self.rc.c16) * 2, 2, 0]]
        src_q = self.lm.gen_l2_tensor(q_ten, '', i_addr, shape, data_map, None)
        dst_q = self.lm.gen_l2_tensor(q_ten, '', o_addr, shape, data_map, dst_strides)
        kn = self.kp.gen_kernel('DLT', [src_q, dst_q], name='transpose')
        return kn
