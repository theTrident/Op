from AGOPS.utility import SHType


class KernelAdapter(object):

    def __init__(self, i_list) -> None:
        self.table = dict()
        self.i_list = i_list

    def gen_kv_cache_attrs(self, attrs, idx=1):
        if self.i_list[idx].dtype == SHType.fp8:
            return {'cast_type': attrs['cast_type'], 'cast_bias': attrs['cast_bias']}
        else:
            return {}

    def gen_var_mul_attrs(self):
        return {'alloc_new': True}

    def gen_align_attrs(self):
        return {'align_enable': True}

    def gen_gather_attrs(self, axis = 0):
        return {'rdma_mode': 'gather', 'axis': axis}

    def gen_params_group_idx(self, group_idx):
        return {'param_group_idx': group_idx}

    def gen_depad_attrs(self):
        return {'dlt_mode': 'depad_lax'}

    def gen_pad_attrs(self, pad_value = 0):
        return {'dlt_mode': 'pad_lax', 'pad_value': pad_value}

    def gen_mask_attrs(self, valid_len, left_index, right_index):
        attrs = {'valid_length': valid_len, 'left_index': left_index, 'right_index': right_index}
        return attrs

    def gen_softmax_attrs(self, is_large):
        if is_large:
            return {'softmax_pipe': 1, 'mn_mode': False}
        else:
            return {'softmax_pipe': 1}

    def set_addr_id(self, kernel, inter_addr_id):
        kernel.tensor_out_list[0].inter_addr_id = inter_addr_id

    def gen_matmul_1_attrs(self, out_4_enable, lut_cal_en):
        return {'out_4': out_4_enable, "lut_cal_en": lut_cal_en}

    def gen_matmul_2_attrs(self, out_4_enable=True):
        res = dict()
        res['swap_weight_mode'] = True
        if not out_4_enable:
            res['out_4'] = False
        return res

    def gen_sp_matmul_2_attrs(self, out_4_enable=True):
        res = dict()
        if not out_4_enable:
            res['out_4'] = False
        return res

    def gen_fill_param_attrs(self):
        return {'rdma_mode': 'fill_param'}
