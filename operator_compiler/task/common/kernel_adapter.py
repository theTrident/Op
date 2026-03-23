class KernelAdapter(object):

    def __init__(self) -> None:
        ...

    def gen_fp8_attrs(self, idx=1):
        return {'cast_type': self.attrs['cast_type'], 'cast_bias': self.attrs['cast_bias']}

    def gen_var_mul_attrs(self):
        return {'alloc_new': True}

    def gen_align_attrs(self):
        return {'align_enable': True}

    def gen_gather_attrs(self, axis: int = 0):
        return {'rdma_mode': 'gather', 'axis': axis}

    def gen_params_group_idx(self, group_idx):
        return {'param_group_idx': group_idx}

    def gen_depad_attrs(self):
        return {'dlt_mode': 'depad_lax'}

    def gen_pad_attrs(self, pad_value: int = 0):
        return {'dlt_mode': 'pad_lax', 'pad_value': pad_value}

    def gen_mask_attrs(self, valid_len, left_index, right_index):
        attrs = {'valid_length': valid_len, 'left_index': left_index, 'right_index': right_index}
        return attrs

    def gen_softmax_attrs(self, is_large):
        if is_large:
            return {'softmax_pipe': 1, 'mn_mode': False}
        else:
            return {'softmax_pipe': 1}

    def gen_matmul_1_attrs(self, out_4_enable, lut_cal_en):
        return {'out_4': out_4_enable, "lut_cal_en": lut_cal_en}

    def gen_matmul_2_attrs(self, out_4_enable=True):
        res = dict()
        res['swap_weight_mode'] = True
        if not out_4_enable:
            res['out_4'] = False
        return res

    def gen_fill_param_attrs(self):
        return {'rdma_mode': 'fill_param'}