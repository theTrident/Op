from AGOPS.utility import Expr, L2, SHType, Weight, TernaryOp, BufferType
from AGOPS.operator_compiler.kernel.tensor.tensor_kernel import TensorKernel, TensorOpMode


class GemmKernel(TensorKernel):

    def __init__(self, name: str) -> None:
        super().__init__(name)

    def lowering(self) -> list:
        self.parse_cfgs()
        self.set_cfgs()
        if 'reuse' in self.attrs:
            self.modify_info['reuse'] = 1
        return [self.cfg_manager]

    def parse_cfgs(self):
        self.set_cfg_var(self.cfg_items.b_op_mode, TensorOpMode.gemm)
        # about feature
        kh, m, kl = self.tensor_in_list[0].shape
        self.set_cfg_var(self.cfg_items.b_i_h, 1)
        self.set_cfg_var(self.cfg_items.b_i_c, kh * kl)
        self.set_cfg_var(self.cfg_items.b_i_w, m // len(self.core_id))
        in_addr = self.tensor_in_list[0].addr // L2.TENSOR_UNITS
        self.set_cfg_var(self.cfg_items.b_iaddr, in_addr)
        in_end_addr = self.tensor_in_list[0].size // len(self.core_id) // L2.TENSOR_UNITS + in_addr
        self.set_cfg_var(self.cfg_items.b_iaddr_end, in_end_addr)
        if self.tensor_in_list[0].dtype == SHType.fp16:
            self.set_cfg_var(self.cfg_items.b_input_format, 0)
            self.set_cfg_var(self.cfg_items.b_output_format, 0)
        elif self.tensor_in_list[0].dtype == SHType.bf16:
            self.set_cfg_var(self.cfg_items.b_input_format, 1)
            self.set_cfg_var(self.cfg_items.b_output_format, 1)
        else:
            assert False
        # about output
        nh, _, nl = self.tensor_out_list[0].shape
        self.set_cfg_var(self.cfg_items.b_o_h, 1)
        self.set_cfg_var(self.cfg_items.b_o_c, nh * nl)
        self.set_cfg_var(self.cfg_items.b_o_w, m // len(self.core_id))
        out_addr = self.tensor_out_list[0].addr
        self.set_cfg_var(self.cfg_items.b_oaddr, out_addr // L2.TENSOR_UNITS)
        if self.tensor_out_list[0].dtype == SHType.fp32:
            self.set_cfg_var(self.cfg_items.b_out32_en, 1)
        if self.tensor_out_list[0].strides != None:
            self.set_cfg_var(self.cfg_items.b_out_remap, 1)
            self.set_cfg_var(self.cfg_items.b_dst_len0, self.tensor_out_list[0].strides[0][0])
            self.set_cfg_var(self.cfg_items.b_dst_len1, self.tensor_out_list[0].strides[0][1])
            self.set_cfg_var(self.cfg_items.b_dst_len2, self.tensor_out_list[0].strides[0][2])
            self.set_cfg_var(self.cfg_items.b_dst_len3, self.tensor_out_list[0].strides[0][3])
            self.set_cfg_var(self.cfg_items.b_dst_str0, self.tensor_out_list[0].strides[1][0])
            self.set_cfg_var(self.cfg_items.b_dst_str1, self.tensor_out_list[0].strides[1][1])
            self.set_cfg_var(self.cfg_items.b_dst_str2, self.tensor_out_list[0].strides[1][2])
            self.set_cfg_var(self.cfg_items.b_dst_str3, self.tensor_out_list[0].strides[1][3])
        # const attr
        self.set_cfg_var(self.cfg_items.b_kh, 1)
        self.set_cfg_var(self.cfg_items.b_kw, 1)
        self.set_cfg_var(self.cfg_items.b_hstride, 1)
        self.set_cfg_var(self.cfg_items.b_wstride, 1)
        if "out_4" in self.attrs and self.attrs["out_4"] == False:
            self.set_cfg_var(self.cfg_items.b_out4, 0)
        else:
            self.set_cfg_var(self.cfg_items.b_out4, 1)
        # about weight
        self.set_cfg_var(self.cfg_items.w_qos, 0xf)
        w_addr = self.tensor_in_list[1].addr
        if self.tensor_in_list[1].loc == BufferType.TCM:
            self.set_cfg_var(self.cfg_items.w_wt_offset_l, self.tensor_in_list[1].tcm_region & 0x1)
            self.set_cfg_var(self.cfg_items.w_wt_offset_h, self.tensor_in_list[1].tcm_region >> 1)
        self.set_cfg_var(self.cfg_items.w_src_wt_addr, w_addr)
        if self.tensor_in_list[1].addr_generator != None:
            self.set_cfg_var(self.cfg_items.w_wt_base_en, 1)
        if self.tensor_in_list[1].loc == BufferType.L2:
            self.set_cfg_var(self.cfg_items.w_wt_l2_en, 1)
            self.set_cfg_var(self.cfg_items.w_l2wt_remap_en, 1)
        elif self.tensor_in_list[1].loc == BufferType.Weight:
            self.set_cfg_var(self.cfg_items.b_disable_autowt, 1)
            unit = Weight.WEI_BUF_SIZE // 128
            self.set_cfg_var(self.cfg_items.b_wt_iaddr, self.tensor_in_list[1].addr // unit)
        if isinstance(kh, Expr):
            self.set_cfg_var(self.cfg_items.w_k_len, TernaryOp(kh, 8, "<"))
            self.set_cfg_var(self.cfg_items.w_k_len_part, TernaryOp((kh + 7) // 8, 1, ">"))
            self.set_cfg_var(self.cfg_items.w_n_len, 1)
            self.set_cfg_var(self.cfg_items.w_n_len_part, nh)
        # elif kh * nl * kl * 2 <= Weight.WEI_BUF_SIZE // 3:
        #     self.set_cfg_var(self.cfg_items.w_k_len, kh)
        #     self.set_cfg_var(self.cfg_items.w_k_len_part, 1)
        #     self.set_cfg_var(self.cfg_items.w_n_len, 1)
        #     self.set_cfg_var(self.cfg_items.w_n_len_part, nh)
        # else:
        #     max_kh = Weight.WEI_BUF_SIZE // 3 // (nl * kl * 2)
        #     k_part = (kh + max_kh - 1) // max_kh
        #     k_part = (k_part + 3) // 4 * 4
        #     self.set_cfg_var(self.cfg_items.w_k_len, (kh + k_part - 1) // k_part)
        #     self.set_cfg_var(self.cfg_items.w_k_len_part, k_part)
        #     self.set_cfg_var(self.cfg_items.w_n_len, 1)
        #     self.set_cfg_var(self.cfg_items.w_n_len_part, nh)
        else:
            perfer_kh = int(16 * 2 / self.tensor_in_list[1].ele_bytes)
            if kh >= perfer_kh:
                k_part = (kh + perfer_kh - 1) // perfer_kh
                self.set_cfg_var(self.cfg_items.w_k_len, perfer_kh)
                self.set_cfg_var(self.cfg_items.w_k_len_part, k_part)
                self.set_cfg_var(self.cfg_items.w_n_len, 1)
                self.set_cfg_var(self.cfg_items.w_n_len_part, nh)
            else:
                self.set_cfg_var(self.cfg_items.w_k_len, kh)
                self.set_cfg_var(self.cfg_items.w_k_len_part, 1)
                self.set_cfg_var(self.cfg_items.w_n_len, 1)
                self.set_cfg_var(self.cfg_items.w_n_len_part, nh)
        if "bias" in self.attrs and self.attrs["bias"]:
            self.set_cfg_var(self.cfg_items.b_disable_autobias, 0)
            self.set_cfg_var(self.cfg_items.w_src_bias_addr, self.tensor_in_list[2].addr)
            self.set_cfg_var(self.cfg_items.b_bias_en, 1)
            if self.tensor_in_list[2].addr_generator != None:
                self.set_cfg_var(self.cfg_items.w_bias_base_en, 1)
            self.set_cfg_var(self.cfg_items.w_bias_offset_l, self.tensor_in_list[2].tcm_region & 0x1)
            self.set_cfg_var(self.cfg_items.w_bias_offset_h, self.tensor_in_list[2].tcm_region >> 1)
        else:
            self.set_cfg_var(self.cfg_items.b_disable_autobias, 1)
        if "lut_cal_en" in self.attrs and self.attrs['lut_cal_en']:
            self.set_cfg_var(self.cfg_items.lut_calc_en, 1)
            self.set_cfg_var(self.cfg_items.b_out4, 0)
        if "weight_quant_mode" in self.attrs and self.attrs["weight_quant_mode"] == 1:
            assert len(self.tensor_in_list) > 2, f"kernnel name : {self.name}"
            self.set_cfg_var(self.cfg_items.w_cast_en, 1)
            para_addr = self.tensor_in_list[-1].addr
            self.set_cfg_var(self.cfg_items.w_cast_param_addr, para_addr)
            if self.tensor_in_list[-1].addr_generator != None:
                self.set_cfg_var(self.cfg_items.w_cast_param_base_en, 1)
            if self.tensor_in_list[1].dtype == SHType.int4:
                self.set_cfg_var(self.cfg_items.w_cast_int4, 1)
            if self.tensor_in_list[-1].loc == BufferType.TCM:
                self.set_cfg_var(self.cfg_items.w_ca_offset, self.tensor_in_list[-1].tcm_region)

        elif "cast_type" in self.attrs:
            if self.attrs["cast_type"] == "f8E4M3":
                self.set_cfg_var(self.cfg_items.w_cast_int4, 1)
                self.set_cfg_var(self.cfg_items.w_fp_cast_en, 1)
            elif self.attrs["cast_type"] == "f8E3M4":
                self.set_cfg_var(self.cfg_items.w_fp_cast_en, 1)
            else:
                assert False
            self.set_cfg_var(self.cfg_items.w_cast_bias, self.attrs["cast_bias"])

        # TODO fp16 cast
        ## attrs
        if "swap_weight_mode" in self.attrs and self.attrs["swap_weight_mode"]:
            self.set_cfg_var(self.cfg_items.b_wt_swap_en, 1)


class LutKernel(TensorKernel):

    def __init__(self, name: str) -> None:
        super().__init__(name)

    def lowering(self) -> list:
        self.parse_cfgs()
        self.set_cfgs()
        return [self.cfg_manager]

    def parse_cfgs(self):
        self.set_cfg_var(self.cfg_items.b_op_mode, TensorOpMode.bypass)
        # about feature
        kh, m, kl = self.tensor_in_list[0].shape
        self.set_cfg_var(self.cfg_items.b_i_h, 1)
        self.set_cfg_var(self.cfg_items.b_i_c, kh * kl)
        self.set_cfg_var(self.cfg_items.b_i_w, m // len(self.core_id))
        in_addr = self.tensor_in_list[0].addr // L2.TENSOR_UNITS
        self.set_cfg_var(self.cfg_items.b_iaddr, in_addr)
        in_end_addr = self.tensor_in_list[0].size // len(self.core_id) // L2.TENSOR_UNITS + in_addr
        self.set_cfg_var(self.cfg_items.b_iaddr_end, in_end_addr)
        if self.tensor_in_list[0].dtype == SHType.fp16:
            self.set_cfg_var(self.cfg_items.b_input_format, 0)
            self.set_cfg_var(self.cfg_items.b_output_format, 0)
        elif self.tensor_in_list[0].dtype == SHType.bf16:
            self.set_cfg_var(self.cfg_items.b_input_format, 1)
            self.set_cfg_var(self.cfg_items.b_output_format, 1)
        else:
            assert False
        # about output
        nh, _, nl = self.tensor_out_list[0].shape
        self.set_cfg_var(self.cfg_items.b_o_h, 1)
        self.set_cfg_var(self.cfg_items.b_o_c, nh * nl)
        self.set_cfg_var(self.cfg_items.b_o_w, m // len(self.core_id))
        out_addr = self.tensor_out_list[0].addr
        self.set_cfg_var(self.cfg_items.b_oaddr, out_addr // L2.TENSOR_UNITS)
        if self.tensor_out_list[0].dtype == SHType.fp32:
            self.set_cfg_var(self.cfg_items.b_out32_en, 1)
        if self.tensor_out_list[0].strides != None:
            self.set_cfg_var(self.cfg_items.b_dst_len0, self.tensor_out_list[0].strides[0][0])
            self.set_cfg_var(self.cfg_items.b_dst_len1, self.tensor_out_list[0].strides[0][1])
            self.set_cfg_var(self.cfg_items.b_dst_len2, self.tensor_out_list[0].strides[0][2])
            self.set_cfg_var(self.cfg_items.b_dst_len3, self.tensor_out_list[0].strides[0][3])
            self.set_cfg_var(self.cfg_items.b_dst_str0, self.tensor_out_list[0].strides[1][0])
            self.set_cfg_var(self.cfg_items.b_dst_str1, self.tensor_out_list[0].strides[1][1])
            self.set_cfg_var(self.cfg_items.b_dst_str2, self.tensor_out_list[0].strides[1][2])
            self.set_cfg_var(self.cfg_items.b_dst_str3, self.tensor_out_list[0].strides[1][3])
        # const attr
        self.set_cfg_var(self.cfg_items.b_kh, 1)
        self.set_cfg_var(self.cfg_items.b_kw, 1)
        self.set_cfg_var(self.cfg_items.b_hstride, 1)
        self.set_cfg_var(self.cfg_items.b_wstride, 1)
        self.set_cfg_var(self.cfg_items.b_disable_autobias, 1)
        self.set_cfg_var(self.cfg_items.b_disable_autowt, 1)
        # lut
        self.set_cfg_var(self.cfg_items.lut_calc_en, 1)
        if self.tensor_in_list[0].dtype == SHType.fp16:
            self.set_cfg_var(self.cfg_items.b_pooling_coe, 0x3c00)
        elif self.tensor_in_list[0].dtype == SHType.bf16:
            self.set_cfg_var(self.cfg_items.b_pooling_coe, 0x3f80)
        else:
            assert False
