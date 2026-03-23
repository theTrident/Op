from AGOPS.utility import L2, SHType
from AGOPS.operator_compiler.kernel.tensor.tensor_kernel import TensorKernel, TensorOpMode


class ConvKernel(TensorKernel):

    def __init__(self, name: str) -> None:
        super().__init__(name)

    def lowering(self) -> list:
        self.parse_cfgs()
        self.set_cfgs()
        return [self.cfg_manager]

    def parse_cfgs(self):
        self.set_cfg_var(self.cfg_items.b_op_mode, TensorOpMode.conv)
        
        b, ih, ich, iw, icl = self.tensor_in_list[0].shape
        _, oh, och, ow, ocl = self.tensor_out_list[0].shape
        # about feature
        assert b == 4 or b == 1
        if b == 1 and self.tensor_in_list[0].core_map.axis == -2 and ow // self.tensor_in_list[0].core_map.tile_num > 0:
            iw = iw // self.tensor_in_list[0].core_map.tile_num
        self.set_cfg_var(self.cfg_items.b_i_h, ih)
        self.set_cfg_var(self.cfg_items.b_i_c, ich * icl)
        self.set_cfg_var(self.cfg_items.b_i_w, iw)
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

        if b == 1 and self.tensor_out_list[0].core_map.axis == -2 and ow // self.tensor_in_list[0].core_map.tile_num > 0:
            ow = ow // self.tensor_out_list[0].core_map.tile_num
        self.set_cfg_var(self.cfg_items.b_o_h, oh)
        self.set_cfg_var(self.cfg_items.b_o_c, och * ocl)
        self.set_cfg_var(self.cfg_items.b_o_w, ow)
        out_addr = self.tensor_out_list[0].addr
        self.set_cfg_var(self.cfg_items.b_oaddr, out_addr // L2.TENSOR_UNITS)
        if self.tensor_out_list[0].dtype == SHType.fp32:
            self.set_cfg_var(self.cfg_items.b_out32_en, 1)
        # const attr
        kh, kw = self.attrs["kernel_shape"]
        self.set_cfg_var(self.cfg_items.b_kh, kh)
        self.set_cfg_var(self.cfg_items.b_kw, kw)
        sh, sw = self.attrs["strides"]
        self.set_cfg_var(self.cfg_items.b_hstride, sh)
        self.set_cfg_var(self.cfg_items.b_wstride, sw)
        tp, lp, bp, rp = self.attrs["pads"]
        self.set_cfg_var(self.cfg_items.b_tpad, tp)
        self.set_cfg_var(self.cfg_items.b_lpad, lp)
        self.set_cfg_var(self.cfg_items.b_bpad, bp)
        self.set_cfg_var(self.cfg_items.b_rpad, rp)
        if "out_4" in self.attrs and self.attrs["out_4"] == False:
            self.set_cfg_var(self.cfg_items.b_out4, 0)
        else:
            self.set_cfg_var(self.cfg_items.b_out4, 1)
        # about weight
        self.set_cfg_var(self.cfg_items.w_qos, 0xf)
        w_addr = self.tensor_in_list[1].addr
        self.set_cfg_var(self.cfg_items.w_src_wt_addr, w_addr)
        if self.tensor_in_list[1].addr_generator != None:
            self.set_cfg_var(self.cfg_items.w_wt_base_en, 1)
        self.set_cfg_var(self.cfg_items.w_k_len, min(64, ich * kh * kw))
        self.set_cfg_var(self.cfg_items.w_k_len_part, (ich * kh * kw + 63) // 64)
        self.set_cfg_var(self.cfg_items.w_n_len, 1)
        self.set_cfg_var(self.cfg_items.w_n_len_part, och)
        ## bias and cast param and lut
        if "bias" in self.attrs and self.attrs["bias"]:
            self.set_cfg_var(self.cfg_items.b_disable_autobias, 0)
            self.set_cfg_var(self.cfg_items.w_src_bias_addr, self.tensor_in_list[2].addr)
            self.set_cfg_var(self.cfg_items.b_bias_en, 1)
            self.set_cfg_var(self.cfg_items.w_bias_offset_l, self.tensor_in_list[2].tcm_region & 0x1)
            self.set_cfg_var(self.cfg_items.w_bias_offset_h, self.tensor_in_list[2].tcm_region >> 1)
        else:
            self.set_cfg_var(self.cfg_items.b_disable_autobias, 1)
