from typing import Dict, Union
from AGOPS.operator_compiler.base import SHKernel
from AGOPS.utility import ConfigRegister, Expr, TensorConfig, ConfigRegs, BufferType, L2


class TensorOpMode:
    gemm = 0
    conv = 0
    bypass = 5


class TensorKernel(SHKernel):

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.cfg_manager = TensorConfig(self.name + "_cfg")
        self.cfg_items = ConfigRegs.Tensor
        self.cfg_vars: Dict[ConfigRegister, Union[int, Expr]] = {}

    def set_cfg_var(self, reg: ConfigRegister, val: Union[int, Expr]):
        self.cfg_vars[reg] = val

    def get_cfg_var(self, reg: ConfigRegister):
        return self.cfg_vars[reg]

    def process(self):
        self.set_core_id(self.tensor_in_list[0].core_map.tile_id_list)

    def parameter_check(self):
        assert self.tensor_in_list[0].loc == BufferType.L2
        assert self.tensor_out_list[0].loc == BufferType.L2
        assert self.tensor_in_list[0].addr % L2.TENSOR_UNITS == 0
        assert self.tensor_out_list[0].addr % L2.TENSOR_UNITS == 0
        assert self.tensor_in_list[0].core_map == self.tensor_out_list[0].core_map

    def set_cfgs(self):
        self.cfg_manager.set_b_op_mode(self.__check_var_and_update_modify_info(self.cfg_items.b_op_mode))
        self.cfg_manager.set_b_relu(self.__check_var_and_update_modify_info(self.cfg_items.b_relu_mode),
                                    self.__check_var_and_update_modify_info(self.cfg_items.b_relu_n),
                                    self.__check_var_and_update_modify_info(self.cfg_items.b_relu_zero))
        self.cfg_manager.set_b_disable_auto_wt(self.__check_var_and_update_modify_info(self.cfg_items.b_disable_autowt))
        self.cfg_manager.set_b_disable_auto_bias(self.__check_var_and_update_modify_info(self.cfg_items.b_disable_autobias))
        self.cfg_manager.set_b_wt_swap_en(self.__check_var_and_update_modify_info(self.cfg_items.b_wt_swap_en))
        self.cfg_manager.set_w_l2wt_remap_en(self.__check_var_and_update_modify_info(self.cfg_items.w_l2wt_remap_en))
        self.cfg_manager.set_b_bias_en(self.__check_var_and_update_modify_info(self.cfg_items.b_bias_en))
        self.cfg_manager.set_b_out32_en(self.__check_var_and_update_modify_info(self.cfg_items.b_out32_en))
        self.cfg_manager.set_b_input_format(self.__check_var_and_update_modify_info(self.cfg_items.b_input_format))
        self.cfg_manager.set_b_output_format(self.__check_var_and_update_modify_info(self.cfg_items.b_output_format))
        self.cfg_manager.set_lut_calc_en(self.__check_var_and_update_modify_info(self.cfg_items.lut_calc_en))
        self.cfg_manager.set_b_4iw_align(self.__check_var_and_update_modify_info(self.cfg_items.b_4iw_align))
        self.cfg_manager.set_b_4ow_align(self.__check_var_and_update_modify_info(self.cfg_items.b_4ow_align))
        self.cfg_manager.set_b_out4(self.__check_var_and_update_modify_info(self.cfg_items.b_out4))
        self.cfg_manager.set_b_out_remap(self.__check_var_and_update_modify_info(self.cfg_items.b_out_remap))
        self.cfg_manager.set_b_wt_iaddr(self.__check_var_and_update_modify_info(self.cfg_items.b_wt_iaddr))
        self.cfg_manager.set_b_dilation_stride(self.__check_var_and_update_modify_info(self.cfg_items.b_dilation_wstride),
                                               self.__check_var_and_update_modify_info(self.cfg_items.b_dilation_hstride))
        self.cfg_manager.set_b_stride(self.__check_var_and_update_modify_info(self.cfg_items.b_wstride),
                                      self.__check_var_and_update_modify_info(self.cfg_items.b_hstride))
        self.cfg_manager.set_b_kernel(self.__check_var_and_update_modify_info(self.cfg_items.b_kw),
                                      self.__check_var_and_update_modify_info(self.cfg_items.b_kh))
        self.cfg_manager.set_b_pad(self.__check_var_and_update_modify_info(self.cfg_items.b_lpad),
                                   self.__check_var_and_update_modify_info(self.cfg_items.b_rpad),
                                   self.__check_var_and_update_modify_info(self.cfg_items.b_tpad),
                                   self.__check_var_and_update_modify_info(self.cfg_items.b_bpad))
        self.cfg_manager.set_b_in(self.__check_var_and_update_modify_info(self.cfg_items.b_i_c),
                                  self.__check_var_and_update_modify_info(self.cfg_items.b_i_w),
                                  self.__check_var_and_update_modify_info(self.cfg_items.b_i_h))
        self.cfg_manager.set_b_out(self.__check_var_and_update_modify_info(self.cfg_items.b_o_c),
                                   self.__check_var_and_update_modify_info(self.cfg_items.b_o_w),
                                   self.__check_var_and_update_modify_info(self.cfg_items.b_o_h))
        self.cfg_manager.set_b_in_addr(self.__check_var_and_update_modify_info(self.cfg_items.b_iaddr))
        self.cfg_manager.set_b_in_addr_end(self.__check_var_and_update_modify_info(self.cfg_items.b_iaddr_end))
        self.cfg_manager.set_b_input_pad_value(self.__check_var_and_update_modify_info(self.cfg_items.b_input_pad_value))
        self.cfg_manager.set_b_out_addr(self.__check_var_and_update_modify_info(self.cfg_items.b_oaddr))
        self.cfg_manager.set_b_pooling_coe(self.__check_var_and_update_modify_info(self.cfg_items.b_pooling_coe))
        self.cfg_manager.set_b_dst_len([
            self.__check_var_and_update_modify_info(self.cfg_items.b_dst_len0),
            self.__check_var_and_update_modify_info(self.cfg_items.b_dst_len1),
            self.__check_var_and_update_modify_info(self.cfg_items.b_dst_len2),
            self.__check_var_and_update_modify_info(self.cfg_items.b_dst_len3)
        ])
        self.cfg_manager.set_b_dst_str([
            self.__check_var_and_update_modify_info(self.cfg_items.b_dst_str0),
            self.__check_var_and_update_modify_info(self.cfg_items.b_dst_str1),
            self.__check_var_and_update_modify_info(self.cfg_items.b_dst_str2),
            self.__check_var_and_update_modify_info(self.cfg_items.b_dst_str3)
        ])
        self.cfg_manager.set_w_src_wt_addr(self.__check_var_and_update_modify_info(self.cfg_items.w_src_wt_addr))
        self.cfg_manager.set_w_src_bias_addr(self.__check_var_and_update_modify_info(self.cfg_items.w_src_bias_addr))
        self.cfg_manager.set_w_n_len(self.__check_var_and_update_modify_info(self.cfg_items.w_n_len))
        self.cfg_manager.set_w_k_len(self.__check_var_and_update_modify_info(self.cfg_items.w_k_len))
        self.cfg_manager.set_w_n_len_part(self.__check_var_and_update_modify_info(self.cfg_items.w_n_len_part))
        self.cfg_manager.set_w_k_len_part(self.__check_var_and_update_modify_info(self.cfg_items.w_k_len_part))
        self.cfg_manager.set_w_addr_id(self.__check_var_and_update_modify_info(self.cfg_items.w_addr_id))
        self.cfg_manager.set_w_qos(self.__check_var_and_update_modify_info(self.cfg_items.w_qos))
        self.cfg_manager.set_w_m_mode(self.__check_var_and_update_modify_info(self.cfg_items.w_m_mode))
        self.cfg_manager.set_w_wt(self.__check_var_and_update_modify_info(self.cfg_items.w_wt_base_en),
                                  self.__check_var_and_update_modify_info(self.cfg_items.w_wt_l2_en),
                                  self.__check_var_and_update_modify_info(self.cfg_items.w_wt_offset_l),
                                  self.__check_var_and_update_modify_info(self.cfg_items.w_wt_offset_h))
        self.cfg_manager.set_w_bias(self.__check_var_and_update_modify_info(self.cfg_items.w_bias_base_en),
                                    self.__check_var_and_update_modify_info(self.cfg_items.w_bias_l2_en),
                                    self.__check_var_and_update_modify_info(self.cfg_items.w_bias_offset_l),
                                    self.__check_var_and_update_modify_info(self.cfg_items.w_bias_offset_h))
        self.cfg_manager.set_w_cast(self.__check_var_and_update_modify_info(self.cfg_items.w_cast_param_addr),
                                    self.__check_var_and_update_modify_info(self.cfg_items.w_cast_en),
                                    self.__check_var_and_update_modify_info(self.cfg_items.w_cast_int4),
                                    self.__check_var_and_update_modify_info(self.cfg_items.w_cast_param_base_en),
                                    self.__check_var_and_update_modify_info(self.cfg_items.w_ca_offset))
        self.cfg_manager.set_w_fp_cast_en(self.__check_var_and_update_modify_info(self.cfg_items.w_fp_cast_en),
                                          self.__check_var_and_update_modify_info(self.cfg_items.w_cast_bias))

    def __check_var_and_update_modify_info(self, item):
        if item not in self.cfg_vars.keys():
            return 0
        elif isinstance(self.cfg_vars[item], int):
            return self.cfg_vars[item]
        elif isinstance(self.cfg_vars[item], Expr):
            self.modify_info[item] = self.cfg_vars[item]
            return 0
        else:
            assert False
