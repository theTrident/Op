import math

from AGOPS.operator_compiler.base import DMAKernel
from AGOPS.utility import DLTConfig, BufferType, L2, RemapCell, ConfigRegs, ReshapeManager, Expr


class KlDLT(DMAKernel):
    ''' Kernel_kl_dlt
        Move data from L2 to L2 by user-defined src or dst remap.
    '''

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.kn_type = 'KlDLT'
        self.core_id = [0, 1, 2, 3]

    def parameter_check(self):
        assert self.tensor_in_list[0].dtype == self.tensor_out_list[0].dtype
        assert self.tensor_in_list[0].loc == BufferType.L2

    def set_lut(self):
        self.kn_type += '_lut'
        self.dma_cfg.set_dlt_mode(4)
        return self.dma_cfg

    def set_gather(self):
        self.kn_type += '_gather'
        assert 'axis' in self.attrs, f'gather axis does not provide!\n{self.attrs}'
        self.dma_cfg.set_dlt_mode(5)
        if self.tensor_in_list[0].strides is None:
            ishape_l, oshape_l = ReshapeManager(self.ele_bytes, L2.DLT_UNITS).gather(
                [self.ishape],
                [self.oshape],
                self.attrs['axis'],
            )
            self.tensor_in_list[0].strides = RemapCell(self.ele_bytes, L2.DLT_UNITS).gather(ishape_l[0], oshape_l[0])
        self.dma_cfg.set_lut_index(1)
        return self.dma_cfg

    def set_scatter(self):
        self.kn_type += '_scatter'
        self.dma_cfg.set_dlt_mode(6)
        assert 'axis' in self.attrs, f'gather axis does not provide!\n{self.attrs}'
        ishape_l, oshape_l = ReshapeManager(self.ele_bytes, L2.DLT_UNITS).scatter(
            [self.ishape],
            [self.oshape],
            self.attrs['axis'],
        )
        if self.tensor_out_list[0].strides is None:
            self.tensor_out_list[0].strides = RemapCell(self.ele_bytes, L2.DLT_UNITS).gather(ishape_l[0], oshape_l[0])
        self.dma_cfg.set_lut_index(1)
        return self.dma_cfg

    def pad_lax16(self):
        # (x,y) -> (x,y_pad16)
        if 'pad_value' in self.attrs:
            self.value = self.attrs['pad_value']
        else:
            self.value = 0
        self.dma_cfg.set_imm_value(self.value)
        self.dma_cfg.set_dlt_mode(1)
        self.dma_cfg.set_pad_en(1)
        if self.ele_bytes == 1:
            self.dma_cfg.set_format(0)
        else:
            self.dma_cfg.set_format(1)
        lens1 = self.ishape[0]
        in_size = self.ishape[1] * self.ele_bytes
        pad_size1 = (self.oshape[1] * self.ele_bytes + (L2.DLT_UNITS - 1)) // L2.DLT_UNITS

        if isinstance(in_size, Expr):
            self.modify_info[self.cfg_regs.pad_src_size] = in_size
            in_size = 0
        if isinstance(pad_size1, Expr):
            self.modify_info[self.cfg_regs.pad_dst_size] = pad_size1
            pad_size1 = 1
        if isinstance(lens1, Expr):
            self.modify_info[self.cfg_regs.pad_len] = lens1
            lens1 = 0
        self.dma_cfg.set_pad(in_size, pad_size1, lens1)

    def pad_lax(self):
        self.pad_lax16()
        lens2 = self.ishape[0]
        pad_size2 = (self.oshape[1] * self.ele_bytes + (L2.DLT_UNITS - 1)) // L2.DLT_UNITS
        out_size = self.oshape[1] * self.ele_bytes

        if self.oshape[1] * self.ele_bytes % 16:
            self.dma_cfg.set_depad_en(1)
            if isinstance(pad_size2, Expr):
                self.modify_info[self.cfg_regs.depad_src_size] = pad_size2
                pad_size2 = 1
            if isinstance(out_size, Expr):
                self.modify_info[self.cfg_regs.depad_dst_size] = out_size
                out_size = 0
            if isinstance(lens2, Expr):
                self.modify_info[self.cfg_regs.depad_len] = lens2
                lens2 = 0
            self.dma_cfg.set_depad(pad_size2, out_size, lens2)

    def set_trans(self):
        self.dma_cfg.set_dlt_mode(1)
        self.dma_cfg.set_transpose_en(1)
        if 'imm_value' in self.attrs:
            self.value = self.attrs['imm_value']
        else:
            self.value = 0
        self.dma_cfg.set_imm_value(self.value)
        if self.tensor_in_list[0].ele_bytes == 1:
            self.dma_cfg.set_format(0)
        else:
            self.dma_cfg.set_format(1)
        if 'trans_vld_len' in self.attrs:
            self.trans_vld_len = self.attrs['trans_vld_len']
        else:
            self.trans_vld_len = 15 // self.tensor_in_list[0].ele_bytes
        self.dma_cfg.set_trans_vld_len(self.trans_vld_len)

    def dlt_mode(self):
        if 'dlt_mode' in self.attrs:
            if self.attrs['dlt_mode'] == 'imm_gen':
                if 'imm_value' in self.attrs:
                    self.value = self.attrs['imm_value']
                else:
                    self.value = 0
                self.dma_cfg.set_dlt_mode(3)
                if self.tensor_in_list[0].ele_bytes == 1:
                    self.dma_cfg.set_format(0)
                else:
                    self.dma_cfg.set_format(1)
                self.dma_cfg.set_imm_mode(0)
                self.dma_cfg.set_imm_value(self.value)
            elif self.attrs['dlt_mode'] == 'pad_lax16':
                self.pad_lax16()
            elif self.attrs['dlt_mode'] == 'pad_lax':
                self.pad_lax()
            elif self.attrs['dlt_mode'] == 'depad_lax':
                # (x,y) -> (x,y_depad)
                self.dma_cfg.set_dlt_mode(1)
                if self.ele_bytes == 1:
                    self.dma_cfg.set_format(0)
                else:
                    self.dma_cfg.set_format(1)
                pad_size = math.ceil((self.oshape[1] * self.ele_bytes) / L2.DLT_UNITS)
                if self.ishape[1] * self.ele_bytes % 16:
                    self.dma_cfg.set_pad_en(1)
                    self.dma_cfg.set_pad(self.ishape[1] * self.ele_bytes, pad_size, self.ishape[0])
                self.dma_cfg.set_depad_en(1)
                self.dma_cfg.set_depad(pad_size, self.oshape[1] * self.ele_bytes, self.ishape[0])
            elif self.attrs['dlt_mode'] == 'lut':
                self.set_lut()
            elif self.attrs['dlt_mode'] == 'gather':
                self.set_gather()
            elif self.attrs['dlt_mode'] == 'scatter':
                self.set_scatter()
            elif self.attrs['dlt_mode'] == 'trans':
                self.set_trans()
            else:
                assert False, f"{self.attrs['dlt_mode']} wrong mode!"
        else:
            pass
        return self.dma_cfg

    def lowering(self):
        if self.tensor_in_list[0].core_map != None:
            self.core_id = self.tensor_in_list[0].core_map.tile_id_list
        elif self.tensor_out_list[0].core_map != None:
            self.core_id = self.tensor_out_list[0].core_map.tile_id_list
        self.dma_cfg = DLTConfig(self.name)
        self.cfg_regs = ConfigRegs.DLT
        self.dlt_mode()
        self.set_strides()
        self.set_addr(L2.DLT_UNITS, L2.DLT_UNITS)
        self.set_length(L2.DLT_UNITS, L2.DLT_UNITS)
        return [self.dma_cfg]
