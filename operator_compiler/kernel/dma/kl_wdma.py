from AGOPS.operator_compiler.base import DMAKernel
from AGOPS.utility import WDMAConfig, BufferType, L2, RemapCell, ConfigRegs, ReshapeManager, Expr, SHType


class KlWDMA(DMAKernel):
    ''' Kernel_kl_wdma
        Move data from l2 buffer to TCM by user-defined src or dst remap.
    '''

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.dma_cfg = WDMAConfig(self.name)
        self.cfg_regs = ConfigRegs.WDMA
        self.kn_type = 'KlWDMA'

    def parameter_check(self):
        # assert self.tensor_in_list[0].dtype == self.tensor_out_list[0].dtype
        assert self.tensor_in_list[0].loc == BufferType.L2
        assert self.tensor_out_list[0].loc in [BufferType.TCM, BufferType.Weight, BufferType.NOC_TCM, BufferType.NOC_L2]

    def set_loc(self):
        if self.dst_loc == BufferType.TCM:
            self.dma_cfg.set_dst_type(0)
        elif self.dst_loc == BufferType.Weight:
            self.dma_cfg.set_dst_type(1)
        elif self.dst_loc == BufferType.NOC_TCM:
            self.dma_cfg.set_inner_addr_id(self.tensor_out_list[0].inter_addr_id)
            self.dma_cfg.set_dst_type(2)
        elif self.dst_loc == BufferType.NOC_L2:
            self.dma_cfg.set_inner_addr_id(self.tensor_out_list[0].inter_addr_id)
            self.dma_cfg.set_dst_type(3)
        else:
            assert False, f"Wrong dst buffer type {self.dst_loc}"
        return self.dma_cfg

    def wt_swap(self):
        self.kn_type += '_wt_swap'
        self.dma_cfg.set_wt_swap_mode(1)
        return self.dma_cfg

    def set_scatter(self):
        self.kn_type += '_scatter'
        assert 'axis' in self.attrs, f'gather axis does not provide!\n{self.attrs}'
        ishape_l, oshape_l = ReshapeManager(self.tensor_out_list[0].ele_bytes, L2.DMA_UNITS).scatter(
            [self.ishape],
            [self.oshape],
            self.attrs['axis'],
        )
        if self.tensor_out_list[0].strides is None:
            self.tensor_out_list[0].strides = RemapCell(self.tensor_out_list[0].ele_bytes, L2.DMA_UNITS).gather(ishape_l[0], oshape_l[0])
        self.dma_cfg.set_scatter_en(1)
        self.dma_cfg.set_scatter_index(1)
        if 'param_group_idx' in self.attrs:
            if isinstance(self.attrs['param_group_idx'], Expr):
                self.dma_cfg.set_scatter_group(group_idx=1)
                self.modify_info[self.cfg_regs.param_group_idx] = self.attrs['param_group_idx']
            else:
                self.dma_cfg.set_scatter_group(self.attrs['param_group_idx'])

        return self.dma_cfg

    def set_cast(self):
        if self.tensor_out_list[0].dtype == SHType.int4:
            self.dma_cfg.set_int_cast_en(1)
            if self.tensor_in_list[0].dtype == SHType.bf16:
                self.dma_cfg.set_cast_type(0)
            if self.tensor_in_list[0].dtype == SHType.fp16:
                self.dma_cfg.set_cast_type(2)
        elif self.tensor_out_list[0].dtype == SHType.int8:
            self.dma_cfg.set_int_cast_en(1)
            if self.tensor_in_list[0].dtype == SHType.bf16:
                self.dma_cfg.set_cast_type(1)
            if self.tensor_in_list[0].dtype == SHType.fp16:
                self.dma_cfg.set_cast_type(3)
        elif self.tensor_out_list[0].dtype == SHType.fp8:
            self.dma_cfg.set_fp_cast_en(1)
            if 'f8E4M3' in self.attrs['cast_type']:
                if self.tensor_in_list[0].dtype == SHType.bf16:
                    if 'cast_bias' in self.attrs and self.attrs['cast_bias'] is not None:
                        self.dma_cfg.set_cast_bias(self.attrs['cast_bias'])
                    else:
                        self.dma_cfg.set_cast_bias(((1 << (4 - 1)) - 1))
                    self.dma_cfg.set_cast_type(0)
                if self.tensor_in_list[0].dtype == SHType.fp16:
                    self.dma_cfg.set_cast_type(2)
            elif 'f8E3M4' in self.attrs['cast_type']:
                if self.tensor_in_list[0].dtype == SHType.bf16:
                    if 'cast_bias' in self.attrs and self.attrs['cast_bias'] is not None:
                        self.dma_cfg.set_cast_bias(self.attrs['cast_bias'])
                    else:
                        self.dma_cfg.set_cast_bias(((1 << (3 - 1)) - 1))
                    self.dma_cfg.set_cast_type(1)
                if self.tensor_in_list[0].dtype == SHType.fp16:
                    self.dma_cfg.set_cast_type(3)

    def wdma_mode(self):
        if self.tensor_in_list[0].dtype != self.tensor_out_list[0].dtype:
            self.set_cast()
        if 'wdma_mode' in self.attrs:
            if self.attrs['wdma_mode'] == 'swap':
                self.wt_swap()
            elif self.attrs['wdma_mode'] == 'scatter':
                self.set_scatter()
            else:
                assert False, f"not support wdma_mode {self.attrs['wdma_mode']} now !"
        else:
            pass
        return self.dma_cfg

    def set_offset(self):
        self.dma_cfg.set_offset_sel(self.tensor_out_list[0].tcm_region)
        return self.dma_cfg

    def lowering(self):

        self.wdma_mode()
        self.set_offset()
        self.set_loc()
        self.set_strides()
        self.set_addr(L2.DMA_UNITS, 1)
        self.set_length(L2.DMA_UNITS, L2.DMA_UNITS)
        self.set_dst_addr_generator(self.tensor_out_list[0].addr_generator)
        if 'reuse' in self.attrs:
            self.modify_info['reuse'] = 1
        return [self.dma_cfg]
