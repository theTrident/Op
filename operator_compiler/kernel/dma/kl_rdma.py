from AGOPS.operator_compiler.base import DMAKernel
from AGOPS.utility import RDMAConfig, BufferType, L2, RemapCell, ConfigRegs, ReshapeManager, SHType, Expr


class KlRDMA(DMAKernel):
    ''' Kernel_kl_dma
        Move data from TCM to L2 buffer by user-defined src or dst remap.
    '''

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.kn_type = 'KlRDMA'
        self.dma_cfg = RDMAConfig(self.name)
        self.cfg_regs = ConfigRegs.RDMA
        self.src_length_units = 128
        self.dst_length_units = 128

    def parameter_check(self):
        # assert self.tensor_in_list[0].dtype == self.tensor_out_list[0].dtype
        assert self.tensor_in_list[0].loc in [BufferType.TCM, BufferType.NOC_TCM, BufferType.NOC_L2]
        assert self.tensor_out_list[0].loc in [
            BufferType.L2, BufferType.Weight, BufferType.LUT, BufferType.Bias, BufferType.Param_Gather, BufferType.Param_Cast,
            BufferType.Param_WDMA_Cast, BufferType.Param_WDMA_Scatter
        ]

    def set_loc(self):
        if self.src_loc == BufferType.TCM:
            self.dma_cfg.set_src_type(0)
        elif self.src_loc == BufferType.NOC_TCM:
            self.dma_cfg.set_src_type(2)
            self.dma_cfg.set_inner_addr_id(self.tensor_in_list[0].inter_addr_id)
        elif self.src_loc == BufferType.NOC_L2:
            self.dma_cfg.set_src_type(3)
            self.dma_cfg.set_inner_addr_id(self.tensor_in_list[0].inter_addr_id)
        else:
            assert False, f"Wrong src buffer type {self.src_loc}"
        if self.dst_loc == BufferType.L2 or self.dst_loc == BufferType.Param_Gather:
            self.dma_cfg.set_dst_type(0)
        elif self.dst_loc == BufferType.Weight or self.dst_loc == BufferType.Param_Cast:
            self.dma_cfg.set_dst_type(1)
        elif self.dst_loc == BufferType.LUT or self.dst_loc == BufferType.Param_WDMA_Cast:
            self.dma_cfg.set_dst_type(2)
        elif self.dst_loc == BufferType.Bias or self.dst_loc == BufferType.Param_WDMA_Scatter:
            self.dma_cfg.set_dst_type(3)
        else:
            assert False, f"Wrong dst buffer type {self.dst_loc}"
        return self.dma_cfg

    def set_broadcast(self):
        self.kn_type += '_broadcast'
        self.dma_cfg.set_dst_boradcast(1)

    def set_gather(self):
        self.kn_type += '_gather'
        assert 'axis' in self.attrs, f'gather axis does not provide!\n{self.attrs}'
        ishape_l, oshape_l = ReshapeManager(self.ele_bytes, L2.DMA_UNITS).gather(
            [self.ishape],
            [self.oshape],
            self.attrs['axis'],
        )
        if self.tensor_in_list[0].strides is None:
            self.tensor_in_list[0].strides = RemapCell(self.ele_bytes, L2.DMA_UNITS).gather(ishape_l[0], oshape_l[0])
        self.dma_cfg.set_gather(1, 1)
        if 'param_group_idx' in self.attrs:
            if isinstance(self.attrs['param_group_idx'], Expr):
                self.dma_cfg.set_param_group_idx(group_idx=1)
                self.modify_info[self.cfg_regs.param_group_idx] = self.attrs['param_group_idx']
            else:
                self.dma_cfg.set_param_group_idx(self.attrs['param_group_idx'])
        return self.dma_cfg

    def set_fill_param(self):
        self.kn_type += '_fill_param'
        self.dma_cfg.set_fill_param(1)
        self.src_length_units = 4
        self.dst_length_units = 4
        return self.dma_cfg

    def set_cast(self):
        if self.tensor_in_list[0].dtype == SHType.int4:
            self.dma_cfg.set_int_cast_en(1)
            if self.tensor_out_list[0].dtype == SHType.bf16:
                self.dma_cfg.set_cast_type(0)
            if self.tensor_out_list[0].dtype == SHType.fp16:
                self.dma_cfg.set_cast_type(1)
        elif self.tensor_in_list[0].dtype == SHType.int8:
            self.dma_cfg.set_int_cast_en(1)
            if self.tensor_out_list[0].dtype == SHType.bf16:
                self.dma_cfg.set_cast_type(2)
            if self.tensor_out_list[0].dtype == SHType.fp16:
                self.dma_cfg.set_cast_type(3)
        elif self.tensor_in_list[0].dtype == SHType.fp8:
            self.dma_cfg.set_fp_cast_en(1)
            if 'f8E4M3' in self.attrs['cast_type']:
                if self.tensor_out_list[0].dtype == SHType.bf16:
                    self.dma_cfg.set_cast_type(0)
                    if 'cast_bias' in self.attrs and self.attrs['cast_bias'] is not None:
                        self.dma_cfg.set_cast_bias(self.attrs['cast_bias'])
                    else:
                        self.dma_cfg.set_cast_bias(((1 << (4 - 1)) - 1))
                if self.tensor_out_list[0].dtype == SHType.fp16:
                    self.dma_cfg.set_cast_type(1)
            elif 'f8E3M4' in self.attrs['cast_type']:
                if self.tensor_out_list[0].dtype == SHType.bf16:
                    self.dma_cfg.set_cast_type(2)
                    if 'cast_bias' in self.attrs and self.attrs['cast_bias'] is not None:
                        self.dma_cfg.set_cast_bias(self.attrs['cast_bias'])
                    else:
                        self.dma_cfg.set_cast_bias(((1 << (3 - 1)) - 1))
                if self.tensor_out_list[0].dtype == SHType.fp16:
                    self.dma_cfg.set_cast_type(3)

    def rdma_mode(self):
        if self.tensor_in_list[0].dtype != self.tensor_out_list[0].dtype:
            self.set_cast()
        if 'rdma_mode' in self.attrs:
            if self.attrs['rdma_mode'] == 'broadcast':
                self.set_broadcast()
            elif self.attrs['rdma_mode'] == 'gather':
                self.set_gather()
            elif self.attrs['rdma_mode'] == 'fill_param':
                self.set_fill_param()
            else:
                assert False, f"not support rdma_mode {self.attrs['rdma_mode']} now !"
        else:
            pass
        return self.dma_cfg

    def set_offset(self):
        self.dma_cfg.set_offset_sel(self.tensor_in_list[0].tcm_region)
        return self.dma_cfg

    def set_swap(self):
        self.kn_type += '_wt_swap'
        self.dma_cfg.set_swap_en(1)
        return self.dma_cfg

    def lowering(self):
        self.set_offset()
        if 'wt_mode' in self.attrs and self.attrs['wt_mode'] == 'swap':
            self.set_swap()
        self.rdma_mode()
        self.set_loc()
        self.set_strides()
        self.set_addr(1, L2.DMA_UNITS)
        self.set_length(self.src_length_units, self.dst_length_units)
        self.set_src_addr_generator(self.tensor_in_list[0].addr_generator)
        return [self.dma_cfg]
