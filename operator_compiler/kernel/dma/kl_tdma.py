from AGOPS.operator_compiler.base import DMAKernel
from AGOPS.utility import TDMAConfig, BufferType, L2, ConfigRegs, Expr, SHType
import random


class KlTDMA(DMAKernel):
    ''' Kernel_kl_tdma
        Move data from TCM to TCM by user-defined src or dst remap.
    '''

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.kn_type = 'KlTDMA'
        self.dma_cfg = TDMAConfig(self.name)
        self.cfg_regs = ConfigRegs.TDMA

    def parameter_check(self):
        assert self.tensor_in_list[0].dtype == self.tensor_out_list[0].dtype
        assert self.tensor_in_list[0].loc in [BufferType.L2, BufferType.TCM, BufferType.NOC_TCM]
        assert self.tensor_out_list[0].loc in [BufferType.L2, BufferType.TCM, BufferType.NOC_TCM]

    def set_loc(self):
        if self.src_loc == BufferType.TCM:
            self.dma_cfg.set_src_type(0)
        elif self.src_loc == BufferType.L2:
            self.dma_cfg.set_src_type(1)
        elif self.src_loc == BufferType.NOC_TCM:
            self.dma_cfg.set_src_type(2)
            self.dma_cfg.set_inner_addr_id(self.tensor_in_list[0].inter_addr_id)
        else:
            assert False, f"Wrong dst type {self.src_loc}"
        if self.dst_loc == BufferType.TCM:
            self.dma_cfg.set_dst_type(0)
        elif self.dst_loc == BufferType.L2:
            self.dma_cfg.set_dst_type(1)
        elif self.dst_loc == BufferType.NOC_TCM:
            self.dma_cfg.set_dst_type(2)
            self.dma_cfg.set_inner_addr_id(self.tensor_out_list[0].inter_addr_id)
        else:
            assert False, f"Wrong dst type {self.dst_loc}"
        return self.dma_cfg

    def set_imm(self, value0, value1, valid_length, left_index, right_index, init_index, slide_window=0):
        # imm mode uses value0 for masked positions (low 16 bits) and value1 for valid positions (high 16 bits)
        val = (value0 & 0xFFFF) | ((value1 & 0xFFFF) << 16)
        self.dma_cfg.set_src_imm(mode=1, val=val)
        imm_m = self.tensor_out_list[0].shape[-1] * self.ele_bytes // L2.DMA_UNITS
        if isinstance(imm_m, Expr):
            self.dma_cfg.set_src_imm_m(val=1)
            self.modify_info[self.cfg_regs.imm_m] = imm_m
        else:
            self.dma_cfg.set_src_imm_m(val=imm_m)
        # Configure left/right boundary; allow dynamic modification if expression is provided
        if 'tiling_enable' in self.attrs:
            if self.attrs['tiling_enable']:
                right_val = right_index
        else:
            right_val = right_index - 1
        if isinstance(left_index, Expr):
            self.modify_info[self.cfg_regs.left_index] = left_index
            left_cfg = 0
        else:
            left_cfg = left_index
        if isinstance(right_val, Expr):
            self.modify_info[self.cfg_regs.right_index] = right_val
            right_cfg = 0
        else:
            right_cfg = right_val
        self.dma_cfg.set_left_right_index(left_cfg, right_cfg)
        # Configure init index / sliding window for causal or sliding masks
        if isinstance(init_index, Expr):
            self.modify_info[self.cfg_regs.init_index] = init_index
            init_cfg = 0
        else:
            init_cfg = init_index
        if isinstance(slide_window, Expr):
            self.modify_info[self.cfg_regs.slide_window] = slide_window
            slide_cfg = 0
        else:
            slide_cfg = slide_window
        self.dma_cfg.set_index_slide_window(init_cfg, slide_cfg)
        return self.dma_cfg

    def set_random(self, prob: float):
        self.dma_cfg.set_src_imm_mode(mode=1)
        if self.tensor_in_list[0].dtype == SHType.bf16:
            self.dma_cfg.set_rand_format(0)
        else:
            self.dma_cfg.set_rand_format(1)
        self.dma_cfg.set_rand_mode(0)
        self.dma_cfg.set_rand_threshold(int(0xFF * prob))
        self.dma_cfg.set_imm_rand(1)
        seed = random.randint(1, 255)
        self.dma_cfg.set_rand_seed(seed)
        return self.dma_cfg

    def set_offset(self):
        self.dma_cfg.set_src_offset(self.tensor_in_list[0].tcm_region)
        self.dma_cfg.set_dst_offset(self.tensor_out_list[0].tcm_region)
        return self.dma_cfg

    def lowering(self):
        self.set_offset()
        self.set_loc()
        self.set_strides()
        self.set_addr(L2.DMA_UNITS, L2.DMA_UNITS)
        self.set_length(L2.DMA_UNITS, L2.DMA_UNITS)
        self.set_src_addr_generator(self.tensor_in_list[0].addr_generator)
        self.set_dst_addr_generator(self.tensor_out_list[0].addr_generator)
        if 'valid_length' in self.attrs:
            if 'imm_value' in self.attrs:
                value1 = self.attrs['imm_value']
            else:
                value1 = 0
            if 'imm_value0' in self.attrs:
                value0 = self.attrs['imm_value0']
            else:
                value0 = 0xff80
            valid_length = self.attrs['valid_length']
            left_index = 0 if 'left_index' not in self.attrs else self.attrs['left_index']
            right_index = self.attrs.get('right_index', self.tensor_out_list[0].shape[-1])
            # For causal mask, init_index defaults to (right_index - 1) to generate lower triangular matrix
            init_index = self.attrs.get('init_index', right_index - 1)
            slide_window = self.attrs.get('slide_window', 0)
            self.set_imm(value0, value1, valid_length, left_index, right_index, init_index, slide_window)
        if 'dropout' in self.attrs:
            self.set_random(self.attrs['dropout'])
        if 'reuse' in self.attrs:
            self.modify_info['reuse'] = 1
        return [self.dma_cfg]
