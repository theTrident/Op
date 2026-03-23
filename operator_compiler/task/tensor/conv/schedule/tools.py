from AGOPS.utility import L2, SHTensor
from AGOPS.operator_compiler.task.tensor.tensor_base import MultiL2BufferManager, MultiKernelManager


def calc_overlap(kernel_size: int, stride: int, dilation: int):
    return max(0, (kernel_size - 1) * dilation + 1 - stride)


def calc_conv_out_axis(in_axis_len: int, kernel_size: int, stride: int, dilation: int):
    over_lap = calc_overlap(kernel_size, stride, dilation)
    out_axis_len = (in_axis_len - over_lap) // stride
    return out_axis_len


def calc_conv_in_axis(out_axis_len: int, kernel_size: int, stride: int, dilation: int):
    in_axis_len = (out_axis_len - 1) * stride + dilation * (kernel_size - 1) + 1
    return in_axis_len


def remove_unnecessary_pads(in_shape, out_shape, kernel, stride, dilation, ori_pads):
    _, _, ih, _, iw, _ = in_shape
    _, _, oh, _, ow, _ = out_shape
    kh, kw = kernel
    sh, sw = stride
    dh, dw = dilation
    tp, lp, bp, rp = ori_pads
    logical_ih = calc_conv_in_axis(oh, kh, sh, dh)
    logical_bp = logical_ih - ih - tp
    assert 0 <= logical_bp <= bp
    logical_iw = calc_conv_in_axis(ow, kw, sw, dw)
    logical_rp = max(0, logical_iw - iw - lp)
    assert 0 <= logical_rp <= rp
    return [tp, lp, logical_bp, logical_rp]


class ConvL2BufferManager(MultiL2BufferManager):

    def __init__(self, k_group=1) -> None:
        super().__init__(k_group)

    def gen_core_stride(self, tensor: SHTensor, group=1):
        # assert tensor.core_map.tile_num == L2.CORE_NUM
        b, h, ch, w, c16 = tensor.shape
        if b == 4:
            assert tensor.core_map.axis == 0
            stride = [[group*ch*w*c16*tensor.ele_bytes//L2.DMA_UNITS, h, b, 1],\
                [1, self.k_group*ch*w*c16*tensor.ele_bytes//L2.DMA_UNITS, L2.CORE_STRIDE//L2.DMA_UNITS, 0]]
        elif b == 1:
            if tensor.core_map.axis == -2:
                stride = [[w*c16*tensor.ele_bytes//L2.CORE_NUM//L2.DMA_UNITS, L2.CORE_NUM, group*ch, h],\
                    [1, L2.CORE_STRIDE//L2.DMA_UNITS, w*c16*tensor.ele_bytes//L2.CORE_NUM//L2.DMA_UNITS, self.k_group*ch*w*c16*tensor.ele_bytes//L2.CORE_NUM//L2.DMA_UNITS]]
            else:
                stride = None
        return stride

    def gen_per_k_l2_addr_offset(self, tensor, round):
        b, h, ch, w, c16 = tensor.shape
        return round * ch * w * c16 * tensor.ele_bytes


class ConvKernelManager(MultiKernelManager):

    def __init__(self, l2_buffer_manager, barrier_manager, tensor_kenel, k_group) -> None:
        super().__init__(l2_buffer_manager, barrier_manager, tensor_kenel, k_group)
