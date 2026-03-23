from AGOPS.operator_compiler.base import SHTask
from AGOPS.utility import SHTensor, L2, SHJob
from AGOPS.operator_compiler.task.tensor.conv.schedule import (
    calc_overlap,
    calc_conv_in_axis,
    calc_conv_out_axis,
)
from typing import List
from dataclasses import dataclass
import copy
import math
from AGOPS.operator_compiler.task.tensor.conv.conv_3d_elementary_task import (
    Conv3dElemTask,
)


@dataclass
class DimTileInfo:
    tile_len: int
    tile_num: int
    dim_idx: int = None
    remainder: int = 0


class Conv3dTask(SHTask):
    def __init__(
        self,
        name,
        tensor_in_list,
        tensor_out_list,
        attrs,
        sbarrier,
        wbarrier,
        vars_address=None,
    ):
        super().__init__(
            name,
            tensor_in_list,
            tensor_out_list,
            attrs,
            sbarrier,
            wbarrier,
            vars_address,
        )
        self.preprocessor()
        self.param_check()

    def preprocessor(self): ...

    def param_check(self):
        hp, tp, lp, ep, bp, rp = self.attrs["pads"]
        assert ep == 0, "end pad not yet supported!"
        tile_num, b, it, ih, ich, iw, icl = self.tensor_in_list[0].shape
        assert tile_num % 4 == 0, "yet support tile num is multiples of 4"
        assert b == 1, "yet support batch size is 1"

    def lower(self):
        job = SHJob()
        if self.vars_address is not None:
            var_dict = self.search_vars()
            job.loading_variable(var_dict, self.vars_address)

        job.scalar_wait(False, self.wbarrier)
        job.scalar_set([14])
        kt, kh, kw = self.attrs["kernel_shape"]
        st, sh, sw = self.attrs["strides"]
        hp, tp, lp, ep, bp, rp = self.attrs["pads"]
        tile_t_info, tile_h_info, tile_och_info, tile_w_info = self.tiling()
        for t_idx in range(tile_t_info.tile_num):
            for h_idx in range(tile_h_info.tile_num):
                for och_idx in range(tile_och_info.tile_num):
                    for w_idx in range(tile_w_info.tile_num):
                        elem_tp = tp if h_idx == 0 else 0
                        elem_lp = lp if w_idx == 0 else 0
                        elem_bp = bp if h_idx == tile_h_info.tile_num - 1 else 0
                        elem_rp = rp if w_idx == tile_w_info.tile_num - 1 else 0
                        elem_hp = max(0, hp - t_idx * st)
                        elem_ep = ep
                        elem_attrs = copy.deepcopy(self.attrs)
                        elem_in_tensor, elem_out_tensor, extra_right_pad = (
                            self.gen_elem_tensors(
                                tile_t_info.tile_len,
                                tile_h_info.tile_len,
                                tile_w_info.tile_len,
                                tile_och_info.tile_len,
                                t_idx,
                                h_idx,
                                w_idx,
                                och_idx,
                                elem_hp + elem_ep,
                                elem_tp + elem_bp,
                                elem_lp + elem_rp,
                            )
                        )
                        elem_rp += extra_right_pad
                        elem_attrs["pads"] = [
                            elem_hp,
                            elem_tp,
                            elem_lp,
                            elem_ep,
                            elem_bp,
                            elem_rp,
                        ]
                        elem_task = Conv3dElemTask(
                            name=self.name + f"elem_h_idx_{h_idx}_w_idx_{w_idx}",
                            tensor_in_list=[elem_in_tensor]
                            + self.tile_const(
                                self.tensor_in_list[1:],
                                self.attrs,
                                tile_och_info.tile_len,
                                och_idx,
                            ),
                            tensor_out_list=[elem_out_tensor],
                            attrs=elem_attrs,
                            sbarrier=[14],
                            wbarrier=[14],
                        )
                        job._job(elem_task.lower())
        job.scalar_wait(False, [14])
        job.scalar_set(self.sbarrier)
        return job

    def tiling(self):
        tile_num, b, ot, oh, och, ow, ocl = self.tensor_out_list[0].shape
        _, _, it, ih, ich, iw, icl = self.tensor_in_list[0].shape
        kt, kh, kw = self.attrs["kernel_shape"]
        st, sh, sw = self.attrs["strides"]
        hp, tp, lp, ep, bp, rp = self.attrs["pads"]
        max_iw = L2.L2_GROUP_SIZE // (kt * kh * ich * icl * 2)
        max_ow = L2.L2_GROUP_SIZE // (och * ocl * 4)
        tile_max_ow = min(max_ow, calc_conv_out_axis(max_iw, kw, sw, 1), ow)
        tile_w_num = int(math.ceil(ow / tile_max_ow))
        tile_ow_len = int(math.ceil(ow / tile_w_num))
        tile_iw_len = min(iw, calc_conv_in_axis(tile_ow_len, kw, sw, 1))
        if tile_ow_len == ow:
            max_ih = L2.L2_GROUP_SIZE // (kt * ich * icl * tile_iw_len * 2)
            max_oh = L2.L2_GROUP_SIZE // (och * ocl * tile_ow_len * 4)
            tile_oh_len = min(max_oh, oh, calc_conv_out_axis(max_ih, kh, sh, 1))
            assert tile_oh_len > 0
            tile_h_num = int(math.ceil(oh / tile_oh_len))
            tile_oh_len = int(math.ceil(oh / tile_h_num))
            tile_och_len = och
            tile_och_num = 1
        else:
            tile_oh_len = 1
            tile_h_num = oh
            tile_och_len = 1
            tile_och_num = och
        assert ow % tile_w_num == 0, "need to support unequal tiling"
        assert oh % tile_h_num == 0, "need to support unequal tiling"
        assert och % tile_och_num == 0, "need to support unequal tiling"
        return (
            DimTileInfo(1, ot),
            DimTileInfo(tile_oh_len, tile_h_num),
            DimTileInfo(tile_och_len, tile_och_num),
            DimTileInfo(tile_ow_len, tile_w_num),
        )

    def gen_elem_tensors(
        self,
        tile_ot_len,
        tile_oh_len,
        tile_ow_len,
        tile_och_len,
        t_idx,
        h_idx,
        w_idx,
        och_idx,
        t_pad_len,
        h_pad_len,
        w_pad_len,
    ):
        in_tensor = self.tensor_in_list[0]
        out_tensor = self.tensor_out_list[0]
        kt, kh, kw = self.attrs["kernel_shape"]
        st, sh, sw = self.attrs["strides"]
        hp, tp, lp, ep, bp, rp = self.attrs["pads"]
        t_overlap = calc_overlap(kt, st, 1)
        h_overlap = calc_overlap(kh, sh, 1)
        w_overlap = calc_overlap(kw, sw, 1)
        tile_num, b, it, ih, ich, iw, icl = in_tensor.shape
        _, _, ot, oh, och, ow, ocl = out_tensor.shape

        if tile_oh_len == oh and tile_ow_len == ow and tile_och_len == och:
            tile_it_len = calc_conv_in_axis(tile_ot_len, kt, st, 1)
            it_offset = (
                (t_idx * st - hp) * ih * ich * iw * icl * in_tensor.ele_bytes
                if t_pad_len == 0
                else 0
            )

            strides = [
                [
                    ich * iw * icl * in_tensor.ele_bytes // L2.DMA_UNITS,
                    tile_it_len - t_pad_len,
                    ih,
                    b,
                ],
                [
                    1,
                    ih * iw * icl * in_tensor.ele_bytes // L2.DMA_UNITS,
                    ich * iw * icl * in_tensor.ele_bytes // L2.DMA_UNITS,
                    it * ih * ich * iw * icl * in_tensor.ele_bytes // L2.DMA_UNITS,
                ],
            ]
            elem_in_tensor = in_tensor.clone(
                name=in_tensor.name + "_elem",
                shape=(tile_num, b, ih, tile_it_len - t_pad_len, ich, iw, icl),
                addr=in_tensor.addr + it_offset,
                addr_generator=None,
                strides=strides,
            )
            out_addr = (
                out_tensor.addr
                + t_idx * tile_ot_len * oh * och * ow * ocl * out_tensor.ele_bytes
            )
            elem_out_tensor = out_tensor.clone(
                name=out_tensor.name + "_elem",
                shape=(tile_num, b, oh, tile_ot_len, och, ow, ocl),
                addr=out_addr,
                addr_generator=None,
                strides=None,
            )
            return elem_in_tensor, elem_out_tensor, 0

        tile_it_len = calc_conv_in_axis(tile_ot_len, kt, st, 1)
        tile_ih_len = calc_conv_in_axis(tile_oh_len, kh, sh, 1)
        tile_iw_len = calc_conv_in_axis(tile_ow_len, kw, sw, 1)
        iw_offset = (
            (w_idx * tile_iw_len - lp - w_idx * w_overlap) * icl * in_tensor.ele_bytes
            if w_idx > 0
            else 0
        )
        ih_offset = (
            (h_idx * tile_ih_len - tp - h_idx * h_overlap)
            * ich
            * iw
            * icl
            * in_tensor.ele_bytes
            if h_idx > 0
            else 0
        )
        it_offset = (
            (t_idx * tile_it_len - hp - t_idx * t_overlap)
            * ih
            * ich
            * iw
            * icl
            * in_tensor.ele_bytes
            if t_pad_len == 0
            else 0
        )
        in_addr = in_tensor.addr + iw_offset + ih_offset + it_offset
        if ((tile_iw_len - w_pad_len) * icl * in_tensor.ele_bytes) % L2.DMA_UNITS != 0:
            if iw_offset % L2.DMA_UNITS != 0:
                left_extra_iw_len = -(
                    (iw_offset % L2.DMA_UNITS) // icl // in_tensor.ele_bytes
                )
                in_addr += left_extra_iw_len * icl * in_tensor.ele_bytes
            else:
                left_extra_iw_len = 0
            w_align = L2.DMA_UNITS // icl // in_tensor.ele_bytes
            if (tile_iw_len - w_pad_len + abs(left_extra_iw_len)) % w_align == 0:
                right_extra_iw_len = 0
            else:
                right_extra_iw_len = (
                    w_align
                    - (tile_iw_len - w_pad_len + abs(left_extra_iw_len)) % w_align
                )
        else:
            left_extra_iw_len = 0
            right_extra_iw_len = 0
        elem_in_tensor = in_tensor.clone(
            name=in_tensor.name + "_elem",
            shape=(
                tile_num,
                b,
                tile_ih_len - h_pad_len,
                tile_it_len - t_pad_len,
                ich,
                tile_iw_len - w_pad_len + abs(left_extra_iw_len) + right_extra_iw_len,
                icl,
            ),
            addr=in_addr,
            addr_generator=None,
            strides=[
                [
                    (
                        tile_iw_len
                        - w_pad_len
                        + abs(left_extra_iw_len)
                        + right_extra_iw_len
                    )
                    * icl
                    * in_tensor.ele_bytes
                    // L2.DMA_UNITS,
                    ich,
                    tile_it_len - t_pad_len,
                    (tile_ih_len - h_pad_len),
                ],
                [
                    1,
                    iw * icl * in_tensor.ele_bytes // L2.DMA_UNITS,
                    ih * ich * iw * icl * in_tensor.ele_bytes // L2.DMA_UNITS,
                    ich * iw * icl * in_tensor.ele_bytes // L2.DMA_UNITS,
                ],
            ],
        )
        ## out ten
        out_addr = (
            out_tensor.addr
            + (w_idx * tile_ow_len) * ocl * out_tensor.ele_bytes
            + (h_idx * tile_oh_len) * och * ow * ocl * out_tensor.ele_bytes
            + och_idx * ow * ocl * out_tensor.ele_bytes
            + t_idx * tile_ot_len * oh * och * ow * ocl * out_tensor.ele_bytes
        )
        if left_extra_iw_len < 0:
            assert abs(left_extra_iw_len) % sw == 0
            left_extra_ow_len = left_extra_iw_len // sw
            out_addr += left_extra_ow_len * ocl * out_tensor.ele_bytes
        else:
            left_extra_ow_len = left_extra_iw_len
        if right_extra_iw_len > 0:
            extra_right_pad = (
                sw - right_extra_iw_len % sw if right_extra_iw_len % sw != 0 else 0
            )
            right_extra_ow_len = (right_extra_iw_len + sw - 1) // sw
        else:
            right_extra_ow_len = right_extra_iw_len
            extra_right_pad = 0
        if tile_oh_len == tile_och_len == tile_ot_len == 1:
            out_strides = None
        elif tile_ow_len == ow and och == 1:
            out_strides = None
        elif tile_ow_len == ow and tile_och_len == och and tile_ot_len == 1:
            out_strides = None
        elif tile_ow_len == ow:
            out_strides = [
                [
                    tile_och_len
                    * (tile_ow_len + abs(left_extra_ow_len) + right_extra_ow_len)
                    * ocl
                    * out_tensor.ele_bytes
                    // L2.DMA_UNITS,
                    tile_ot_len,
                    tile_oh_len,
                    b,
                ],
                [
                    1,
                    oh * och * ow * ocl * out_tensor.ele_bytes // L2.DMA_UNITS,
                    och * ow * ocl * out_tensor.ele_bytes // L2.DMA_UNITS,
                    ot * oh * och * ow * ocl * out_tensor.ele_bytes // L2.DMA_UNITS,
                ],
            ]
        else:
            out_strides = None
        elem_out_tensor = out_tensor.clone(
            name=out_tensor.name + "_elem",
            shape=(
                tile_num,
                b,
                tile_oh_len,
                tile_ot_len,
                tile_och_len,
                tile_ow_len + abs(left_extra_ow_len) + right_extra_ow_len,
                ocl,
            ),
            addr=out_addr,
            addr_generator=None,
            strides=out_strides,
        )
        return elem_in_tensor, elem_out_tensor, extra_right_pad

    def tile_const(self, consts: List[SHTensor], attrs, och_tile_len, och_idx):
        tile_num, tile_k, och, kt, ich, kh, kw, oc16, ic16 = consts[0].shape
        tile_consts = []
        t_weight = consts[0].clone(
            shape=(tile_num, tile_k, och_tile_len, kt, ich, kh, kw, oc16, ic16),
            addr=consts[0].addr
            + och_idx
            * och_tile_len
            * kt
            * ich
            * kh
            * kw
            * oc16
            * ic16
            * consts[0].ele_bytes,
            strides=[
                [
                    och_tile_len
                    * kt
                    * ich
                    * kh
                    * kw
                    * oc16
                    * ic16
                    * consts[0].ele_bytes
                    // L2.DMA_UNITS,
                    tile_k,
                    1,
                    1,
                ],
                [1, consts[0].size // tile_num // tile_k // L2.DMA_UNITS, 0, 0],
            ],
        )
        tile_consts.append(t_weight)
        if "bias" in attrs and attrs["bias"]:
            t_bias = consts[1].clone(
                shape=(tile_num, och_tile_len * oc16),
                addr=consts[1].addr
                + och_idx * och_tile_len * oc16 * consts[1].ele_bytes,
            )
            tile_consts.append(t_bias)
        # if "weight_quant_mode" in self.attrs and self.attrs["weight_quant_mode"]:
        #     t_param = consts[-1].clone(shape=(tile_num, tile_k, n_tile_len, kh), addr=consts[-1].addr + i*tile_k*n_tile_len*kh*consts[-1].ele_bytes)
        #     t_cons.append(t_param)
        # tile_consts.append(t_cons)
        return tile_consts
