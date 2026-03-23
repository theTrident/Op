from AGOPS.operator_compiler.base import SHTask
from AGOPS.utility import SHTensor, L2, SHJob, SHType, Var
from AGOPS.operator_compiler.task.tensor.conv.schedule import calc_overlap, calc_conv_in_axis, calc_conv_out_axis, remove_unnecessary_pads
from AGOPS.operator_compiler.task.tensor.conv.conv_elementary_task import ConvElemTask
from typing import List
import copy
import math


class ConvTask(SHTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)
        self.preprocessor()

    def preprocessor(self):
        self.attrs["pads"] = remove_unnecessary_pads(self.tensor_in_list[0].shape, self.tensor_out_list[0].shape, self.attrs["kernel_shape"], \
            self.attrs["strides"], [1, 1], self.attrs["pads"])
        in_tile_num, b, ih, ich, iw, icl = self.tensor_in_list[0].shape
        kh, kw = self.attrs["kernel_shape"]
        sh, sw = self.attrs["strides"]
        w_overlap = calc_overlap(kw, sw, 1)
        if b > 1 and b < 4 and self.attrs["pads"][0] + self.attrs["pads"][2] == 0 and w_overlap == 0:
            self.tensor_in_list[0].shape = (in_tile_num, 1, b * ih, ich, iw, icl)
            out_tile_num, b, oh, och, ow, ocl = self.tensor_out_list[0].shape
            self.tensor_out_list[0].shape = (out_tile_num, 1, b * oh, och, ow, ocl)

    def lower(self):
        self.param_check()
        kh, kw = self.attrs["kernel_shape"]
        sh, sw = self.attrs["strides"]
        tp, lp, bp, rp = self.attrs["pads"]
        tile_ow_len, tile_w_num, tile_oh_len, tile_h_num, tile_och_len, tile_och_num = self.tiling()
        job = SHJob()
        if self.vars_address is not None:
            var_dict = self.search_vars()
            job.loading_variable(var_dict, self.vars_address)
        job.scalar_wait(False, self.wbarrier)
        job.scalar_set(self.sbarrier)
        h_idx = 0
        for och_idx in range(tile_och_num):
            for w_idx in range(tile_w_num):
                elem_tp = tp if h_idx == 0 else 0
                elem_lp = lp if w_idx == 0 else 0
                elem_bp = bp if h_idx == tile_h_num - 1 else 0
                elem_rp = rp if w_idx == tile_w_num - 1 else 0
                elem_attrs = copy.deepcopy(self.attrs)
                elem_in_tensor, elem_out_tensor, extra_right_pad = self.gen_elem_tensors(tile_oh_len, tile_ow_len, tile_och_len, \
                                                        h_idx, w_idx, och_idx, elem_tp+elem_bp, elem_lp+elem_rp)
                elem_rp += extra_right_pad
                elem_attrs["pads"] = [elem_tp, elem_lp, elem_bp, elem_rp]
                elem_task = ConvElemTask(name=self.name + f"elem_h_idx_{h_idx}_w_idx_{w_idx}",
                                         tensor_in_list=[elem_in_tensor] +
                                         self.tile_const(self.tensor_in_list[1:], self.attrs, tile_och_len, och_idx),
                                         tensor_out_list=[elem_out_tensor],
                                         attrs=elem_attrs,
                                         sbarrier=self.sbarrier,
                                         wbarrier=self.sbarrier)
                job._job(elem_task.lower())
        if tile_h_num > 1:
            if tile_h_num > 2:
                h_idx = Var("h_idx", dtype=SHType.int32)
                with job._for(h_idx, 1, h_idx < tile_h_num - 1, 1):
                    for och_idx in range(tile_och_num):
                        for w_idx in range(tile_w_num):
                            elem_tp = 0
                            elem_lp = lp if w_idx == 0 else 0
                            elem_bp = 0
                            elem_rp = rp if w_idx == tile_w_num - 1 else 0
                            elem_attrs = copy.deepcopy(self.attrs)
                            elem_in_tensor, elem_out_tensor, extra_right_pad = self.gen_elem_tensors(tile_oh_len, tile_ow_len, tile_och_len, \
                                                                    h_idx, w_idx, och_idx, elem_tp+elem_bp, elem_lp+elem_rp)
                            elem_rp += extra_right_pad
                            elem_attrs["pads"] = [elem_tp, elem_lp, elem_bp, elem_rp]
                            elem_task = ConvElemTask(name=self.name + f"elem_h_idx_{h_idx}_w_idx_{w_idx}",
                                                     tensor_in_list=[elem_in_tensor] +
                                                     self.tile_const(self.tensor_in_list[1:], self.attrs, tile_och_len, och_idx),
                                                     tensor_out_list=[elem_out_tensor],
                                                     attrs=elem_attrs,
                                                     sbarrier=self.sbarrier,
                                                     wbarrier=self.sbarrier)
                            job._job(elem_task.lower())
            h_idx = tile_h_num - 1
            for och_idx in range(tile_och_num):
                for w_idx in range(tile_w_num):
                    elem_tp = tp if h_idx == 0 else 0
                    elem_lp = lp if w_idx == 0 else 0
                    elem_bp = bp if h_idx == tile_h_num - 1 else 0
                    elem_rp = rp if w_idx == tile_w_num - 1 else 0
                    elem_attrs = copy.deepcopy(self.attrs)
                    elem_in_tensor, elem_out_tensor, extra_right_pad = self.gen_elem_tensors(tile_oh_len, tile_ow_len, tile_och_len, \
                                                            h_idx, w_idx, och_idx, elem_tp+elem_bp, elem_lp+elem_rp)
                    elem_rp += extra_right_pad
                    elem_attrs["pads"] = [elem_tp, elem_lp, elem_bp, elem_rp]
                    elem_task = ConvElemTask(name=self.name + f"elem_h_idx_{h_idx}_w_idx_{w_idx}",
                                             tensor_in_list=[elem_in_tensor] +
                                             self.tile_const(self.tensor_in_list[1:], self.attrs, tile_och_len, och_idx),
                                             tensor_out_list=[elem_out_tensor],
                                             attrs=elem_attrs,
                                             sbarrier=self.sbarrier,
                                             wbarrier=self.sbarrier)
                    job._job(elem_task.lower())

        # for h_idx in range(tile_h_num):
        #     for och_idx in range(tile_och_num):
        #         for w_idx in range(tile_w_num):
        #             elem_tp = tp if h_idx == 0 else 0
        #             elem_lp = lp if w_idx == 0 else 0
        #             elem_bp = bp if h_idx == tile_h_num-1 else 0
        #             elem_rp = rp if w_idx == tile_w_num-1 else 0
        #             elem_attrs = copy.deepcopy(self.attrs)
        #             elem_attrs["pads"] = [elem_tp, elem_lp, elem_bp, elem_rp]
        #             elem_in_tensor, elem_out_tensor = self.gen_elem_tensors(tile_oh_len, tile_ow_len, tile_och_len, \
        #                                                     h_idx, w_idx, och_idx, elem_tp+elem_bp, elem_lp+elem_rp)
        #             elem_task = ConvElemTask(name = self.name + f"elem_h_idx_{h_idx}_w_idx_{w_idx}",
        #                                 tensor_in_list=[elem_in_tensor]+self.tile_const(self.tensor_in_list[1:], self.attrs, tile_och_len, och_idx) ,
        #                                 tensor_out_list=[elem_out_tensor],
        #                                 attrs=elem_attrs,
        #                                 sbarrier=self.sbarrier,
        #                                 wbarrier=self.sbarrier)
        #             job._job(elem_task.lower())

        return job

    def gen_elem_tensors(self, tile_oh_len, tile_ow_len, tile_och_len, h_idx, w_idx, och_idx, h_pad_len, w_pad_len):
        in_tensor = self.tensor_in_list[0]
        kh, kw = self.attrs["kernel_shape"]
        sh, sw = self.attrs["strides"]
        tp, lp, bp, rp = self.attrs["pads"]
        h_overlap = calc_overlap(kh, sh, 1)
        w_overlap = calc_overlap(kw, sw, 1)
        tile_num, b, ih, ich, iw, icl = in_tensor.shape
        tile_iw_len = calc_conv_in_axis(tile_ow_len, kw, sw, 1)
        tile_ih_len = calc_conv_in_axis(tile_oh_len, kh, sh, 1)
        iw_offset = (w_idx * tile_iw_len - lp - w_idx * w_overlap) * icl * in_tensor.ele_bytes if w_idx > 0 else 0
        ih_offset = (h_idx * tile_ih_len - tp - h_idx * h_overlap) * ich * iw * icl * in_tensor.ele_bytes if h_idx > 0 else 0
        in_addr = in_tensor.addr + iw_offset + ih_offset
        if ((tile_iw_len - w_pad_len) * icl * in_tensor.ele_bytes) % L2.DMA_UNITS != 0:
            if iw_offset % L2.DMA_UNITS != 0:
                left_extra_iw_len = -((iw_offset % L2.DMA_UNITS) // icl // in_tensor.ele_bytes)
                in_addr += left_extra_iw_len * icl * in_tensor.ele_bytes
            else:
                left_extra_iw_len = 0
            w_align = L2.DMA_UNITS // icl // in_tensor.ele_bytes
            if (tile_iw_len - w_pad_len + abs(left_extra_iw_len)) % w_align == 0:
                right_extra_iw_len = 0
            else:
                right_extra_iw_len = w_align - (tile_iw_len - w_pad_len + abs(left_extra_iw_len)) % w_align
        else:
            left_extra_iw_len = 0
            right_extra_iw_len = 0
        elem_in_tensor = in_tensor.clone(
            name=in_tensor.name + '_elem',
            shape=(tile_num, b, tile_ih_len - h_pad_len, ich, tile_iw_len - w_pad_len + abs(left_extra_iw_len) + right_extra_iw_len, icl),
            addr=in_addr,
            addr_generator=None,
            strides=[[(tile_iw_len - w_pad_len + abs(left_extra_iw_len) + right_extra_iw_len) * icl * in_tensor.ele_bytes // L2.DMA_UNITS,
                      ich * (tile_ih_len - h_pad_len), b, 1],
                     [1, iw * icl * in_tensor.ele_bytes // L2.DMA_UNITS, ih * ich * iw * icl * in_tensor.ele_bytes // L2.DMA_UNITS, 0]])
        out_tensor = self.tensor_out_list[0]
        _, _, oh, och, ow, ocl = out_tensor.shape
        out_addr = out_tensor.addr + (w_idx * tile_ow_len) * ocl * out_tensor.ele_bytes + \
                + (h_idx * tile_oh_len) * och * ow * ocl * out_tensor.ele_bytes +\
                och_idx * ow * ocl * out_tensor.ele_bytes
        if left_extra_iw_len < 0:
            assert abs(left_extra_iw_len) % sw == 0
            left_extra_ow_len = left_extra_iw_len // sw
            out_addr += left_extra_ow_len * ocl * out_tensor.ele_bytes
        else:
            left_extra_ow_len = left_extra_iw_len
        if right_extra_iw_len > 0:
            extra_right_pad = sw - right_extra_iw_len % sw if right_extra_iw_len % sw != 0 else 0
            right_extra_ow_len = (right_extra_iw_len + sw - 1) // sw
        else:
            right_extra_ow_len = right_extra_iw_len
            extra_right_pad = 0
        if tile_oh_len == tile_och_len == 1:
            out_strides = None
        else:
            out_strides = [[(tile_ow_len + abs(left_extra_ow_len) + right_extra_ow_len) * ocl * out_tensor.ele_bytes // L2.DMA_UNITS, tile_och_len,
                            tile_oh_len, b],
                           [
                               1, ow * ocl * out_tensor.ele_bytes // L2.DMA_UNITS, och * ow * ocl * out_tensor.ele_bytes // L2.DMA_UNITS,
                               oh * och * ow * ocl * out_tensor.ele_bytes // L2.DMA_UNITS
                           ]]
        elem_out_tensor = out_tensor.clone(name=out_tensor.name + '_elem',
                                           shape=(tile_num, b, tile_oh_len, tile_och_len, tile_ow_len + abs(left_extra_ow_len) + right_extra_ow_len,
                                                  ocl),
                                           addr=out_addr,
                                           addr_generator=None,
                                           strides=out_strides)
        # print(elem_in_tensor)
        # print(elem_out_tensor)
        # print(left_extra_iw_len, right_extra_iw_len, extra_right_pad)
        return elem_in_tensor, elem_out_tensor, extra_right_pad

    def tiling(self):
        tile_num, b, oh, och, ow, ocl = self.tensor_out_list[0].shape
        _, _, ih, ich, iw, icl = self.tensor_in_list[0].shape
        kh, kw = self.attrs["kernel_shape"]
        sh, sw = self.attrs["strides"]
        tp, lp, bp, rp = self.attrs["pads"]
        max_iw = L2.L2_GROUP_SIZE // (kh * ich * icl * 2)
        max_ow = L2.L2_GROUP_SIZE // (och * ocl * 4)
        tile_max_ow = min(max_ow, calc_conv_out_axis(max_iw, kw, sw, 1), ow)
        tile_w_num = int(math.ceil(ow / tile_max_ow))
        tile_ow_len = int(math.ceil(ow / tile_w_num))
        tile_iw_len = min(iw, calc_conv_in_axis(tile_ow_len, kw, sw, 1))
        if tile_ow_len == ow:
            max_ih = L2.L2_GROUP_SIZE // (ich * icl * tile_iw_len * 2)
            max_oh = L2.L2_GROUP_SIZE // (och * ocl * tile_ow_len * 4)
            tile_oh_len = min(max_oh, oh, calc_conv_out_axis(max_ih, kh, sh, 1))
            assert tile_oh_len > 0
            tile_h_num = int(math.ceil(oh / tile_oh_len))
            while oh % tile_h_num != 0:
                tile_h_num += 1
            tile_oh_len = oh // tile_h_num
            tile_och_len = och
            tile_och_num = 1
        else:
            tile_oh_len = 1
            tile_h_num = oh
            tile_och_len = 1
            tile_och_num = och
        assert ow % tile_w_num == 0  ## TODO unequal tiling
        assert oh % tile_h_num == 0, f"{tile_h_num, tile_oh_len}"
        assert och % tile_och_num == 0
        # print("tile_ow_len, tile_w_num, tile_oh_len, tile_h_num, tile_och_len, tile_och_num", tile_ow_len, tile_w_num, tile_oh_len, tile_h_num, tile_och_len, tile_och_num)
        return tile_ow_len, tile_w_num, tile_oh_len, tile_h_num, tile_och_len, tile_och_num

    def tile_const(self, consts: List[SHTensor], attrs, och_tile_len, och_idx):
        tile_num, tile_k, och, ich, kh, kw, oc16, ic16 = consts[0].shape
        tile_consts = []
        t_weight = consts[0].clone(shape=(tile_num, tile_k, och_tile_len, kh, oc16, oc16),
                                   addr=consts[0].addr + och_idx * och_tile_len * ich * kh * kw * oc16 * ic16 * consts[0].ele_bytes,
                                   strides=[[och_tile_len * ich * kh * kw * oc16 * ic16 * consts[0].ele_bytes // L2.DMA_UNITS, tile_k, 1, 1],
                                            [1, consts[0].size // tile_num // tile_k // L2.DMA_UNITS, 0, 0]])
        tile_consts.append(t_weight)
        if "bias" in attrs and attrs["bias"]:
            t_bias = consts[1].clone(shape=(tile_num, och_tile_len * oc16), addr=consts[1].addr + och_idx * och_tile_len * oc16 * consts[1].ele_bytes)
            tile_consts.append(t_bias)
        # if "weight_quant_mode" in self.attrs and self.attrs["weight_quant_mode"]:
        #     t_param = consts[-1].clone(shape=(tile_num, tile_k, n_tile_len, kh), addr=consts[-1].addr + i*tile_k*n_tile_len*kh*consts[-1].ele_bytes)
        #     t_cons.append(t_param)
        # tile_consts.append(t_cons)
        return tile_consts

    def param_check(self):
        assert self.attrs["k_group"] == 1
        tile_num, b, ih, ich, iw, icl = self.tensor_in_list[0].shape
        assert b == 4 or b == 1
        # if b == 1:
        #     kh, kw = self.attrs["kernel_shape"]
        #     sh, sw = self.attrs["strides"]
        #     tp, lp, bp, rp = self.attrs["pads"]
        #     w_overlap = calc_overlap(kw, sw, 1)
        #     assert lp + rp == 0
        #     assert w_overlap == 0
        #     assert iw % L2.CORE_NUM == 0

    # def lower(self):
    #     self.param_check()
    #     kh, kw = self.attrs["kernel_shape"]
    #     sh, sw = self.attrs["strides"]
    #     tp, lp, bp, rp = self.attrs["pads"]
    #     tile_oh_len, loop_times, oh_odd_len = self.tile_h(kh, sh)
    #     tile_ih_len = calc_conv_in_axis(tile_oh_len, kh, sh, 1)
    #     h_overlap = calc_overlap(kh, sh, 1)
    #     out_addr_generator = self.gen_addr_generator(self.tensor_out_list[0], EngineName.wdma, tile_oh_len, loop_times)
    #     elem_out_tensor = self.gen_elem_tensor(self.tensor_out_list[0], out_addr_generator, tile_oh_len)

    #     if tp > 0 and loop_times > 0:
    #         first_attrs = copy.deepcopy(self.attrs)
    #         first_attrs["pads"] = [tp, lp, 0, rp]
    #         first_in_tensor = self.gen_elem_tensor(self.tensor_in_list[0], None, tile_ih_len - tp)
    #         first_task = ConvElemTask(name = self.name + "first",
    #                             tensor_in_list=[first_in_tensor]+self.tensor_in_list[1:],
    #                             tensor_out_list=[elem_out_tensor],
    #                             attrs=first_attrs,
    #                             sbarrier=self.sbarrier,
    #                             wbarrier=self.sbarrier)
    #         _, _, _, ich, iw, icl = self.tensor_in_list[0].shape
    #         in_addr_offset = (tile_ih_len - tp - h_overlap) * ich * iw * icl * self.tensor_in_list[0].ele_bytes
    #         loop_times -= 1
    #         tp = 0
    #     else:
    #         first_task = None
    #         in_addr_offset = 0

    #     in_addr_generator = self.gen_addr_generator(self.tensor_in_list[0], EngineName.rdma, tile_ih_len-h_overlap, loop_times, in_addr_offset)

    #     if loop_times > 0:
    #         elem_in_tensor = self.gen_elem_tensor(self.tensor_in_list[0], in_addr_generator, tile_ih_len)
    #         elem_attrs = copy.deepcopy(self.attrs)
    #         elem_attrs['pads'] = [tp, lp, 0, rp]
    #         elem_task = ConvElemTask(name = self.name + "elem",
    #                                 tensor_in_list=[elem_in_tensor]+self.tensor_in_list[1:],
    #                                 tensor_out_list=[elem_out_tensor],
    #                                 attrs=elem_attrs,
    #                                 sbarrier=self.sbarrier,
    #                                 wbarrier=self.sbarrier)
    #     else:
    #         elem_task = None

    #     ih_odd_len = calc_conv_in_axis(oh_odd_len, kh, sh, 1)
    #     assert ih_odd_len >= kh
    #     odd_in_tensor = self.gen_elem_tensor(self.tensor_in_list[0], in_addr_generator, ih_odd_len - tp - bp)
    #     odd_out_tensor = self.gen_elem_tensor(self.tensor_out_list[0], out_addr_generator, oh_odd_len)
    #     odd_attrs = copy.deepcopy(self.attrs)
    #     odd_attrs["pads"] = [tp, lp, bp, rp]
    #     odd_task = ConvElemTask(name = self.name + "odd",
    #                                 tensor_in_list=[odd_in_tensor]+self.tensor_in_list[1:],
    #                                 tensor_out_list=[odd_out_tensor],
    #                                 attrs=odd_attrs,
    #                                 sbarrier=self.sbarrier,
    #                                 wbarrier=self.sbarrier)

    #     sync_kernel = SyncKernel(f'sync_kernel_from_{self.wbarrier}_to_{self.sbarrier}')
    #     sync_kernel.construct([], [], {})
    #     sync_kernel.set_sbarrier(self.sbarrier)

    #     job = SHJob()
    #     job.scalar_wait(False, self.wbarrier)
    #     job._fn(sync_kernel)
    #     job.set_addr_generator(in_addr_generator)
    #     job.set_addr_generator(out_addr_generator)
    #     if first_task:
    #         job._job(first_task.lower())
    #     if elem_task:
    #         i = Var("i", dtype=SHType.int32)
    #         with job._for(i, 0, i<loop_times, 1):
    #             job._job(elem_task.lower())
    #     job._job(odd_task.lower())
    #     return job

    # TODO support b % 4 == 0 if necessary
    # def gen_addr_generator(self, tensor, engine, tile_h_len, loop_times, addr_offset = 0):
    #     tile_num, b, h, ch, w, cl = tensor.shape
    #     addr_generator = AddrGenerator(engine, 0, tensor.addr + addr_offset, first_flag=1, \
    #         length=[loop_times + 1], stride=[tile_h_len*ch*w*cl*tensor.ele_bytes])
    #     return addr_generator

    # def gen_elem_tensor(self, tensor, addr_generator, tile_h_len):
    #     tile_num, b, h, ch, w, cl = tensor.shape
    #     elem_tensor = tensor.clone(
    #         name=tensor.name + '_elem',
    #         shape= (tile_num, b, tile_h_len, ch, w, cl),
    #         addr=0 if addr_generator else tensor.addr,
    #         addr_generator=addr_generator,
    #         strides=[[tile_h_len*ch*w*cl*tensor.ele_bytes//L2.DMA_UNITS, b, 1, 1],
    #                 [1, h*ch*w*cl*tensor.ele_bytes//L2.DMA_UNITS, 0, 0]]
    #     )
    #     return elem_tensor

    # def tile_h(self, kh, sh):
    #     tile_num, b, oh, och, ow, ocl = self.tensor_out_list[0].shape
    #     _, _, ih, ich, iw, icl = self.tensor_in_list[0].shape
    #     group_ic = self.attrs["k_group"]
    #     max_ih = L2.L2_GROUP_SIZE // (ich * icl * iw * 2 * group_ic)
    #     max_oh = L2.L2_GROUP_SIZE // (och * ocl * ow * 4)
    #     tile_oh_len = min(max_oh, oh, calc_conv_out_axis(max_ih, kh, sh, 1))
    #     loop_times = oh // tile_oh_len
    #     oh_odd_len = oh % tile_oh_len
    #     if oh_odd_len == 0:
    #         oh_odd_len = tile_oh_len
    #         loop_times -= 1
    #     return tile_oh_len, loop_times, oh_odd_len
