from AGOPS.utility import L2, AddrGenerator, SHJob, SHType, Var, EngineName
from AGOPS.operator_compiler.task.tensor.conv.schedule import calc_overlap, calc_conv_in_axis, calc_conv_out_axis
from AGOPS.operator_compiler.task.tensor.conv.conv_op import ConvTask
from AGOPS.operator_compiler.task.tensor.conv.broadcast_conv_elementary_task import BroadcastConvElemTask
from AGOPS.operator_compiler.kernel import SyncKernel
import copy


class BroadcastConvTask(ConvTask):

    def __init__(self, name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address=None):
        super().__init__(name, tensor_in_list, tensor_out_list, attrs, sbarrier, wbarrier, vars_address)

    def lower(self):
        self.param_check()
        kh, kw = self.attrs["kernel_shape"]
        sh, sw = self.attrs["strides"]
        tp, lp, bp, rp = self.attrs["pads"]
        tile_oh_len, loop_times, oh_odd_len = self.tile_h(kh, sh)
        tile_ih_len = calc_conv_in_axis(tile_oh_len, kh, sh, 1)
        h_overlap = calc_overlap(kh, sh, 1)
        out_addr_generator = self.gen_addr_generator(self.tensor_out_list[0], EngineName.wdma, tile_oh_len, loop_times)
        elem_out_tensor = self.gen_elem_tensor(self.tensor_out_list[0], out_addr_generator, tile_oh_len)
        if tp > 0 and loop_times > 0:
            first_attrs = copy.deepcopy(self.attrs)
            first_attrs["pads"] = [tp, lp, 0, rp]
            first_in_tensor = self.gen_elem_tensor(self.tensor_in_list[0], None, tile_ih_len - tp)
            first_task = BroadcastConvElemTask(name=self.name + "first",
                                               tensor_in_list=[first_in_tensor] + self.tensor_in_list[1:],
                                               tensor_out_list=[elem_out_tensor],
                                               attrs=first_attrs,
                                               sbarrier=self.sbarrier,
                                               wbarrier=self.sbarrier)
            _, _, _, ich, iw, icl = self.tensor_in_list[0].shape
            in_addr_offset = (tile_ih_len - tp - h_overlap) * ich * iw * icl * self.tensor_in_list[0].ele_bytes
            loop_times -= 1
            tp = 0
        else:
            first_task = None
            in_addr_offset = 0

        in_addr_generator = self.gen_addr_generator(self.tensor_in_list[0], EngineName.rdma, tile_ih_len - h_overlap, loop_times, in_addr_offset)

        if loop_times > 0:
            elem_in_tensor = self.gen_elem_tensor(self.tensor_in_list[0], in_addr_generator, tile_ih_len)
            elem_attrs = copy.deepcopy(self.attrs)
            elem_attrs['pads'] = [tp, lp, 0, rp]
            elem_task = BroadcastConvElemTask(name=self.name + "elem",
                                              tensor_in_list=[elem_in_tensor] + self.tensor_in_list[1:],
                                              tensor_out_list=[elem_out_tensor],
                                              attrs=elem_attrs,
                                              sbarrier=self.sbarrier,
                                              wbarrier=self.sbarrier)
        else:
            elem_task = None

        ih_odd_len = calc_conv_in_axis(oh_odd_len, kh, sh, 1)
        assert ih_odd_len >= kh
        odd_in_tensor = self.gen_elem_tensor(self.tensor_in_list[0], in_addr_generator, ih_odd_len - tp - bp)
        odd_out_tensor = self.gen_elem_tensor(self.tensor_out_list[0], out_addr_generator, oh_odd_len)
        odd_attrs = copy.deepcopy(self.attrs)
        odd_attrs["pads"] = [tp, lp, bp, rp]
        odd_task = BroadcastConvElemTask(name=self.name + "odd",
                                         tensor_in_list=[odd_in_tensor] + self.tensor_in_list[1:],
                                         tensor_out_list=[odd_out_tensor],
                                         attrs=odd_attrs,
                                         sbarrier=self.sbarrier,
                                         wbarrier=self.sbarrier)

        sync_kernel = SyncKernel(f'sync_kernel_from_{self.wbarrier}_to_{self.sbarrier}')
        sync_kernel.construct([], [], {})
        sync_kernel.set_sbarrier(self.sbarrier)

        job = SHJob()
        if self.vars_address is not None:
            var_dict = self.search_vars()
            job.loading_variable(var_dict, self.vars_address)
            
        job.scalar_wait(False, self.wbarrier)
        job._fn(sync_kernel)
        job.set_addr_generator(in_addr_generator)
        job.set_addr_generator(out_addr_generator)
        if first_task:
            job._job(first_task.lower())
        if elem_task:
            i = Var("i", dtype=SHType.int32)
            with job._for(i, 0, i < loop_times, 1):
                job._job(elem_task.lower())
        job._job(odd_task.lower())
        return job

    def tile_h(self, kh, sh):
        _, b, oh, och, ow, ocl = self.tensor_out_list[0].shape
        tile_num, _, ih, ich, iw, icl = self.tensor_in_list[0].shape
        max_ih = L2.L2_SIZE // 2 // (ich * icl * iw * 2)
        max_oh = L2.L2_SIZE // 2 // (och * ocl * ow * 2)
        if max_oh >= oh and max_ih >= ih:
            tile_oh_len = oh
        else:
            tile_oh_len = min(max_oh, oh, calc_conv_out_axis(max_ih, kh, sh, 1))
        loop_times = oh // tile_oh_len
        oh_odd_len = oh % tile_oh_len
        if oh_odd_len == 0:
            oh_odd_len = tile_oh_len
            loop_times -= 1
        return tile_oh_len, loop_times, oh_odd_len

    def param_check(self):
        in_tile_num, b, ih, ich, iw, icl = self.tensor_in_list[0].shape
        assert in_tile_num == 1
        assert b <= 4
        # if b < 4:
        #     kh, kw = self.attrs["kernel_shape"]
        #     sh, sw = self.attrs["strides"]
        #     tp, lp, bp, rp = self.attrs["pads"]
        #     w_overlap = calc_overlap(kw, sw, 1)
        #     assert lp + rp == 0
        #     assert w_overlap == 0
        #     assert iw % L2.CORE_NUM == 0

    # TODO support b % 4 == 0 if necessary
    def gen_addr_generator(self, tensor, engine, tile_h_len, loop_times, addr_offset=0):
        tile_num, b, h, ch, w, cl = tensor.shape
        addr_generator = AddrGenerator(engine, 0, tensor.addr + addr_offset, first_flag=1, \
            length=[loop_times + 1], stride=[tile_h_len*ch*w*cl*tensor.ele_bytes])
        return addr_generator

    def gen_elem_tensor(self, tensor, addr_generator, tile_h_len):
        tile_num, b, h, ch, w, cl = tensor.shape
        elem_tensor = tensor.clone(name=tensor.name + '_elem',
                                   shape=(tile_num, b, tile_h_len, ch, w, cl),
                                   addr=0 if addr_generator else tensor.addr,
                                   addr_generator=addr_generator,
                                   strides=[[tile_h_len * ch * w * cl * tensor.ele_bytes // L2.DMA_UNITS, b, 1, 1],
                                            [1, h * ch * w * cl * tensor.ele_bytes // L2.DMA_UNITS, 0, 0]])
        return elem_tensor
