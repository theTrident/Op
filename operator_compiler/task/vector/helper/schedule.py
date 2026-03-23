from typing import Union, List, Tuple
import copy
from copy import deepcopy

from AGOPS.utility import SHTensor, L2, BufferType, ParallelDataMap, SHType, Expr, AddrGenerator, EngineName

from AGOPS.operator_compiler.task.vector.helper.typing import SplitInfo
from AGOPS.operator_compiler.task.vector.helper.load import load, trans, copy, store

from AGOPS.operator_compiler.kernel import KlRDMA, KlWDMA, KlDLT, KlTDMA
from AGOPS.operator_compiler.task.vector.helper.pipline import ExecPipe


class NocKind(object):
    noc_gather = 'noc_gather'
    noc_broadcast = 'noc_broadcast'
    noc_move = 'noc_move'
    noc_groupring = 'noc_groupring'


class ConcatMode(object):
    normal = 'normal'
    concat_tile = 'concat_tile'
    concat_core = 'concat_core'


class GatherMode(object):
    GatherAllCore = 'gather_all_core_data'
    GatherAllTile = 'gather_all_tile_data'


class VecSchedule(object):

    def __init__(self):
        self.pipe = ExecPipe()
        self.core_axis = None

    def prod(self, shape):
        temp = 1
        for t in shape:
            temp = t * temp
        return temp

    def tilling(self, tensor: SHTensor, axis: int, tile_sz: int) -> Tuple[SHTensor, AddrGenerator]:
        _shape = list(tensor.shape)
        _shape[axis] = tile_sz
        _width = tensor.ele_bytes
        # defaut dma type always rdm,change it when use. defaut id is 0.
        addr_gen = AddrGenerator(EngineName.rdma, 0, tensor.addr, 1, [tensor.shape[axis] // tile_sz],
                                 [tile_sz * self.prod(tensor.shape[axis + 1:]) * _width])

        t = tensor.clone(shape=_shape)
        return t, addr_gen

    def tilling_new(self, tensor: SHTensor, axis: int, tile_sz: int) -> Tuple[SHTensor, AddrGenerator]:
        _shape = list(tensor.shape)
        _shape[axis] = tile_sz
        _width = tensor.ele_bytes
        # defaut dma type always rdm,change it when use. defaut id is 0.
        addr_gen = AddrGenerator(EngineName.wdma, 0, tensor.addr, 1, [tensor.shape[axis] // tile_sz],
                                 [tile_sz * self.prod(tensor.shape[axis + 1:]) * _width])

        t = tensor.clone(shape=_shape)
        return t, addr_gen

    def pad(self, tensor: SHTensor, axis: int, dst_sz: int, dst_addr=None, fack: bool = True) -> Tuple[Union[None, KlDLT], SHTensor]:
        if fack:
            _shape = list(tensor.shape)
            _shape[axis] = dst_sz
            return None, tensor.clone(shape=_shape)
        else:
            s = tensor.shape
            width = tensor.ele_bytes
            dst_strides = [[s[axis] * width // 16, self.prod(s[:axis]), 1, 1], [1, dst_sz * width // 16, 0, 0]]
            k_pad = KlDLT('pad_' + tensor.name)
            k_pad.construct([tensor], [tensor.clone(strides=dst_strides, addr=dst_addr)])
            return k_pad, tensor.clone(shape=(*tensor.shape[:axis], dst_sz), addr=dst_addr)

    def depad(self, tensor: SHTensor, axis: int, dst_sz: int, fack: bool = True) -> Tuple[Union[None, KlDLT], SHTensor]:
        if fack:
            _shape = list(tensor.shape)
            _shape[axis] = dst_sz
            return None, tensor.clone(shape=_shape)

    def set_core_axis(self, core_axis: int):
        self.core_axis = core_axis

    def reset_core_len(self, tensor: SHTensor, len_per_core: int):
        _shape = list(tensor.shape)
        _shape[self.core_axis] = len_per_core
        res = tensor.clone(shape=tuple(_shape))
        return res

    def prod(self, shape: tuple):
        base_prod = 1
        for num in shape:
            base_prod = base_prod * num
        return base_prod

    def c_map_remap(self,
                    src: SHTensor,
                    axis: Union[int, None] = None,
                    tile_num: Union[int, None] = None,
                    tile_list: Union[None, List[int]] = None) -> SHTensor:

        _axis = axis if axis is not None else src.core_map.axis
        _tile_num = tile_num if tile_num is not None else src.core_map.tile_num
        _tile_list = tile_list if tile_list is not None else src.core_map.tile_id_list
        return src.clone(core_map=ParallelDataMap(_axis, _tile_num, _tile_list))

    # TODO addr consider split core axis.
    def split(self, src: SHTensor, axis: int, indices_or_sections: Union[int, List[int]], distributed: bool = False) -> List[SHTensor]:

        def split_primer(src: SHTensor, axis: int, begine_indices: int, end_indices: int):
            _shape = list(src.shape)
            _shape[axis] = end_indices - begine_indices
            if not distributed:
                _addr = src.addr + src.ele_bytes * self.prod(src.shape[axis + 1:]) * begine_indices
            else:
                _addr = src.addr

            if not isinstance(_addr, Expr):  # convert numpy.int to int.
                _addr = int(_addr)

            return src.clone(src.name + f'_axis_{begine_indices}', shape=tuple(_shape), addr=_addr)

        res = []
        if isinstance(indices_or_sections, int):
            for i in range(src.shape[axis] // indices_or_sections):
                begin_indices = i * indices_or_sections
                end_indices = (i + 1) * indices_or_sections
                res.append(split_primer(src, axis, begin_indices, end_indices))
            if src.shape[axis] % indices_or_sections != 0:
                begin_indices = src.shape[axis] // indices_or_sections * indices_or_sections
                end_indices = src.shape[axis]
                res.append(split_primer(src, axis, begin_indices, end_indices))
        else:
            if src.shape[axis] != indices_or_sections[-1]:
                indices_or_sections.append(src.shape[axis])

            sections_begin = 0
            for i, idx in enumerate(indices_or_sections):
                assert idx <= src.shape[axis], 'split sections must < this axis shape.'
                res.append(split_primer(src, axis, sections_begin, idx))
                sections_begin = idx
        return res

    def map_to_l2(self, src: SHTensor, l2_addr: int, core_num=-1, core_axis=None):
        core_map = None
        strides = None
        if core_num > -1:
            core_map = ParallelDataMap(core_axis, tile_num=core_num, tile_id_list=[i for i in range(core_num)])
            if src.shape[core_axis] != 4:
                tensor_sz = src.size // core_num
            else:
                tensor_sz = src.size // src.shape[core_axis]
            strides = [[tensor_sz // 128, 4, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]]

        dst = src.clone(src.name + '_per_core', loc=BufferType.L2, addr=l2_addr, core_map=core_map, strides=strides)
        return dst

    def load_pattern(self, tcm_tensor: SHTensor, l2_addr: int, split_info: SplitInfo, attrs: dict = {}) -> Tuple[KlRDMA, SHTensor]:
        # TODO replace load when release.
        return load(tcm_tensor, l2_addr, split_info, attrs=attrs)

    def store_pattern(self, l2_tensor: SHTensor, tcm_addr, split_info: SplitInfo) -> Tuple[KlWDMA, SHTensor]:
        return store(l2_tensor, tcm_addr, split_info)

    def concat(self, src: List[SHTensor], axis: int, start_add: int = None, mode: str = ConcatMode.normal, core_num: int = None) -> SHTensor:

        def change_shape():
            _shape = list(src[0].shape)
            dst_sz = 0
            for t in src:
                dst_sz += t.shape[axis]
            _shape[axis] = dst_sz
            return _shape

        if mode == ConcatMode.concat_tile:
            _shape = list(src[0].shape)
            _shape[axis] = src[0].tile_map.tile_num
            return src[0].clone(shape=_shape, addr=start_add)
        if mode == ConcatMode.concat_core:
            _shape = list(src[0].shape)
            # Use explicit core_num if provided, otherwise infer from input tensors
            actual_core_num = core_num if core_num is not None else len(src)
            # Key fix: shape[axis] should equal core_num, not the sum of input tensor sizes
            _shape[axis] = actual_core_num
            c_map = ParallelDataMap(axis, actual_core_num, tile_id_list=[i for i in range(actual_core_num)])

            return src[0].clone(shape=tuple(_shape), core_map=c_map)

        if mode == ConcatMode.normal:
            _shape = change_shape()
            return src[0].clone(shape=_shape)

    def copy(self, src: SHTensor, dst, src_core: int = -1, dst_core: int = -1, broadcast: bool = False):
        return copy(src, dst, src_core, dst_core, broadcast)

    def load(self, src: SHTensor, l2_addr: int, core_num: int = -1, core_axis=None, attrs={}, dst_strides=None):
        dst = src.clone(src.name + '_l2', loc=BufferType.L2, addr=l2_addr)
        if core_num > -1:
            dst = self.map_to_l2(dst, l2_addr, core_num=core_num, core_axis=core_axis)
        if dst_strides is not None:
            dst = src.clone(src.name + '_l2', loc=BufferType.L2, addr=l2_addr, strides=dst_strides)

        k_load = KlRDMA('load_' + src.name)
        k_load.construct([deepcopy(src)], [deepcopy(dst)], attrs)
        self.pipe.append(k_load)
        return k_load, dst.clone(addr_generator=None)

    def store(self, ttcm: SHTensor, l2_addr: int, core_num: int = -1, core_axis=None, attrs={}, src_strides=None, dst_strides=None):
        _l2_tensor = ttcm.clone(ttcm.name + '_l2', loc=BufferType.L2, addr=l2_addr)
        if core_num > -1:
            _l2_tensor = self.map_to_l2(_l2_tensor, l2_addr, core_num=core_num, core_axis=core_axis)
        if src_strides is not None:
            _l2_tensor = _l2_tensor.clone(strides=src_strides)

        tcm_tensor = ttcm.clone(loc=BufferType.TCM, strides=dst_strides)
        k_store = KlWDMA('store_' + ttcm.name)
        k_store.construct([deepcopy(_l2_tensor)], [deepcopy(tcm_tensor)], attrs)
        return k_store, tcm_tensor

    def trans(self, src: SHTensor, dst_addr: int, order: List[int]) -> Tuple[KlDLT, SHTensor]:
        return trans(src, dst_addr, order)

    def reshape(self, src: SHTensor, shape, core_map_axis: Union[int, None] = None) -> SHTensor:
        if core_map_axis is not None:  # change core map
            c_map = src.core_map
            c_map.axis = core_map_axis
            src = src.clone(core_map=c_map)

        return src.clone(shape=shape)

    def clear_strides(self, src: SHTensor) -> SHTensor:
        return src.clone(strides=None)

    def split_to_c(self, src: SHTensor, unit: int = 128) -> SHTensor:
        """split tensor to core with strides as core map.

        Args:
            src (SHTensor): tensor need to split, must have core_map info.
            unit (int): The unit of addr align to.

        Returns:
            SHTensor: The tensor with strdies.
        """
        assert src.core_map is not None, '[Vec][sch]::need core info to split.'
        c_map = src.core_map
        _shape = list(src.shape)
        _shape[c_map.axis] = _shape[c_map.axis] // c_map.tile_num

        strdies = [[self.prod(tuple(_shape[c_map.axis:])) * src.ele_bytes // unit, c_map.tile_num, 1, 1], [1, L2.L2_SIZE // unit, 0, 0]]
        return src.clone(strides=strdies)

    def compute(self, kernel, src: List[SHTensor], dst_addr: int, dst_dtype=None, core_map: ParallelDataMap = None, attrs={}, no_trans: bool = True):
        if no_trans:
            dst = src[0].clone(f'c_{src[0].name}_dst', addr=dst_addr, loc=BufferType.L2, dtype=dst_dtype, core_map=core_map)
        else:
            dst = src[0].clone(f'c_{src[0].name}_dst', addr=dst_addr, loc=BufferType.L2, dtype=dst_dtype, core_map=core_map, strides=None)
        k = kernel(f'c_{src[0].name}')
        _src = []
        for t in src:
            _src.append(t.clone(core_map=core_map))

        # _src = [copy.deepcopy(t) for t in src]
        k.construct(_src, [deepcopy(dst)], attrs)
        return k, dst

    def noc_write(self, src: SHTensor, dst_addr, kind: NocKind, dst_dtype: Union[SHType, None] = None, attrs={}, strides=-1):
        if src.loc == BufferType.NOC_L2:
            src.loc = BufferType.L2
        if kind == NocKind.noc_gather:
            inter_addr_id = 5
            if '__dst_id__' in attrs:
                if attrs['__dst_id__'] == 10:  # write to tile 10.
                    inter_addr_id = 8
        elif kind == NocKind.noc_broadcast:
            inter_addr_id = 6
        elif kind == NocKind.noc_move:
            dst_tile_id = attrs['__dst_id__']
            inter_addr_id = dst_tile_id
        elif kind == NocKind.noc_groupring:
            inter_addr_id = 8
        else:
            raise NotImplementedError

        dst = src.clone(loc=BufferType.NOC_L2,
                        addr=dst_addr,
                        dtype=src.dtype if dst_dtype is None else dst_dtype,
                        inter_addr_id=inter_addr_id,
                        strides=src.strides if strides == -1 else strides)
        k_w_one = KlWDMA(kind)
        k_w_one.construct([deepcopy(src)], [deepcopy(dst)], attrs)
        k_w_one.set_head_addr_id(inter_addr_id)
        return k_w_one, dst.clone(loc=BufferType.L2)

    def reduce_v2(self, kernel, src: List[SHTensor], dst_addr):
        ...

    def squeeze(self, a: SHTensor, axis=-1) -> SHTensor:
        res = self.reshape(a, (*a.shape[:axis], *a.shape[axis + 1:]))
        abs_index = len(a.shape) + axis if axis < 0 else axis
        if a.core_map is not None and abs_index < a.core_map.axis:
            res = self.c_map_remap(res, axis=a.core_map.axis - 1)

        return res

    def reduce(self, kernel, src: Union[SHTensor, List[SHTensor]], dst_addr: int, dst_dtype: Union[SHType, None] = None, attrs={}, clear_stride=True):

        def copy_src():
            if isinstance(src, List):
                return [deepcopy(t) for t in src]
            else:
                return [deepcopy(src)]

        if isinstance(src, List):
            _src = src[0].clone()
        else:
            _src = src.clone()

        _dst_dtype = _src.dtype if dst_dtype is None else dst_dtype
        _dst_shape = list(_src.shape)
        _dst_shape[attrs['axis'] if 'axis' in attrs else -1] = 1
        dst = _src.clone('reduce_' + _src.name + '_dst',
                         shape=tuple(_dst_shape),
                         dtype=_dst_dtype,
                         addr=dst_addr,
                         core_map=_src.core_map,
                         strides=None if clear_stride else {})
        _src = _src.clone(strides=None if clear_stride else {})

        k_reduce = kernel('reduce' + _src.name)
        k_reduce.construct(copy_src(), [deepcopy(dst)], attrs)
        return k_reduce, dst

    def write_next_tile(self, src: SHTensor, dst_addr: int, dst_dtype: Union[SHType, None] = None, attrs={}):
        if src.loc == BufferType.NOC_L2:
            src.loc = BufferType.L2
        dst = src.clone(loc=BufferType.NOC_L2, addr=dst_addr, dtype=src.dtype if dst_dtype is None else dst_dtype, inter_addr_id=1)
        k_w_next = KlWDMA("write_to_next")
        k_w_next.construct([deepcopy(src)], [deepcopy(dst)], attrs)
        k_w_next.set_head_addr_id(1)
        return k_w_next, dst

    def write_to_one(self, src: SHTensor, dst_addr: int, dst_dtype: Union[SHType, None] = None, attrs={}) -> Tuple[KlWDMA, SHTensor]:
        if src.loc == BufferType.NOC_L2:
            src.loc = BufferType.L2

        dst = src.clone(loc=BufferType.NOC_L2, addr=dst_addr, dtype=src.dtype if dst_dtype is None else dst_dtype, inter_addr_id=5)
        k_w_one = KlWDMA("write_to_next")
        k_w_one.construct([deepcopy(src)], [deepcopy(dst)], attrs)
        k_w_one.set_head_addr_id(5)
        return k_w_one, dst

    def dlt(self, src: SHTensor, dst: SHTensor, attrs={}):
        k_dlt = KlDLT(f"change_{src.name}_2_{dst.name}")
        k_dlt.construct([deepcopy(src)], [deepcopy(dst)], attrs)
        return k_dlt

    def core_move(self, src: SHTensor, dst_addr: int, src_core: int, dst_core: int, core_axis: int, attrs={}, dst_strides=None):
        _src_shape = list(src.shape)
        _src_shape[core_axis] = 1
        _src = src.clone(f'core{src_core}_{src.name}', shape=tuple(_src_shape), loc=BufferType.L2, core_map=ParallelDataMap(core_axis, 1, [src_core]))

        _dst = src.clone(f'core{dst_core}_{src.name}',
                         shape=tuple(_src_shape),
                         addr=dst_addr,
                         loc=BufferType.L2,
                         core_map=ParallelDataMap(core_axis, 1, [dst_core]),
                         strides=dst_strides)
        k = KlTDMA(f'move_{_src.name}_to_{_dst.name}')
        k.construct([deepcopy(_src)], [deepcopy(_dst)], attrs)
        return k

    def broadcast_other(self, src: SHTensor, dst_addr: int, dst_dtype: Union[SHType, None] = None, attrs: dict = {}) -> \
            Tuple[KlWDMA, SHTensor]:
        if src.loc == BufferType.NOC_L2:
            src.loc = BufferType.L2

        dst = src.clone(loc=BufferType.NOC_L2, addr=dst_addr, dtype=src.dtype if dst_dtype is None else dst_dtype, inter_addr_id=6)

        k_w_one = KlWDMA("write_to_next")
        k_w_one.construct([deepcopy(src)], [deepcopy(dst)], attrs)
        k_w_one.set_head_addr_id(6)
        return k_w_one, dst

    def gather(self, t: SHTensor, dst_addr: int, gather_mode: GatherMode) -> Tuple[List[KlTDMA], SHTensor]:
        """ Gather all data to one core.
        
            Warning: only support Maximum axis split now.

        """
        if gather_mode == GatherMode.GatherAllCore:
            c_axis = t.core_map.axis
            while t.shape[-1] == 1:
                if t.num == 1:
                    break
                assert c_axis != len(t.shape) - 1
                t = self.reshape(t, shape=t.shape[:-1])
            t_l = self.split(t, c_axis, t.shape[c_axis] // t.core_map.tile_num, True)
            t_l = [self.c_map_remap(t, c_axis, 1, [i]) for i, t in enumerate(t_l)]
            if t_l[0].size % 128:
                t_l = [self.reshape(t, (1, t.num), 0) for t in t_l]
                t_l = [self.pad(t, -1, self.ceil(t.shape[-1], 128 // t.ele_bytes))[1] for t in t_l]

            kl_cp = [self.copy(t, dst_addr + (i + 1) * self.ceil(t.size), t.core_map.tile_id_list[0], 0)[0] for i, t in enumerate(t_l[1:])]

            target_t = t.clone(shape=(4, t_l[0].shape[-1]), addr=dst_addr)
            target_t = self.c_map_remap(target_t, 0, 1, [0])
            return kl_cp, target_t

    def ceil(self, size, unit=128):
        return (size + (unit - 1)) // unit * unit
