from copy import deepcopy

from abc import abstractmethod
from collections import namedtuple
from typing import Tuple, Union, Dict, List, NamedTuple

from AGOPS.utility import SHTensor, L2, ParallelDataMap, BufferType, EngineName
from AGOPS.operator_compiler.kernel import KlRDMA, KlWDMA, KlDLT, KlTDMA

from AGOPS.operator_compiler.task.vector.helper.typing import LayoutKind, SplitInfo, K16Shape, K16Kind, CoreTileOrder


def load(tcm_tensor: SHTensor, l2_addr: int, split_info: SplitInfo, attrs: Union[None, Dict] = None) -> Tuple[KlRDMA, SHTensor]:
    if split_info.kind == LayoutKind.K16:
        return LoadK16(tcm_tensor, l2_addr, split_info, attrs).load()
    elif split_info.kind == LayoutKind.ELEMENT_WISE:
        return LoadElementWise(tcm_tensor, l2_addr, split_info, attrs).load()


def trans(src_tensor: SHTensor, dst_addr, order: List[int]) -> Tuple[KlDLT, SHTensor]:
    return Trans(src_tensor, dst_addr, order).trans()


def store(l2_tensor: SHTensor, tcm_addr, split_info: SplitInfo, attrs: Union[None, Dict] = None) -> Tuple[KlWDMA, SHTensor]:
    if split_info.kind == LayoutKind.K16:
        return StoreK16(l2_tensor, tcm_addr, split_info, attrs).store()
    elif split_info.kind == LayoutKind.ELEMENT_WISE:
        return StoreElementWise(l2_tensor, tcm_addr, split_info, attrs).store()
    else:
        assert False, '[vec][sch]::error store specific'


def copy(src_tensor: SHTensor, dst_addr, src_core: int, dst_core: int, broadcast: bool = False):
    if src_core == -1 or dst_core == -1:
        return CoreCopy().copy(src_tensor, dst_addr, broadcast)
    else:
        return TileCopy().copy(src_tensor, dst_addr, src_core, dst_core, broadcast)


class DMAPattern(object):

    def __init__(self) -> None:
        pass

    def prod(self, shape: Tuple):
        t = 1
        for d in shape:
            t = t * d
        return t

    def split_shape_as_c(self, shape, c_map: ParallelDataMap) -> K16Shape:
        # c_map = self.src_tensor.core_map
        src_shape = shape
        if c_map is not None:  # All core when c_map is None, and no axis need split.
            src_shape = list(src_shape)
            src_shape[c_map.axis] = src_shape[c_map.axis] // c_map.tile_num
            if isinstance(shape, K16Shape):
                src_shape = K16Shape(*src_shape)
            else:
                src_shape = src_shape
        return src_shape

    def gen_trans_strides(self, src_tensor: SHTensor, order: List[int], unit=128) -> Union[List[int], None]:

        def get_stride(pos):
            return self.prod(tuple(src_shape[order[pos] + 1:])) * width // unit

        if order is None:
            return None

        src_shape = self.split_shape_as_c(src_tensor.shape, src_tensor.core_map)
        target_shape = [src_shape[i] for i in order]
        width = self.src_tensor.ele_bytes
        assert target_shape[-1] * width % unit == 0, f"[Vec][auto trans]::can't trans, need align with{unit} B."
        strides = [[target_shape[-1] * width // unit, target_shape[-2], target_shape[-3], target_shape[-4]],
                   [1, get_stride(-2), get_stride(-3), get_stride(-4)]]

        return strides

    def get_axis_out_tilling_strides(self, tensor: SHTensor):
        s = tuple(tensor.shape)
        width = tensor.ele_bytes
        axis = self.split_info.outer_tile_axis

        return [[self.prod(s[axis:]) * width // 128, self.prod(s[:axis]), 1, 1],
                [1, self.prod(s[axis:]) // s[axis] * self.split_info.before_tilling * width // 128, 0, 0]]

    def gen_split_axis_to_c_strides(self, t: SHTensor, info: SplitInfo, unit=128):
        """Used for gen strides that split specific axic to each core."""
        if info.axis == None:
            return None
        tcm_shape = tuple(t.shape)
        width = t.ele_bytes
        core_num = len(info.core) if info.core is not None else 4
        split_axis = info.axis[0]

        if info.core_tile_order == CoreTileOrder.horizontal:
            base_len = self.prod(tcm_shape[split_axis + 1:]) * width
            strides = [[base_len // unit, core_num, tcm_shape[split_axis] // core_num, 1], [1, L2.L2_SIZE // unit, base_len // unit, 0]]
        else:
            base_len = tcm_shape[split_axis] // core_num * self.prod(tcm_shape[split_axis + 1:]) * width
            strides = [[base_len // unit, core_num, self.prod(tcm_shape[:split_axis]), 1], [1, L2.L2_SIZE // unit, base_len // unit, 0]]

        return strides


class Load(DMAPattern):

    def __init__(self, tcm_tensor: SHTensor, l2_addr: int, split_info: SplitInfo, attrs: Union[None, Dict] = None) -> None:
        self.tcm_tensor: SHTensor = tcm_tensor
        self.l2_addr: int = l2_addr
        self.split_info: SplitInfo = split_info
        self.attrs = attrs
        if attrs is None:
            self.attrs = {}

        if self.split_info.addr_gen is not None:
            self.split_info.addr_gen.id = self.split_info.addr_gen_id
            self.tcm_tensor = self.tcm_tensor.clone(addr=0, addr_generator=self.split_info.addr_gen)

    @abstractmethod
    def load(self) -> Tuple[KlRDMA, SHTensor]:
        ...

    def gen_split_axis_to_c_strides(self):
        return super().gen_split_axis_to_c_strides(self.tcm_tensor, self.split_info)


class LoadK16(Load):

    def load(self) -> Tuple[KlRDMA, SHTensor]:
        # TODO Change shape when after trans.
        src_strides = None
        if self.split_info.order is not None:
            src_strides = self.gen_trans_strides(self.tcm_tensor, self.split_info.order)

        if self.split_info.before_tilling != -1:
            src_strides = self.get_axis_out_tilling_strides(self.tcm_tensor)

        dst_strides = self.gen_split_axis_to_c_strides()

        tile_num = 4 if self.split_info.core is None else len(self.split_info.core)
        if self.split_info.axis is not None:
            c_map = ParallelDataMap(self.split_info.axis[0], tile_num, [i for i in range(tile_num)])
        else:
            c_map = None
        tcm_tensor = self.tcm_tensor.clone(strides=src_strides, loc=BufferType.TCM, core_map=c_map)
        l2_tensor = self.tcm_tensor.clone(addr=self.l2_addr, loc=BufferType.L2, strides=dst_strides, core_map=c_map)
        k_load = KlRDMA('load_' + tcm_tensor.name)
        k_load.construct([deepcopy(tcm_tensor)], [deepcopy(l2_tensor)], self.attrs)

        return k_load, l2_tensor.clone(strides=None, addr_generator=None)


class LoadElementWise(Load):

    def gen_split_axis_to_c_strides(self, unit=128):
        if self.split_info.axis == None:
            return None
        tcm_shape = self.tcm_tensor.shape
        width = self.tcm_tensor.ele_bytes
        core_num = len(self.split_info.core) if self.split_info.core is not None else 4
        split_axis = self.split_info.axis[0]

        base_len = tcm_shape[split_axis] // core_num * width
        strides = [[base_len // unit, core_num, 1, 1], [1, L2.L2_SIZE // unit, 0, 0]]

        return strides

    def load(self) -> Tuple[KlRDMA, SHTensor]:
        dst_strides = self.gen_split_axis_to_c_strides()
        tile_num = 4 if self.split_info.core is None else len(self.split_info.core)
        if self.split_info.axis is None:
            c_map = None
        else:
            c_map = ParallelDataMap(self.split_info.axis[0], tile_num, [i for i in range(tile_num)])
        tcm_tensor = self.tcm_tensor.clone(loc=BufferType.TCM, core_map=c_map)
        l2_tensor = self.tcm_tensor.clone(addr=self.l2_addr, loc=BufferType.L2, strides=dst_strides, core_map=c_map)
        k_load = KlRDMA('load_' + tcm_tensor.name)
        k_load.construct([deepcopy(tcm_tensor)], [deepcopy(l2_tensor)], self.attrs)

        return k_load, l2_tensor.clone(strides=None, addr_generator=None)


class Store(DMAPattern):

    def __init__(self, l2_tensor: SHTensor, tcm_addr, split_info: SplitInfo, attrs: Union[None, Dict] = None) -> None:
        self.l2_tensor: SHTensor = l2_tensor
        self.tcm_addr = tcm_addr  #: int = tcm_addr
        self.split_info: SplitInfo = split_info
        self.attrs = attrs
        if attrs is None:
            self.attrs = {}

        if self.split_info.addr_gen is not None:
            self.split_info.addr_gen.engine_type = EngineName.wdma
            self.split_info.addr_gen.id = self.split_info.addr_gen_id
            # self.l2_tensor = self.l2_tensor.clone(addr=0, addr_generator=self.split_info.addr_gen)
            self.tcm_addr = 0

    @abstractmethod
    def store(self) -> Tuple[KlWDMA, SHTensor]:
        ...


class StoreK16(Store):

    def store(self) -> Tuple[KlWDMA, SHTensor]:
        src_strides = self.gen_split_axis_to_c_strides(self.l2_tensor, self.split_info)
        dst_strides = None
        if self.split_info.order is not None:
            dst_strides = self.gen_trans_strides(self.l2_tensor, self.split_info.order)
        if self.split_info.before_tilling != -1:
            dst_strides = self.get_axis_out_tilling_strides(self.l2_tensor)

        tile_num = 4 if self.split_info.core is None else len(self.split_info.core)
        if self.split_info.axis is not None:
            c_map = ParallelDataMap(self.split_info.axis[0], tile_num, [i for i in range(tile_num)])
        else:
            c_map = None
        tcm_region = self.l2_tensor.tcm_region if self.split_info.tcm_region == None else self.split_info.tcm_region
        l2_tensor = self.l2_tensor.clone(strides=src_strides, loc=BufferType.L2, core_map=c_map)
        tcm_tensor = self.l2_tensor.clone(addr=self.tcm_addr,
                                          loc=BufferType.TCM,
                                          strides=dst_strides,
                                          addr_generator=self.split_info.addr_gen,
                                          core_map=c_map,
                                          tcm_region=tcm_region)
        k_store = KlWDMA('store_' + l2_tensor.name)
        k_store.construct([deepcopy(l2_tensor)], [deepcopy(tcm_tensor)], self.attrs)

        return k_store, tcm_tensor.clone(strides=None, addr_generator=None)


class StoreElementWise(Store):

    def store(self) -> Tuple[KlWDMA, SHTensor]:
        src_strides = self.gen_split_axis_to_c_strides(self.l2_tensor, self.split_info)
        dst_strides = None

        tile_num = 4 if self.split_info.core is None else len(self.split_info.core)
        if self.split_info.axis is None:
            c_map = None
        else:
            c_map = ParallelDataMap(self.split_info.axis[0], tile_num, [i for i in range(tile_num)])

        tcm_region = self.l2_tensor.tcm_region if self.split_info.tcm_region == None else self.split_info.tcm_region
        l2_tensor = self.l2_tensor.clone(strides=src_strides, loc=BufferType.L2, core_map=c_map)
        tcm_tensor = self.l2_tensor.clone(addr=self.tcm_addr,
                                          loc=BufferType.TCM,
                                          strides=dst_strides,
                                          addr_generator=self.split_info.addr_gen,
                                          core_map=c_map,
                                          tcm_region=tcm_region)

        k_store = KlWDMA('store_' + l2_tensor.name)
        k_store.construct([deepcopy(l2_tensor)], [deepcopy(tcm_tensor)], self.attrs)

        return k_store, tcm_tensor.clone(strides=None, addr_generator=None)


class Trans(DMAPattern):

    def __init__(self, src_tensor: SHTensor, dst_addr, order) -> None:
        self.src_tensor: SHTensor = src_tensor
        self.dst_addr = dst_addr  #: int        = dst_addr
        self.order = order  #: int           = order

    def change_shape(self, shape) -> NamedTuple:
        orient = [K16Kind.tile_axis, K16Kind.k, K16Kind.sequence_len, K16Kind.k_16]
        after_change_shape = namedtuple('K16Shape', [orient[self.order[0]], orient[self.order[1]], orient[self.order[2]], orient[self.order[3]]])

        return after_change_shape(*[shape[i] for i in self.order])

    def change_c_map(self, before_c_map: ParallelDataMap) -> ParallelDataMap:
        if self.order[before_c_map.axis] != before_c_map.axis:
            assert before_c_map.axis >= 0
            for i, v in enumerate(self.order):
                if v == before_c_map.axis:
                    return ParallelDataMap(i, before_c_map.tile_num, before_c_map.tile_id_list)
        else:
            return before_c_map

    def trans(self) -> Tuple[KlDLT, SHTensor]:
        src_strides = self.gen_trans_strides(self.src_tensor, self.order, unit=16)

        c_map = self.src_tensor.core_map
        dst_c_map = self.change_c_map(self.src_tensor.core_map)
        src_shape = self.split_shape_as_c(self.src_tensor.shape,
                                          self.src_tensor.core_map)  # dlt kernel will not auto-split core axis need split by hand.
        src_tensor = self.src_tensor.clone(shape=src_shape, strides=src_strides, core_map=c_map)
        dst_tensor = self.src_tensor.clone(shape=self.change_shape(src_shape), addr=self.dst_addr)

        k_dlt = KlDLT('trans_' + str(self.order))
        k_dlt.construct([deepcopy(src_tensor)], [deepcopy(dst_tensor)], {})
        # resotre shape to that use coremap represent.
        return k_dlt, dst_tensor.clone(shape=self.change_shape(self.src_tensor.shape), core_map=dst_c_map, strides=None)


class Copy(DMAPattern):
    ...


class CoreCopy(Copy):

    def copy(self, src_tensor: SHTensor, dst_addr, broadcast: bool = False) -> Tuple[KlDLT, SHTensor]:
        c_map = src_tensor.core_map
        src_shape = self.split_shape_as_c(src_tensor.shape, c_map)
        src_tensor = src_tensor.clone(shape=src_shape, strides=None)
        dst_tensor = src_tensor.clone(shape=src_shape, addr=dst_addr, strides=None, core_map=c_map)
        k_cp = KlDLT('cp_' + str(src_tensor.name))
        k_cp.construct([deepcopy(src_tensor)], [deepcopy(dst_tensor)])
        return k_cp, dst_tensor.clone(shape=src_tensor.shape)


class TileCopy(Copy):

    def copy(self, src_tensor: SHTensor, dst_addr, src_core: int, dst_core: int, broadcast: bool = False):
        src_stride = None
        dst_stride = None
        shape = src_tensor.shape
        if broadcast:
            #TODO use addr offset set broadcast.
            shape = (3, *shape)
            stride_len = [self.prod(shape[1:]) * src_tensor.ele_bytes // 128, 3, 1, 1]

            src_stride = [stride_len, [1, 0, 0, 0]]
            dst_stride = [stride_len, [1, L2.L2_SIZE // 128, 0, 0]]

        _src = src_tensor.clone(f'core_{src_core}_{src_tensor.name}',
                                loc=BufferType.L2,
                                shape=shape,
                                strides=src_stride,
                                core_map=ParallelDataMap(0, 1, [src_core]))
        _dst = src_tensor.clone(f'core_{src_core}_{src_tensor.name}',
                                loc=BufferType.L2,
                                shape=shape,
                                strides=dst_stride,
                                addr=dst_addr,
                                core_map=ParallelDataMap(0, 1, [dst_core]))

        k = KlTDMA(f'move_{_src.name}_to_{_dst.name}')
        k.construct([deepcopy(_src)], [deepcopy(_dst)], {})
        if broadcast:
            c_map = ParallelDataMap(0, 4, [i for i in range(4)])
            return k, _dst.clone(strides=None, shape=(4, *shape[1:]), core_map=c_map)
        else:
            return k, _dst.clone(strides=None)
