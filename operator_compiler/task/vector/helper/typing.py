from AGOPS.utility import Expr, AddrGenerator
from typing import NamedTuple, Union, List


class LayoutKind(object):
    K16 = 'K16'
    ELEMENT_WISE = 'ELEMENT_WISE'


class K16Shape(NamedTuple):
    tile_axis: int
    k: int
    sequence_len: Union[int, Expr]
    k_16: int


class K16Kind(object):
    tile_axis: str = 'tile_axis'
    k: str = 'k'
    sequence_len: str = 'sequence_len'
    k_16: str = 'k_16'


class CoreTileOrder(object):
    horizontal = 'horizontal'
    vertical = 'vertical'


class SplitInfo(object):

    def __init__(self,
                 kind: LayoutKind,
                 axis: List = None,
                 core: List = None,
                 order: List = None,
                 addr_gen: AddrGenerator = None,
                 addr_gen_id = 0,
                 out_tile_axis = -1,
                 before_tilling = -1,
                 core_tile_order: CoreTileOrder = CoreTileOrder.vertical,
                 tcm_region=None) -> None:
        """ The split info for load/store kernel.

        Args:
            kind (LayoutKind): The layout of data.
            axis (List, optional): The axis which need to split, only support one axis now. Defaults to None.
            core (List, optional): The core id list corresponding with axis. Defaults to None expression as all core.
            order (List, optional): Use to trans order of data can' change last axis. Defaults to None.
            before_tilling int: The axis which before outer tilling sz.
            out_tile_axis: The axis which outer tilling
        """
        self.kind = kind
        if axis is not None:
            assert len(axis) == 1, '[vec][Split]::nonsupport multi axis split auto.'
        self.axis = axis
        self.before_tilling = before_tilling
        self.outer_tile_axis = out_tile_axis
        self.core = core
        self.order = order
        if self.order is not None:
            assert order[-1] == len(order) - 1, "[vec][Split]::can't change last axis."

        self.addr_gen = addr_gen
        self.addr_gen_id = addr_gen_id
        self.core_tile_order = core_tile_order
        self.tcm_region = tcm_region
