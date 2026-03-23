# system module
import enum

# standard module

# self-build module

from dataclasses import dataclass
from typing import List, Any


@dataclass
class Tensor_Info:
    name: str
    shape: List[int]
    dtype: Any
    map: List = None

    def __post_init__(self):
        if self.map is None:
            self.map = []


# Tensor_Info = NamedTuple("Tensor_Info", [("name", str), ("shape", list), ("dtype", SHType), ("map", list)])
class Container():

    def __init__(self) -> None:
        self.cntr_type = None

    def check(self):
        ...

    def restore(self):
        ...

    def check(self):
        ...

    def save(self):
        ...


class CntrType(enum.Enum):
    Params = enum.auto()
    NormOperator = enum.auto()
    LoopOperator = enum.auto()
    LoopSubgraph = enum.auto()
    Graph = enum.auto()
    Runtime = enum.auto()
    Inst = enum.auto()
    Cfg = enum.auto()
    Agic = enum.auto()
