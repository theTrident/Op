# system module

# standard module
from typing import List, Dict, Union
import json

# self-build module
from AGOPS.utility import Var, Array, Expr

from dataclasses import dataclass


# VarInfo  = NamedTuple("VarInfo",  [("obj", Union[Var, Array, int]), ("pos", Union[Expr, list]), ("slot", Union[int, list]), ("region", TCMRegion)])
@dataclass
class VarInfo:
    obj: Union[Var, Array, int]
    pos: Union[Expr, List]
    slot: Union[int, List]
    region: 'TCMRegion'

