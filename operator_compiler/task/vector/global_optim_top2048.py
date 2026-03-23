from ast import Pass
from copy import deepcopy
import math

from AGOPS.operator_compiler.task.vector.vector_task import VecTask
from AGOPS.operator_compiler.task.vector.helper import VecSchedule
from AGOPS.operator_compiler.task.vector.helper.typing import SplitInfo, LayoutKind
from AGOPS.utility import L2, SHType, Var, BufferType, VectorAttrs
from AGOPS.operator_compiler.kernel import KlRDMA, KTop16


class GlobalOptimTop2048Task(VecTask):
    
    # TODO
    pass