from enum import Enum, auto


class GraphMode(Enum):
    PREFILL = 0
    DECODE = 1


class SplitMode(Enum):
    NORMAL = 1
    REMAIN = 0


class SideMode(Enum):
    SRC = 'src'
    DST = 'dst'


class AttentionType(Enum):
    """Attention type enumeration"""
    MHA_INTEGER_HEAD = auto()  # MHA with integer number of Q,K,V heads per core
    MHA_FRACTIONAL_HEAD = auto()  # MHA with fractional number of Q,K,V heads per core
    GQA_INTEGER_HEAD = auto()  # GQA with integer number of Q,K,V heads per core
    GQA_Q_INTEGER_HEAD = auto()  # GQA with integer Q heads but fractional KV heads per core
    GQA_FRACTIONAL_HEAD = auto()  # GQA with fractional number of Q,K,V heads per core


class Algorithm(Enum):
    Normal_Attention = auto()
    Flash_Attention = auto()
