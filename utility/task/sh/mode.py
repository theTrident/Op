from enum import Enum, auto


class Mode(Enum):
    SRC = auto()
    DST = auto()
    LOOP = auto()
    REMAIN = auto()
    PREFILL = auto()
    DECODE = auto()
    CHUNK_PREFILL = auto()
    STATIC = auto()
    DYNAMIC = auto()


class Communication(Enum):
    P2P = auto()
    BROADCAST = auto()
    ALL2ALL = auto()
    ALL2ONE = auto()
    ONE2ALL = auto()
    GATHER = auto()
    SCATTER = auto()
    MULTICAST = auto()
    NO_NOC = auto()