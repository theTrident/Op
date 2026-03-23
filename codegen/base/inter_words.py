import enum

Max_INST_Size = 0x800000


class FileName:
    mem_name = "memory_plan"
    tile_name = "tile_map"
    cfg_name = "graph_cfg"
    inst_name = "test"
    agic_name = "agic_module"
    simu_name = "simulator_data"
    engine_name = "engine_data"


class JobName:
    mem_plan = "mem_plan_job"
    start_sync = "start_sync_job"
    sub_head = "subgraph_head_job"
    sub_tail = "subgraph_tail_job"
    total_modify = "total_modify_job"


class SHTensorType(enum.Enum):
    StatTensor = enum.auto()
    DynaTensorIn = enum.auto()
    DynaTensorMid = enum.auto()
    DynaTensorOut = enum.auto()
