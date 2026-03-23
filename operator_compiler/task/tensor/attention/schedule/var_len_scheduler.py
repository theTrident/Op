"""
Variable Length Attention Scheduler.

This module provides schedulers for variable length multi-head attention.
It handles mixed prefill and decode requests in a single batch.

This file serves as an aggregation module that imports all VarLen scheduler classes
from their respective modules for convenient access.
"""

# Base scheduler
from AGOPS.operator_compiler.task.tensor.attention.schedule.var_len_base_scheduler import VarLenScheduler

# Prefill schedulers
from AGOPS.operator_compiler.task.tensor.attention.schedule.var_len_prefill_scheduler import VarLenPrefillScheduler
from AGOPS.operator_compiler.task.tensor.attention.schedule.var_len_prefill_gqa_round_scheduler import VarLenPrefillGQARoundScheduler
from AGOPS.operator_compiler.task.tensor.attention.schedule.var_len_prefill_gqa_allround_scheduler import VarLenPrefillGQAAllRoundScheduler

# Decode schedulers
from AGOPS.operator_compiler.task.tensor.attention.schedule.var_len_decode_scheduler import VarLenDecodeScheduler
from AGOPS.operator_compiler.task.tensor.attention.schedule.var_len_decode_gqa_round_scheduler import VarLenDecodeGQARoundScheduler
from AGOPS.operator_compiler.task.tensor.attention.schedule.var_len_decode_gqa_allround_scheduler import VarLenDecodeGQAAllRoundScheduler

__all__ = [
    'VarLenScheduler',
    'VarLenPrefillScheduler',
    'VarLenPrefillGQARoundScheduler',
    'VarLenPrefillGQAAllRoundScheduler',
    'VarLenDecodeScheduler',
    'VarLenDecodeGQARoundScheduler',
    'VarLenDecodeGQAAllRoundScheduler',
]
