"""Transform Module for High IR to Kl-IR Conversion.

This module provides transformations from High IR (local view) to Kl-IR (global view).
The transformation process includes:
1. Core dimension materialization (local -> global view)
2. Tensor type lowering (Tensor -> KlTensorType)
3. Load/Store lowering (Load/Store -> KlRDMA/KlWDMA)
4. Stride computation for Kernel format
5. Address resolution (symbolic -> physical)

Usage:
    from nnrt_l.transform import CoreDimMaterializePass, TensorTypeLoweringPass
    from nnrt_l.transform import LoadStoreLoweringPass
    from nnrt_l.ir.pass_manager import PassManager

    pm = PassManager()
    pm.add_pass(CoreDimMaterializePass())
    pm.add_pass(TensorTypeLoweringPass())
    pm.add_pass(LoadStoreLoweringPass())
    pm.run(high_ir_module)
"""

from .core_dim_materialize import (
    CoreDimMaterializePass,
    # MLIR-style pattern infrastructure
    CoreParallelEliminationPattern,
    populateCoreParallelEliminationPatterns,
)
from .tensor_type_lowering import TensorTypeLoweringPass
from .implicit_pad_depad_lowering import ImplicitPadDepadLoweringPass

# LoadStoreLoweringPass and TransformToKl require additional classes
try:
    from .addr_generator_analysis import AddrGeneratorAnalysis, AddrGeneratorInfo
    from .load_store_lowering import LoadStoreLoweringPass
    from .vector_op_lowering import VectorOpLoweringPass
    from .gemm_op_lowering import GemmOpLoweringPass
    from .noc_comm_lowering import NocCommLoweringPass
    from .dma_stride_compute import DMAStrideComputePass
    from .synchronize_lowering import SynchronizeLoweringPass
    __all__ = [
        'CoreDimMaterializePass',
        'CoreParallelEliminationPattern',
        'populateCoreParallelEliminationPatterns',
        'TensorTypeLoweringPass',
        'ImplicitPadDepadLoweringPass',
        'AddrGeneratorAnalysis',
        'AddrGeneratorInfo',
        'LoadStoreLoweringPass',
        'VectorOpLoweringPass',
        'GemmOpLoweringPass',
        'NocCommLoweringPass',
        'DMAStrideComputePass',
        'SynchronizeLoweringPass',
    ]
except ImportError:
    __all__ = [
        'CoreDimMaterializePass',
        'CoreParallelEliminationPattern',
        'populateCoreParallelEliminationPatterns',
        'TensorTypeLoweringPass',
        'ImplicitPadDepadLoweringPass',
    ]

