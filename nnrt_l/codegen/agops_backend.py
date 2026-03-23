"""AGOPS Backend for NNRT-L Code Generation.

This backend maps NNRT-L IR to the AGOPS main library,
directly creating SHJob with Kernel instances.

Design assumptions:
    - IR has eliminated fake layout transformations (identity reshape/transpose)
    - Parallel semantics: stride from parallel is added to tensor map's dst stride
    - Load dst stride: only used for core partitioning
    - Compute kernels: shape prepends core dimension (e.g., [64,128] -> [4,64,128])

The mapping for a simple add case:
    nnrt.parallel (tile level) -> view slicing only, no stride
    nnrt.parallel (core level) -> CoreParallelInfo attached to tensor
    nnrt.load -> KlRDMA kernel (L2 dst stride computed here for core distribution)
    nnrt.add  -> AddKernel (shape prepends core dimension)
    nnrt.store -> KlWDMA kernel
"""
from typing import Any, Dict, List

from .base import CodeGenBackend, CodeGenContext
from ..ir.node import (
    Module, Func, Parallel, Load, Store, Add, For, Synchronize, Reshape, If
)

# Import KL IR types for lowered operations
from ..ir.kl import (
    KlRDMA as KlRDMANode, KlWDMA as KlWDMANode, KlTDMA as KlTDMANode,
    KlBinaryOp, KlReduce, KlTernaryOp, KlFusedOp, KlGemmOp, KlAddrGenerator,
    KlTensorType, MemoryLocation, Value, TDMATransferMode,
    # Synchronization operations
    KlScalarSet, KlScalarWait, KlScalarSetInterBarrier, KlScalarWaitInter,
    KlSetBarrierSemaphore,
)

# Import AGOPS main library components
from AGOPS.utility import SHJob, SHTensor, Var, BufferType, ParallelDataMap, SHType, Str2SHType
from AGOPS.utility.addr_generator import AddrGenerator
from AGOPS.utility.hardware_info import EngineName, TCMRegion
from AGOPS.operator_compiler.kernel import KlRDMA, KlWDMA, KlTDMA, AddKernel, GemmKernel
from AGOPS.operator_compiler.kernel import (
    RMSPowReduceKernel, RMSMulsAddsRsqrtKernel, RMSMulMul, ReduceSumKernel,
    SubKernel, MulKernel, DivKernel, ReduceMaxKernel
)

# Hardware constants
DMA_UNITS = 128
L2_SIZE_PER_CORE = 256 * 1024  # 256KB per core

# MemoryLocation to BufferType mapping
LOC_TO_BUFFER_TYPE = {
    MemoryLocation.TCM: BufferType.TCM,
    MemoryLocation.L2: BufferType.L2,
    MemoryLocation.NOC_L2: BufferType.NOC_L2,
    MemoryLocation.NOC_TCM: BufferType.NOC_TCM,
}


class AgopsCodeGenContext(CodeGenContext):
    """Extended context for AGOPS code generation."""

    def __init__(self):
        super().__init__()
        self.addr_generators = {}  # (engine_type, dma_id) -> AddrGenerator


class AgopsBackend(CodeGenBackend):
    """Backend that generates SHJob from NNRT-L IR.
    
    This backend directly creates Kernel instances and builds an SHJob
    that can be executed on the target hardware.
    """
    
    def __init__(self):
        super().__init__()
        self.ctx = AgopsCodeGenContext()
        self.job = None
        self._value_counter = 0  # Counter for generating unique names

    def _get_value_name(self, value) -> str:
        """Get a unique name for a Value object.

        MLIR-style Values don't store names, so we generate unique identifiers.
        Uses source_name if available (set during lowering), otherwise generates
        a unique name based on value type and counter.

        Args:
            value: A Value object (BlockArgument, OpResult, etc.)

        Returns:
            A unique string identifier for the value
        """
        # If value has source_name (set during lowering), use it
        if hasattr(value, 'source_name') and value.source_name:
            return value.source_name

        # For BlockArgument, use arg number
        if hasattr(value, '_arg_number'):
            return f"arg{value._arg_number}"

        # For OpResult, use result number and owner info
        if hasattr(value, '_result_number') and hasattr(value, '_owner'):
            owner = value._owner
            if hasattr(owner, 'name') and owner.name:
                return f"{owner.name}_res{value._result_number}"
            self._value_counter += 1
            return f"v{self._value_counter}"

        # Fallback: generate unique name
        self._value_counter += 1
        return f"v{self._value_counter}"

    def _set_head_addr_id_if_present(self, kernel, node) -> None:
        """Set head_addr_id on kernel when the IR op carries head_id."""
        head_id = getattr(node, "head_id", None)
        if head_id is not None and hasattr(kernel, "set_head_addr_id"):
            kernel.set_head_addr_id(head_id)

    def visit_module(self, node: Module) -> SHJob:
        """Visit module and process all functions."""
        results = []
        for region in node.regions:
            for block in region.blocks:
                for stmt in block.stmts:
                    result = self.dispatch(stmt)
                    if result is not None:
                        results.append(result)
        return results[0] if len(results) == 1 else results
    
    def visit_func(self, node: Func) -> SHJob:
        """Visit function and generate SHJob with kernels."""
        self.job = SHJob()

        # Process function body - KlAddrGenerator nodes are at block start
        # and will be visited first via visit_KlAddrGenerator
        for region in node.regions:
            for block in region.blocks:
                for stmt in block.stmts:
                    self.dispatch(stmt)

        return self.job

    def visit_KlAddrGenerator(self, node: KlAddrGenerator) -> None:
        """Visit KlAddrGenerator and create AddrGenerator for code generation.

        KlAddrGenerator nodes are placed at block start by LoadStoreLoweringPass.
        They are visited first during normal dispatch order.
        """
        # Convert engine_type string to EngineName enum
        engine_type = EngineName.rdma if node.engine_type == 'rdma' else EngineName.wdma
        dma_id = node.dma_id

        # Convert symbolic expressions to values
        # Use explicit default values instead of `or 0` to avoid masking dynamic expressions
        base_addr = self._eval_dynamic_expr(node.base_addr)
        if base_addr is None:
            base_addr = 0
        length = self._eval_dynamic_expr(node.length)
        if length is None:
            length = 0
        stride = self._eval_dynamic_expr(node.stride)
        if stride is None:
            stride = 0

        addr_gen = AddrGenerator(
            engine_type=engine_type,
            id=dma_id,
            base_add=base_addr,
            first_flag=1,
            length=[length],
            stride=[stride]
        )
        # Use (engine_type_str, dma_id) as key since rdma/wdma ids are separate
        key = (node.engine_type, dma_id)
        self.ctx.addr_generators[key] = addr_gen
        self.job.set_addr_generator(addr_gen)

    def visit_parallel(self, node: Parallel) -> Any:
        """Visit parallel node - processes body statements.

        All tensor type information is embedded in KL-IR operations,
        so we only need to recursively process the body.
        """
        for region in node.body:
            for block in region.blocks:
                for stmt in block.stmts:
                    self.dispatch(stmt)
        return None

    def visit_load(self, node: Load) -> None:
        """Visit load node - should not be called after lowering."""
        raise NotImplementedError("Load should be lowered to KlRDMA")
    
    def visit_store(self, node: Store) -> None:
        """Visit store node - should not be called after lowering."""
        raise NotImplementedError("Store should be lowered to KlWDMA")
    
    def visit_add(self, node: Add) -> None:
        """Visit add node - should not be called after lowering."""
        raise NotImplementedError("Add should be lowered to KlBinaryOp")
    
    def visit_synchronize(self, node: Synchronize) -> None:
        """Visit synchronize node.

        When target is not None, the barrier values are already set on the
        defining operation at IR construction time via Synchronize.__init__.

        When target is None, generate scalar_wait/scalar_set for explicit
        synchronization barriers.
        """
        # If target exists, barrier setting is done at IR level
        if node.target is not None:
            return None

        # No target - generate scalar_wait/scalar_set
        # Note: _to_int_list already filters out 0 and -1
        wb = node._to_int_list(node.get_wb())
        sb = node._to_int_list(node.get_sb())

        if wb:
            self.job.scalar_wait(False, wb)
        if sb:
            self.job.scalar_set(sb)

        return None

    def visit_reshape(self, node: Reshape) -> None:
        """Visit reshape node - no-op in KL-IR architecture.

        Reshape information is embedded in KL-IR tensor types.
        """
        return None

    def visit_for(self, node: For) -> None:
        """Visit for loop node and create job._for structure.

        Uses SHJob's _for API to create proper loop structure instead of unrolling.
        The loop induction variable is stored in context for use by subview operations.
        """
        # Explicit handling instead of `or 0` to avoid masking dynamic expressions
        lb = self._eval_dynamic_expr(node.lb)
        if lb is None:
            lb = 0
        ub = self._eval_dynamic_expr(node.ub)
        if ub is None:
            raise ValueError(f"Cannot resolve loop upper bound: {node.ub}")
        step = self._eval_dynamic_expr(node.step)
        if step is None:
            step = 1

        # Get the unique induction variable name from the For node
        loop_var_name = node.iv_name
        loop_var = Var(loop_var_name, dtype=SHType.int32)

        # Store loop variable in context for dynamic expression evaluation
        self.ctx.current_loop_vars = getattr(self.ctx, 'current_loop_vars', {})
        self.ctx.current_loop_vars[loop_var_name] = loop_var

        # Use job._for to create proper loop structure
        with self.job._for(loop_var, lb, loop_var < ub, step):
            # Process loop body
            for region in node.body:
                for block in region.blocks:
                    for stmt in block.stmts:
                        self.dispatch(stmt)

        # Clear loop variable after loop completes
        if loop_var_name in self.ctx.current_loop_vars:
            del self.ctx.current_loop_vars[loop_var_name]

        return None

    def visit_if(self, node: If) -> None:
        """Visit if node and create job._if structure.

        Uses SHJob's _if API for conditional execution.
        """
        # Evaluate condition - may return bool (static) or Var expression (dynamic)
        cond_value = self._eval_dynamic_expr(node.condition)

        if isinstance(cond_value, bool):
            # Static condition - only process the taken branch (no job._if needed)
            if cond_value:
                for block in node.then_region.blocks:
                    for stmt in block.stmts:
                        self.dispatch(stmt)
            elif node.has_else():
                for block in node.else_region.blocks:
                    for stmt in block.stmts:
                        self.dispatch(stmt)
        else:
            # Dynamic condition - use job._if
            with self.job._if(cond_value):
                for block in node.then_region.blocks:
                    for stmt in block.stmts:
                        self.dispatch(stmt)

            # Handle else branch if present
            if node.has_else():
                # Use _else() method for else branch
                with self.job._else():
                    for block in node.else_region.blocks:
                        for stmt in block.stmts:
                            self.dispatch(stmt)

        return None

    # ========================================================================
    # KL IR Visitors (for lowered operations)
    # ========================================================================

    def visit_KlRDMANode(self, node: KlRDMANode) -> KlRDMA:
        """Visit KlRDMA node and create KlRDMA kernel.

        KL IR KlRDMA has pre-computed shapes and strides from lowering passes.
        Uses SSA operands/results for type access (unified type source):
        - src_type from operand.type
        - dst_type from res.type

        Strides are stored in type.stride (Type-level approach).
        """
        # Get tensor types using properties (unified type source)
        # src_type from operand, dst_type from result
        src_kl_type = node.src_type
        dst_kl_type = node.dst_type

        # Convert KlTensorType to SHTensor
        src_tensor = self._kl_tensor_to_shtensor(src_kl_type)
        dst_tensor = self._kl_tensor_to_shtensor(dst_kl_type)

        # Apply strides from op attributes (set by DMAStrideComputePass)
        src_tensor.strides = (node.src_strides)
        dst_tensor.strides = (node.dst_strides)

        # Create KlRDMA kernel
        k_load = KlRDMA(node.name)
        k_load.construct([src_tensor], [dst_tensor], {})

        # Set barriers
        k_load.set_sbarrier(node.sb)
        k_load.set_wbarrier(node.wb)

        # Set inter-tile barriers if present
        if node.inter_sb:
            k_load.set_inter_sbarrier(node.inter_sb)
        if node.inter_wb:
            k_load.set_inter_wbarrier(node.inter_wb)
        self._set_head_addr_id_if_present(k_load, node)

        # Set addr_generator if present
        if node.addr_gen is not None:
            # Look up by (engine_type, dma_id) from addr_gen's type
            key = (node.addr_gen.type.engine_type, node.addr_gen.type.dma_id)
            if key in self.ctx.addr_generators:
                addr_gen = self.ctx.addr_generators[key]
                src_tensor.addr_generator = addr_gen
                dst_tensor.addr_generator = addr_gen
                # When using AddrGenerator, set src_addr to 0
                # The actual address is computed by hardware using AddrGenerator's base_addr
                src_tensor.addr = 0

        # Add kernel to job
        self.job._fn(k_load)

        return k_load

    def visit_KlWDMANode(self, node: KlWDMANode) -> KlWDMA:
        """Visit KlWDMA node and create KlWDMA kernel.

        KL IR KlWDMA has pre-computed shapes and strides from lowering passes.
        Uses SSA operands/results for type access (unified type source):
        - src_type from operand.type
        - dst_type from res.type

        Strides are stored in op attributes (set by DMAStrideComputePass).
        """
        # Get tensor types using properties (unified type source)
        src_kl_type = node.src_type
        dst_kl_type = node.dst_type

        # Get NOC config from dst_type (stored in KlTensorType by NocCommLoweringPass)
        inter_addr_id = dst_kl_type.inter_addr_id
        tile_offset_size = dst_kl_type.tile_offset_size

        # For noc_broadcast with 0x200000 hardware mechanism, convert to single-core shape.
        # Do NOT apply this to noc_all_to_all (also uses inter_addr_id=6).
        if node.noc_op_kind == "noc_broadcast" and inter_addr_id == 6:
            src_kl_type = self._to_single_core_kl_type(src_kl_type)
            dst_kl_type = self._to_single_core_kl_type(dst_kl_type)

        # Convert KlTensorType to SHTensor
        src_tensor = self._kl_tensor_to_shtensor(src_kl_type)
        dst_tensor = self._kl_tensor_to_shtensor(dst_kl_type)

        # Handle noc_gather dynamic L2 address: base_addr + tile_id * tile_offset_size
        if tile_offset_size is not None and tile_offset_size > 0:
            lid = Var('lid', SHType.int32)
            base_addr = dst_tensor.addr if isinstance(dst_tensor.addr, int) else 0
            dst_tensor.addr = base_addr + lid * tile_offset_size

        # Apply strides from op attributes (set by DMAStrideComputePass)
        if node.src_strides is not None:
            src_tensor.strides = (node.src_strides)
        if node.dst_strides is not None:
            dst_tensor.strides = (node.dst_strides)

        # Create KlWDMA kernel
        k_store = KlWDMA(node.name)
        k_store.construct([src_tensor], [dst_tensor], {})

        # Set barriers
        k_store.set_sbarrier(node.sb)
        k_store.set_wbarrier(node.wb)

        # Set inter-tile barriers for NOC operations
        if node.inter_sb:
            k_store.set_inter_sbarrier(node.inter_sb)
        if node.inter_wb:
            k_store.set_inter_wbarrier(node.inter_wb)

        # Explicit head_id from synchronize() takes precedence.
        if getattr(node, "head_id", None) is not None:
            self._set_head_addr_id_if_present(k_store, node)
        # Otherwise, for NOC ops use inter_addr_id from destination type.
        elif inter_addr_id is not None:
            k_store.set_head_addr_id(inter_addr_id)

        # Set addr_generator if present
        if node.addr_gen is not None:
            key = (node.addr_gen.type.engine_type, node.addr_gen.type.dma_id)
            if key in self.ctx.addr_generators:
                addr_gen = self.ctx.addr_generators[key]
                src_tensor.addr_generator = addr_gen
                dst_tensor.addr_generator = addr_gen
                # When using AddrGenerator, set dst_addr (TCM side) to 0
                # The actual address is computed by hardware using AddrGenerator's base_addr
                dst_tensor.addr = 0

        # Add kernel to job
        self.job._fn(k_store)

        return k_store

    def visit_KlTDMANode(self, node: KlTDMANode) -> KlTDMA:
        """Visit KlTDMA node and create KlTDMA kernel.

        KL IR KlTDMA is for inter-core communication within a tile.
        - core_merge: Uses src_strides (stride2=L2_STRIDE_UNIT) to gather from multiple cores
        - core_broadcast: Uses src_strides (stride2=0) to read same data repeatedly,
                         and dst_strides (stride2=L2_STRIDE_UNIT) to write to multiple cores

        Note: For TDMA, we use node.dst directly (not dst_type property) for the actual
        write address. The result's type may have a different semantic address
        (e.g., core_merge result uses base address 0x20000, but actual write is at 0x20080).
        """
        # Get tensor types using properties (unified type source)
        src_kl_type = node.src_type
        dst_kl_type = node.dst_type  # Use result type

        # Convert KlTensorType to SHTensor
        src_tensor = self._kl_tensor_to_shtensor(src_kl_type)
        dst_tensor = self._kl_tensor_to_shtensor(dst_kl_type)

        # Get strides from op attributes (set by NocCommLoweringPass)
        src_strides = node.src_strides
        dst_strides = node.dst_strides

        # Determine operation type from transfer_mode enum
        is_core_merge = node.transfer_mode == TDMATransferMode.MERGE
        is_core_broadcast = node.transfer_mode == TDMATransferMode.BROADCAST

        if is_core_merge:
            # core_merge: modify shape for kernel requirements
            # 1. Change core dimension from num_cores to num_cores-1 (e.g., 4 -> 3)
            # 2. Insert dimension 1 before core dimension

            # Calculate data_size_bytes per core (before shape modification)
            # This is used to offset dst_addr to skip core 0's own data
            src_shape_orig = list(src_tensor.shape)
            data_elements = 1
            for i, s in enumerate(src_shape_orig):
                if i != node.core_axis:  # Skip core dimension
                    data_elements *= int(s) if isinstance(s, int) else 1
            data_size_bytes = data_elements * src_tensor.ele_bytes

            src_shape = list(src_tensor.shape)
            src_shape[node.core_axis] = 3
            src_shape.insert(node.core_axis, 1)
            src_tensor = src_tensor.clone(shape=tuple(src_shape))

            dst_shape = list(dst_tensor.shape)
            dst_shape[node.core_axis] = 3
            dst_shape.insert(node.core_axis, 1)
            # Offset dst_addr by data_size_bytes to skip core 0's own data
            # The result's addr (in IR) is the logical start address of merged data
            # but actual TDMA write needs to skip core 0's portion
            dst_addr = dst_tensor.addr + data_size_bytes
            dst_tensor = dst_tensor.clone(shape=tuple(dst_shape), addr=dst_addr)

            # Apply src_strides for gather pattern
            src_tensor.strides = (src_strides)

        elif is_core_broadcast:
            # Modify src shape: insert broadcast dimension after core_axis
            src_shape = list(src_tensor.shape)
            src_shape.insert(node.core_axis + 1, 3)
            src_tensor = src_tensor.clone(shape=tuple(src_shape))

            # Apply src_strides (stride2=0 for broadcast read)
            src_tensor.strides = (src_strides)

            # dst shape should be same as src shape
            dst_tensor = dst_tensor.clone(shape=tuple(src_shape))

            # Apply dst_strides for writing to multiple cores
            if dst_strides is not None:
                dst_tensor.strides = (dst_strides)

        else:
            # NORMAL mode (e.g., lowered Copy): preserve multi-core shape/core_map and
            # apply remap strides when provided by lowering.
            if src_strides is not None:
                src_tensor.strides = (src_strides)
            if dst_strides is not None:
                dst_tensor.strides = (dst_strides)

        # For MERGE/BROADCAST TDMA, kernel operates as a single-source/single-dst core transfer
        if is_core_merge or is_core_broadcast:
            src_tensor.core_map = ParallelDataMap(node.core_axis, 1, [node.src_core])
            dst_tensor.core_map = ParallelDataMap(node.core_axis, 1, [node.dst_core])

        # Create KlTDMA kernel
        k_tdma = KlTDMA(node.name)
        k_tdma.construct([src_tensor], [dst_tensor], {})

        # Set barriers
        k_tdma.set_sbarrier(node.sb)
        k_tdma.set_wbarrier(node.wb)

        # Set inter-tile barriers if present
        if node.inter_sb:
            k_tdma.set_inter_sbarrier(node.inter_sb)
        if node.inter_wb:
            k_tdma.set_inter_wbarrier(node.inter_wb)
        self._set_head_addr_id_if_present(k_tdma, node)

        # Add kernel to job
        self.job._fn(k_tdma)

        return k_tdma

    def visit_KlGemmOp(self, node: KlGemmOp) -> Any:
        """Visit KlGemmOp node and create GemmKernel.

        GEMM kernels expect logical tensor shapes (e.g. [kh, m, kl]) rather than
        the explicit core-split shapes carried in KL-IR. We restore the logical
        shape here by merging the explicit core axis into the split source axis
        described by core_map split metadata.
        """
        if node.trans_a:
            raise NotImplementedError("KlGemmOp codegen does not support trans_a=True yet")
        if node.trans_b:
            raise NotImplementedError("KlGemmOp codegen does not support trans_b=True yet")
        if node.accumulate:
            raise NotImplementedError("KlGemmOp codegen does not support accumulate=True yet")

        a_kl_type = node.a_type
        b_kl_type = node.b_type
        dst_kl_type = node.dst_type

        a_tensor = self._kl_tensor_to_shtensor(a_kl_type)
        b_tensor = self._kl_tensor_to_shtensor(b_kl_type)
        dst_tensor = self._kl_tensor_to_shtensor(dst_kl_type)

        a_tensor = self._restore_gemm_tensor_shape(a_tensor, a_kl_type, tensor_role="A")
        dst_tensor = self._restore_gemm_tensor_shape(dst_tensor, dst_kl_type, tensor_role="DST")

        k_gemm = GemmKernel(node.name)
        k_gemm.construct([a_tensor, b_tensor], [dst_tensor], {})

        k_gemm.set_sbarrier(node.sb)
        k_gemm.set_wbarrier(node.wb)

        if node.inter_sb:
            k_gemm.set_inter_sbarrier(node.inter_sb)
        if node.inter_wb:
            k_gemm.set_inter_wbarrier(node.inter_wb)
        self._set_head_addr_id_if_present(k_gemm, node)

        self.job._fn(k_gemm)
        return k_gemm

    def visit_KlBinaryOp(self, node: KlBinaryOp) -> Any:
        """Visit KlBinaryOp node and create corresponding kernel.

        Maps to AddKernel, SubKernel, MulKernel, DivKernel based on op_kind.
        Uses type properties for unified type access (same source as printer).
        """
        # Get tensor types using properties (unified type source)
        lhs_kl_type = node.lhs_type
        rhs_kl_type = node.rhs_type
        dst_kl_type = node.dst_type

        # Convert KlTensorType to SHTensor
        lhs_tensor = self._kl_tensor_to_shtensor(lhs_kl_type)
        rhs_tensor = self._kl_tensor_to_shtensor(rhs_kl_type)
        dst_tensor = self._kl_tensor_to_shtensor(dst_kl_type)

        # Select kernel class based on op_kind
        kernel_map = {
            'add': AddKernel,
            'sub': SubKernel,
            'mul': MulKernel,
            'div': DivKernel,
        }
        kernel_class = kernel_map.get(node.op_kind, AddKernel)

        # Create kernel
        k_op = kernel_class(node.name)
        k_op.construct([lhs_tensor, rhs_tensor], [dst_tensor], {})

        # Set barriers
        k_op.set_sbarrier(node.sb)
        k_op.set_wbarrier(node.wb)

        # Set inter-tile barriers if present
        if node.inter_sb:
            k_op.set_inter_sbarrier(node.inter_sb)
        if node.inter_wb:
            k_op.set_inter_wbarrier(node.inter_wb)
        self._set_head_addr_id_if_present(k_op, node)

        # Add kernel to job
        self.job._fn(k_op)

        return k_op

    def visit_KlReduce(self, node: KlReduce) -> Any:
        """Visit KlReduce node and create corresponding kernel.

        Maps to ReduceSumKernel, RMSPowReduceKernel, ReduceMaxKernel based on reduce_kind.
        Uses type properties for unified type access (same source as printer).

        For PowReduce (reduce_kind='pow'), the kernel only supports 2D tensors (m, n).
        If the input has more than 2 dimensions, non-reduce axes are flattened into one.
        For example: input (2, 16, 16) with axis=[2] -> flattened to (32, 16)
        """
        # Get tensor types using properties (unified type source)
        src_kl_type = node.src_type
        dst_kl_type = node.dst_type

        # Convert KlTensorType to SHTensor
        src_tensor = self._kl_tensor_to_shtensor(src_kl_type)
        dst_tensor = self._kl_tensor_to_shtensor(dst_kl_type)

        # For PowReduce and ReduceSum, flatten to (1, m, n) shape for kernel
        # and determine the axis for 2D kernel
        kernel_axis = None
        if node.reduce_kind == 'pow' and src_tensor is not None:
            src_tensor, dst_tensor, kernel_axis = self._flatten_for_pow_reduce(
                src_tensor, dst_tensor, node.axis
            )
        elif node.reduce_kind == 'sum' and src_tensor is not None:
            src_tensor, dst_tensor, kernel_axis = self._flatten_for_reduce_sum(
                src_tensor, dst_tensor, node.axis
            )

        # Select kernel class based on reduce_kind
        kernel_map = {
            'sum': ReduceSumKernel,
            'pow': RMSPowReduceKernel,
            'max': ReduceMaxKernel,
            'min': ReduceMaxKernel,  # TODO: Add ReduceMinKernel if available
        }
        kernel_class = kernel_map.get(node.reduce_kind, ReduceSumKernel)

        # Build attrs for kernel
        attrs = {}
        if kernel_axis is not None:
            attrs['axis'] = kernel_axis

        # Create kernel
        k_reduce = kernel_class(node.name)
        k_reduce.construct([src_tensor], [dst_tensor], attrs)

        # Set barriers
        k_reduce.set_sbarrier(node.sb)
        k_reduce.set_wbarrier(node.wb)

        # Set inter-tile barriers if present
        if node.inter_sb:
            k_reduce.set_inter_sbarrier(node.inter_sb)
        if node.inter_wb:
            k_reduce.set_inter_wbarrier(node.inter_wb)
        self._set_head_addr_id_if_present(k_reduce, node)

        # Add kernel to job
        self.job._fn(k_reduce)

        return k_reduce

    def visit_KlTernaryOp(self, node: KlTernaryOp) -> Any:
        """Visit KlTernaryOp node and create corresponding kernel.

        Maps to RMSMulMul for op_kind='mulmul'.
        Uses type properties for unified type access (same source as printer).
        """
        # Get tensor types using properties (unified type source)
        a_kl_type = node.a_type
        b_kl_type = node.b_type
        c_kl_type = node.c_type
        dst_kl_type = node.dst_type

        # Convert KlTensorType to SHTensor
        a_tensor = self._kl_tensor_to_shtensor(a_kl_type)
        b_tensor = self._kl_tensor_to_shtensor(b_kl_type)
        c_tensor = self._kl_tensor_to_shtensor(c_kl_type)
        dst_tensor = self._kl_tensor_to_shtensor(dst_kl_type)

        # Create kernel (currently only mulmul is supported)
        if node.op_kind == 'mulmul':
            k_op = RMSMulMul(node.name)
            k_op.construct([a_tensor, b_tensor, c_tensor], [dst_tensor], {})
        else:
            raise ValueError(f"Unknown ternary op_kind: {node.op_kind}")

        # Set barriers
        k_op.set_sbarrier(node.sb)
        k_op.set_wbarrier(node.wb)

        # Set inter-tile barriers if present
        if node.inter_sb:
            k_op.set_inter_sbarrier(node.inter_sb)
        if node.inter_wb:
            k_op.set_inter_wbarrier(node.inter_wb)
        self._set_head_addr_id_if_present(k_op, node)

        # Add kernel to job
        self.job._fn(k_op)

        return k_op

    def visit_KlFusedOp(self, node: KlFusedOp) -> Any:
        """Visit KlFusedOp node and create corresponding kernel.

        Maps to RMSMulsAddsRsqrtKernel for op_kind='muls_adds_rsqrt'.
        Uses type properties for unified type access (same source as printer).
        """
        # Get tensor types using properties (unified type source)
        src_kl_type = node.src_type
        dst_kl_type = node.dst_type

        # Convert KlTensorType to SHTensor
        src_tensor = self._kl_tensor_to_shtensor(src_kl_type)
        dst_tensor = self._kl_tensor_to_shtensor(dst_kl_type)

        # Parse scalar inputs
        eps_value = 1e-5
        mean_value = 1
        for name, value in node.scalar_inputs:
            if name == 'eps':
                # eps can be float, int, or wrapped types - use _eval_dynamic_expr for consistency
                evaluated = self._eval_dynamic_expr(value)
                if evaluated is not None:
                    eps_value = evaluated
            elif name == 'mean':
                # mean is typically ConstantValue wrapped int - evaluate to extract value
                evaluated = self._eval_dynamic_expr(value)
                if evaluated is not None:
                    mean_value = evaluated

        # Create kernel
        if node.op_kind == 'muls_adds_rsqrt':
            # Create scalar tensors for mean and eps
            mean_tensor = SHTensor(
                name=f"mean_{node.name}",
                shape=(1,),
                dtype=SHType.fp32,
                addr=0,
                location=BufferType.L2,
                strides=None
            )
            mean_tensor.scalar = 1.0 / mean_value if mean_value != 0 else 1.0

            eps_tensor = SHTensor(
                name=f"eps_{node.name}",
                shape=(1,),
                dtype=SHType.fp32,
                addr=0,
                location=BufferType.L2,
                strides=None
            )
            eps_tensor.scalar = eps_value

            k_op = RMSMulsAddsRsqrtKernel(node.name)
            k_op.construct([src_tensor, mean_tensor, eps_tensor], [dst_tensor], {})
        else:
            raise ValueError(f"Unknown fused op_kind: {node.op_kind}")

        # Set barriers
        k_op.set_sbarrier(node.sb)
        k_op.set_wbarrier(node.wb)

        # Set inter-tile barriers if present
        if node.inter_sb:
            k_op.set_inter_sbarrier(node.inter_sb)
        if node.inter_wb:
            k_op.set_inter_wbarrier(node.inter_wb)
        self._set_head_addr_id_if_present(k_op, node)

        # Add kernel to job
        self.job._fn(k_op)

        return k_op

    # ========================================================================
    # KL IR Synchronization Visitors
    # ========================================================================

    def visit_KlScalarSet(self, node: KlScalarSet) -> None:
        """Visit KlScalarSet node and generate scalar_set call.

        KlScalarSet is a local barrier set operation (SCALAR_SET instruction).
        """
        if node.barriers:
            self.job.scalar_set(node.barriers)
        return None

    def visit_KlScalarWait(self, node: KlScalarWait) -> None:
        """Visit KlScalarWait node and generate scalar_wait call.

        KlScalarWait is a local barrier wait operation (SCALAR_WAIT instruction).
        """
        if node.barriers:
            self.job.scalar_wait(False, node.barriers)
        return None

    def visit_KlScalarSetInterBarrier(self, node: KlScalarSetInterBarrier) -> None:
        """Visit KlScalarSetInterBarrier node and generate scalar_set_inter_barrier call.

        KlScalarSetInterBarrier is an inter-tile barrier set operation.
        """
        if node.barriers:
            self.job.scalar_set_inter_barrier(node.barriers)
        return None

    def visit_KlScalarWaitInter(self, node: KlScalarWaitInter) -> None:
        """Visit KlScalarWaitInter node and generate inter-tile scalar_wait call.

        KlScalarWaitInter is an inter-tile barrier wait operation (SCALAR_WAIT with is_inter=True).
        """
        if node.barriers:
            self.job.scalar_wait(True, node.barriers)
        return None

    def visit_KlSetBarrierSemaphore(self, node: KlSetBarrierSemaphore) -> None:
        """Visit KlSetBarrierSemaphore node and configure barrier semaphore count.

        KlSetBarrierSemaphore configures how many signals a barrier must receive
        before it triggers. Typically set to (tile_num - 1) for all-to-all sync.
        """
        self.job.set_inter_barrier_semaphore(node.barrier_id, node.count)
        return None

    def _to_single_core_kl_type(self, kl_type: KlTensorType) -> KlTensorType:
        """Convert KlTensorType to single-core shape for noc_broadcast.

        For noc_broadcast with 0x200000 hardware mechanism, the hardware
        broadcasts data from single core to all cores automatically.
        This method sets the core dimension to 1.

        Args:
            kl_type: Original KlTensorType with multi-core shape

        Returns:
            New KlTensorType with core dimension set to 1
        """
        # Use core_map to find core dimension
        if kl_type.core_map is None:
            return kl_type

        core_axis = kl_type.core_map.axis
        if core_axis is None or core_axis >= len(kl_type.shape):
            return kl_type

        # Set core dimension to 1
        shape = list(kl_type.shape)
        shape[core_axis] = 1
        return kl_type.clone(shape=tuple(shape))

    def _restore_gemm_tensor_shape(
        self,
        tensor: SHTensor,
        kl_type: KlTensorType,
        tensor_role: str = "tensor"
    ) -> SHTensor:
        """Restore GEMM logical shape by merging core axis into split source axis.

        The split source axis comes from KL core_map metadata:
        - split_logical_axis: axis in logical shape (without core axis)
        - split_explicit_axis: axis in explicit shape (with core axis)

        This method only adjusts shape. It does not change layout/strides.
        """
        if tensor is None or kl_type is None or kl_type.core_map is None:
            return tensor

        cm = kl_type.core_map
        shape = list(tensor.shape)
        rank = len(shape)

        core_axis = int(cm.axis)
        core_num = int(cm.core_num)
        split_logical = getattr(cm, "split_logical_axis", None)
        split_explicit = getattr(cm, "split_explicit_axis", None)

        if core_axis < 0:
            core_axis += rank
        if core_axis < 0 or core_axis >= rank:
            raise ValueError(
                f"GEMM {tensor_role} invalid core axis: core_map.axis={cm.axis}, shape={tensor.shape}"
            )

        if split_logical is None or split_explicit is None:
            raise ValueError(
                f"GEMM {tensor_role} requires split metadata in core_map, got "
                f"split_logical={split_logical}, split_explicit={split_explicit}, shape={tensor.shape}"
            )

        if not isinstance(split_logical, int) or not isinstance(split_explicit, int):
            raise TypeError(
                f"GEMM {tensor_role} split metadata must be int, got "
                f"split_logical={split_logical}, split_explicit={split_explicit}"
            )

        logical_rank = rank - 1
        if split_logical < 0 or split_logical >= logical_rank:
            raise ValueError(
                f"GEMM {tensor_role} split_logical={split_logical} out of range for logical rank {logical_rank}"
            )
        if split_explicit < 0 or split_explicit >= rank:
            raise ValueError(
                f"GEMM {tensor_role} split_explicit={split_explicit} out of range for rank {rank}"
            )
        if split_explicit == core_axis:
            raise ValueError(
                f"GEMM {tensor_role} split_explicit axis cannot equal core axis: {split_explicit}"
            )

        expected_explicit = split_logical + (1 if split_logical >= core_axis else 0)
        if split_explicit != expected_explicit:
            raise ValueError(
                f"GEMM {tensor_role} split metadata mismatch: expected split_explicit={expected_explicit}, "
                f"got {split_explicit} (split_logical={split_logical}, core_axis={core_axis})"
            )

        core_axis_dim = shape[core_axis]
        if not isinstance(core_axis_dim, int):
            raise ValueError(
                f"GEMM {tensor_role} requires static core dim, got shape[{core_axis}]={core_axis_dim}"
            )
        if core_axis_dim != core_num:
            raise ValueError(
                f"GEMM {tensor_role} core dim mismatch: shape[{core_axis}]={core_axis_dim}, core_num={core_num}"
            )

        split_axis_dim = shape[split_explicit]
        if not isinstance(split_axis_dim, int):
            raise ValueError(
                f"GEMM {tensor_role} requires static split dim, got shape[{split_explicit}]={split_axis_dim}"
            )

        # Remove explicit core axis, then merge the split source axis with core_num.
        merged_shape = shape[:core_axis] + shape[core_axis + 1:]
        split_axis_after_remove = split_explicit - 1 if split_explicit > core_axis else split_explicit
        if split_axis_after_remove < 0 or split_axis_after_remove >= len(merged_shape):
            raise ValueError(
                f"GEMM {tensor_role} split axis became invalid after removing core axis: "
                f"split_explicit={split_explicit}, core_axis={core_axis}, shape={tensor.shape}"
            )
        merged_shape[split_axis_after_remove] = core_axis_dim * split_axis_dim

        return tensor.clone(name=None, shape=tuple(merged_shape))

    def _kl_tensor_to_shtensor(self, kl_type: KlTensorType) -> SHTensor:
        """Convert KlTensorType to SHTensor.

        Args:
            kl_type: KL IR tensor type with shape, dtype, location, addr, strides

        Returns:
            SHTensor ready for kernel construction
        """
        if kl_type is None:
            return None

        buffer_type = LOC_TO_BUFFER_TYPE.get(kl_type.loc, BufferType.L2)

        # Get address (handle symbolic expressions)
        addr = 0 if kl_type.addr is None else self._eval_dynamic_expr(kl_type.addr)
        # Convert shape elements: int (static) or dynamic expr -> Var (tiling)
        shape = tuple(self._eval_dynamic_expr(dim) for dim in kl_type.shape)
        # Determine tcm_region based on location
        # For TCM tensors, default to Offline region
        tcm_region = TCMRegion.Offline
        # Create SHTensor
        tensor = SHTensor(
            name=kl_type.name or "tensor",
            shape=shape,
            dtype=kl_type.dtype if isinstance(kl_type.dtype, int) else SHType.fp16,
            addr=addr,
            location=buffer_type,
            strides=None,
            tcm_region=tcm_region
        )

        # Set core_map if present
        if kl_type.core_map is not None:
            tensor.core_map = ParallelDataMap(
                int(kl_type.core_map.axis),
                int(kl_type.core_map.core_num),
                [int(x) for x in kl_type.core_map.core_ids]
            )

        # Set inter_addr_id for NOC operations
        if kl_type.inter_addr_id is not None:
            tensor.inter_addr_id = kl_type.inter_addr_id

        return tensor

    # ========== Private helper methods ==========

    def _flatten_for_reduce(self, src_tensor: SHTensor, dst_tensor: SHTensor,
                             reduce_axes: List[int], reduce_first: bool = False,
                             merge_core_to_reduce: bool = False) -> tuple:
        """Flatten tensor for reduce kernels.

        Kernels expect 3D tensors: (1, m, n) where reduce is on axis -1 or -2.

        Args:
            src_tensor: Source SHTensor
            dst_tensor: Destination SHTensor
            reduce_axes: List of axes to reduce
            reduce_first: If True, output shape is (1, reduce, non_reduce) with axis=-2
                          If False, output shape is (1, non_reduce, reduce) with axis=-1
            merge_core_to_reduce: If True, merge core axis into reduce dimension

        Returns:
            Tuple of (flattened_src, flattened_dst, kernel_axis)
        """
        if src_tensor is None:
            return src_tensor, dst_tensor, None

        src_shape = list(src_tensor.shape)
        ndim = len(src_shape)

        # Normalize reduce_axes to positive indices
        normalized_axes = set()
        for axis in reduce_axes:
            axis_val = axis.value if hasattr(axis, 'value') else axis
            norm_axis = axis_val if axis_val >= 0 else ndim + axis_val
            normalized_axes.add(norm_axis)

        # Optionally merge core axis into reduce
        if merge_core_to_reduce and src_tensor.core_map is not None:
            core_axis = getattr(src_tensor.core_map, 'axis', 0)
            normalized_axes.add(core_axis)

        # Remove trailing dimensions of size 1
        while len(src_shape) > 1 and src_shape[-1] == 1:
            src_shape = src_shape[:-1]
        ndim = len(src_shape)

        # Compute reduce and non-reduce sizes
        reduce_size = 1
        non_reduce_size = 1
        for i, dim in enumerate(src_shape):
            if i in normalized_axes:
                reduce_size *= dim if isinstance(dim, int) else dim
            else:
                non_reduce_size *= dim if isinstance(dim, int) else dim

        # Determine output shape and kernel_axis
        if reduce_first:
            new_src_shape = (1, reduce_size, non_reduce_size)
            kernel_axis = -2
        else:
            new_src_shape = (1, non_reduce_size, reduce_size)
            kernel_axis = -1

        # Clone source tensor
        flattened_src = src_tensor.clone(name=src_tensor.name, shape=new_src_shape, strides=None)

        # Adjust core_map
        if src_tensor.core_map is not None:
            cm = src_tensor.core_map
            flattened_src.core_map = ParallelDataMap(
                axis=1,  # Point to middle axis after prepending 1
                tile_num=cm.tile_num,
                tile_id_list=list(getattr(cm, 'tile_id_list', cm.core_ids)),
                die_id_list=list(getattr(cm, 'die_id_list', []))
            )

        # Handle destination tensor
        if dst_tensor is not None:
            dst_shape = list(dst_tensor.shape)
            while len(dst_shape) > 1 and dst_shape[-1] == 1:
                dst_shape = dst_shape[:-1]

            dst_non_reduce_size = 1
            dst_reduce_size = 1
            for i, dim in enumerate(dst_shape):
                if i in normalized_axes:
                    dst_reduce_size *= dim if isinstance(dim, int) else dim
                else:
                    dst_non_reduce_size *= dim if isinstance(dim, int) else dim

            if reduce_first:
                new_dst_shape = (1, dst_reduce_size, dst_non_reduce_size)
            else:
                new_dst_shape = (1, dst_non_reduce_size, dst_reduce_size)

            flattened_dst = dst_tensor.clone(name=dst_tensor.name, shape=new_dst_shape, strides=None)

            cm = dst_tensor.core_map or src_tensor.core_map
            if cm is not None:
                flattened_dst.core_map = ParallelDataMap(
                    axis=1,
                    tile_num=cm.tile_num,
                    tile_id_list=list(getattr(cm, 'tile_id_list', cm.core_ids)),
                    die_id_list=list(getattr(cm, 'die_id_list', []))
                )
        else:
            flattened_dst = None

        return flattened_src, flattened_dst, kernel_axis

    def _flatten_for_pow_reduce(self, src_tensor: SHTensor, dst_tensor: SHTensor,
                                reduce_axes: List[int]) -> tuple:
        """Flatten for PowReduce kernel. Shape: (1, non_reduce, reduce), axis=-1."""
        return self._flatten_for_reduce(src_tensor, dst_tensor, reduce_axes,
                                        reduce_first=False, merge_core_to_reduce=False)

    def _flatten_for_reduce_sum(self, src_tensor: SHTensor, dst_tensor: SHTensor,
                                reduce_axes: List[int]) -> tuple:
        """Flatten for ReduceSum kernel. Shape: (1, reduce, non_reduce), axis=-2."""
        return self._flatten_for_reduce(src_tensor, dst_tensor, reduce_axes,
                                        reduce_first=True, merge_core_to_reduce=True)

    def _eval_dynamic_expr(self, expr) -> Any:
        """Evaluate a dynamic expression that may contain loop variables.

        Returns either:
        - An integer if the expression is static
        - A Var or Var expression if it contains loop variables
        """
        if expr is None:
            return None

        # ConstantValue should be unwrapped in frontend (vector_op_lowering)
        assert not (hasattr(expr, 'constant') and hasattr(expr, 'get_constant')), \
            f"ConstantValue should not reach backend, got: {expr}"

        # Integer or float constant - preserve type
        if isinstance(expr, (int, float)):
            return expr

        # String - return as Var (for symbolic names)
        if isinstance(expr, str):
            loop_vars = getattr(self.ctx, 'current_loop_vars', {})
            return loop_vars.get(expr, Var(expr))

        # constexpr - unwrap and recursively evaluate
        if hasattr(expr, 'value') and type(expr).__name__ == 'constexpr':
            return self._eval_dynamic_expr(expr.value)

        # Var - return from loop context or create new one
        if hasattr(expr, 'label'):
            var_name = str(expr.label)
            loop_vars = getattr(self.ctx, 'current_loop_vars', {})
            return loop_vars.get(var_name, Var(var_name))

        # BracketExpr - unwrap
        if hasattr(expr, 'expr_list'):
            return self._eval_dynamic_expr(expr.expr_list)

        # Expr with binary operation
        if hasattr(expr, 'lop') and hasattr(expr, 'rop') and hasattr(expr, 'op'):
            lhs = self._eval_dynamic_expr(expr.lop)
            rhs = self._eval_dynamic_expr(expr.rop)
            if lhs is None or rhs is None:
                return None

            op = expr.op
            # Arithmetic operators
            if op == '+':
                return lhs + rhs
            elif op == '-':
                return lhs - rhs
            elif op == '*':
                return lhs * rhs
            elif op in ('/', '//'):
                return lhs // rhs
            elif op == '%':
                return lhs % rhs
            # Comparison operators (for If conditions)
            elif op == '==':
                return lhs == rhs
            elif op == '!=':
                return lhs != rhs
            elif op == '<':
                return lhs < rhs
            elif op == '<=':
                return lhs <= rhs
            elif op == '>':
                return lhs > rhs
            elif op == '>=':
                return lhs >= rhs

        return None
