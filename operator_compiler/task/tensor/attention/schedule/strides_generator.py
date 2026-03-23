from AGOPS.utility.task.sh.layout import RemapPatternAnalyzer, RemapPattern
from AGOPS.utility import map_of_bytes_width, L2, Expr
from AGOPS.utility.task.sh.mode import Mode
from AGOPS.utility import BufferType


class Symbol:
    """Represents a tensor dimension with original value and hint information"""

    def __init__(self, axis_index, original_value, hint_value=None):
        """
        Initialize a Symbol for a tensor dimension
        
        Args:
            axis_index: Original axis index in tensor shape
            original_value: Original dimension value (int or Expr)
            hint_value: Hint value for calculations (optional)
        """
        self.axis = axis_index
        self.original = original_value

        # Determine hint value based on the three rules:
        # 1. Static value -> hint = static value
        # 2. Dynamic with hint -> hint = provided hint
        # 3. Dynamic without hint -> hint = 1
        if not isinstance(original_value, Expr):
            # Static dimension
            self.hint = original_value
        elif hint_value is not None:
            # Dynamic dimension with hint
            self.hint = hint_value
        else:
            # Dynamic dimension without hint
            self.hint = 1

    def __str__(self):
        return f"Symbol(axis={self.axis}, orig={self.original}, hint={self.hint})"

    def __repr__(self):
        return self.__str__()


class StrideConfigGenerator:
    """Generate stride configurations for TCM and L2 tensor operations"""

    def __init__(self, src_tensor, tiled_shape, dst_tensor=None, tcm_tensor=None, l2_tensor=None):
        """
        Initialize stride generator with source and destination tensors

        Args:
            src_tensor: Source tensor (new unified API)
            tiled_shape: Tiled shape for operations
            dst_tensor: Destination tensor (new unified API)
            tcm_tensor: Backward compatibility parameter
            l2_tensor: Backward compatibility parameter
        """
        # Handle backward compatibility
        if tcm_tensor is not None:
            # Old API: __init__(tcm_tensor, tiled_shape, l2_tensor)
            self.src_tensor = tcm_tensor
            self.dst_tensor = l2_tensor
            self.tcm_tensor = tcm_tensor  # Keep for backward compatibility
            self.l2_tensor = l2_tensor    # Keep for backward compatibility
        else:
            # New API: __init__(src_tensor, tiled_shape, dst_tensor)
            self.src_tensor = src_tensor
            self.dst_tensor = dst_tensor
            # Set backward compatibility aliases
            self.tcm_tensor = src_tensor
            self.l2_tensor = dst_tensor

        self.tiled_shape = tiled_shape
        self.src_ele_bytes = map_of_bytes_width[self.src_tensor.dtype]

        # Create symbols for each dimension (source tensor)
        self.symbols = self._create_symbols()

        # Create symbols for destination tensor if provided
        if self.dst_tensor:
            self.dst_symbols = self._create_dst_symbols()
            self.l2_symbols = self.dst_symbols  # Backward compatibility alias

        # Cache hint shape for performance
        self.hint_shape = tuple(symbol.hint for symbol in self.symbols)

        # Cache destination hint shape for performance
        if self.dst_tensor:
            self.dst_hint_shape = tuple(symbol.hint for symbol in self.dst_symbols)
            self.l2_hint_shape = self.dst_hint_shape  # Backward compatibility alias
        else:
            self.dst_hint_shape = None
            self.l2_hint_shape = None

    def _create_symbols(self):
        """Create Symbol objects for each dimension of source tensor"""
        symbols = []

        # Get hints from AGICTensor - check both tcm_hints and user_l2_hints
        src_hints = getattr(self.src_tensor, 'tcm_hints', None) or \
                    getattr(self.src_tensor, 'user_l2_hints', None) or {}

        for i, dim_value in enumerate(self.src_tensor.shape):
            hint_value = None

            if isinstance(dim_value, Expr):
                # Dynamic dimension: check for hint by axis index
                if src_hints and i in src_hints:
                    hint_value = src_hints[i]
                # If no hint found, default to 1
                else:
                    hint_value = 1

            symbol = Symbol(i, dim_value, hint_value)
            symbols.append(symbol)

        return symbols

    def _create_dst_symbols(self):
        """Create Symbol objects for each dimension in destination tensor"""
        if not self.dst_tensor:
            return []

        dst_symbols = []
        dynamic_count = 0

        # Check for user-specified destination hints
        dst_hints = getattr(self.dst_tensor, 'user_l2_hints', None)

        for i, dim_value in enumerate(self.dst_tensor.shape):
            hint_value = None

            if isinstance(dim_value, Expr):
                # Dynamic dimension: only use destination-specific hint
                if dst_hints and i in dst_hints:
                    hint_value = dst_hints[i]  # Use user-specified destination hint
                else:
                    # No destination hint available: use 1 for Expr dimensions
                    hint_value = 1
                dynamic_count += 1
            # For static dimensions, Symbol class will automatically use original value as hint

            symbol = Symbol(i, dim_value, hint_value)
            dst_symbols.append(symbol)

        return dst_symbols

    def _create_l2_symbols(self):
        """Create Symbol objects for each dimension in L2 tensor"""
        if not self.l2_tensor:
            return []

        l2_symbols = []
        dynamic_count = 0

        # Check for user-specified L2 hints
        l2_hints = getattr(self.l2_tensor, 'user_l2_hints', None)

        for i, dim_value in enumerate(self.l2_tensor.shape):
            hint_value = None

            if isinstance(dim_value, Expr):
                # Dynamic dimension: only use L2-specific hint
                if l2_hints and i in l2_hints:
                    hint_value = l2_hints[i]  # Use user-specified L2 hint
                else:
                    # No L2 hint available: use 1 for Expr dimensions
                    hint_value = 1
                dynamic_count += 1
            # For static dimensions, Symbol class will automatically use original value as hint

            symbol = Symbol(i, dim_value, hint_value)
            l2_symbols.append(symbol)

        return l2_symbols

    def generate_strides(self, mode):
        """
        Universal stride generation based on mode

        Args:
            mode: Mode.SRC or Mode.DST

        Returns:
            strides_config: [[len0, len1, len2, len3], [str0, str1, str2, str3]] or None for identity
        """
        if mode == Mode.SRC:
            return self._generate_src_strides()
        elif mode == Mode.DST:
            return self._generate_dst_strides()
        else:
            raise ValueError(f"Unsupported mode: {mode}. Expected Mode.SRC or Mode.DST")

    def generate_tcm_strides(self, mode=Mode.SRC):
        """Generate TCM strides using unified algorithm

        Args:
            mode: Mode.SRC or Mode.DST, determines traversal order

        Returns:
            [[len0, len1, len2, len3], [str0, str1, str2, str3]] or None
        """
        # Determine which tensor to use based on mode
        # Mode.SRC: TCM is source, use src_tensor
        # Mode.DST: TCM is destination, use dst_tensor
        if mode == Mode.SRC:
            tcm_tensor = self.src_tensor
        else:  # Mode.DST
            tcm_tensor = self.dst_tensor

        # Handle linear read case when no remap is specified
        if not tcm_tensor or not hasattr(tcm_tensor, 'remap_fn') or tcm_tensor.remap_fn is None:
            # Linear read: no complex stride configuration needed
            # This matches the documented behavior in CLAUDE.md
            return None

        analyzer = RemapPatternAnalyzer()
        remap_analysis = analyzer.analyze(tcm_tensor.remap_fn)

        # Handle identity pattern
        if remap_analysis.pattern == RemapPattern.IDENTITY:
            return None

        # Temporarily set self.tcm_tensor to the correct tensor for this mode
        # This allows _generate_tcm_pure_tiling and _generate_tcm_strides_unified
        # to work correctly for both SRC and DST modes
        old_tcm_tensor = self.tcm_tensor
        self.tcm_tensor = tcm_tensor
        try:
            # PURE_TILING: use proven implementation
            if remap_analysis.pattern == RemapPattern.PURE_TILING:
                return self._generate_tcm_pure_tiling(remap_analysis)

            # PURE_PERMUTE and PERMUTE_TILING: use unified algorithm
            return self._generate_tcm_strides_unified(remap_analysis, mode)
        finally:
            # Restore original tcm_tensor
            self.tcm_tensor = old_tcm_tensor

    def _generate_tcm_pure_tiling(self, remap_analysis):
        """Generate TCM strides for PURE_TILING pattern (original logic)"""
        # Extract tiling dimensions
        tiling_axes = self._extract_tiling_axes(remap_analysis)
        permute_axes = self._extract_permute_axes(remap_analysis)

        # Pre-compute cumulative strides to avoid repeated calculations
        cumulative_strides, cumulative_static_strides = self._precompute_cumulative_strides(tiling_axes)

        product = 1
        src_lengths = []
        src_strides = []

        i = 0
        while i < len(self.tcm_tensor.shape):
            if i not in tiling_axes and i not in permute_axes:
                # Accumulate dimension size correctly
                product *= self.tcm_tensor.shape[i]
                i += 1

            elif i in tiling_axes:
                src_lengths.append(product)
                product = self.tiled_shape[i]

                # Calculate stride for this tiling dimension using precomputed values
                if self.src_ele_bytes == 0.5:
                    stride = cumulative_strides[i] // 2
                else:
                    stride = cumulative_strides[i] * self.src_ele_bytes

                src_strides.append(stride)
                i += 1

        # Handle final dimension
        self._finalize_stride_config(product, src_lengths, src_strides)

        lengths = [1] * 4
        strides = [0] * 4
        count = 0
        for i in range(len(src_lengths) - 1, -1, -1):
            if not isinstance(src_lengths[i], Expr) and src_lengths[i] == 1 and i != len(src_lengths) - 1:
                continue
            else:
                lengths[count] = src_lengths[i]
                strides[count] = src_strides[i]
                count += 1

        # Linear access optimization: when outer loop dimensions are all 1,
        # use linear DMA instead of complex 4D stride configuration
        if not self.last_check(lengths):
            return None

        # Apply DMA_UNITS division to strides
        strides = [s // L2.DMA_UNITS for s in strides]
        return [lengths, strides]

    def _compute_inner_strides_safe(self, i, exclude_core_axis=False):
        """
        Compute inner strides for dimension i

        Args:
            i: current dimension index
            exclude_core_axis: whether to exclude core axis from calculation

        Returns:
            tuple: (inner_strides, inner_static_strides)
        """
        inner_strides = 1
        inner_static_strides = 1

        start_index = self.l2_tensor.get_remap_index_mapping()[i] + 1
        for j in range(start_index, len(self.l2_hint_shape)):
            reverse_idx = self.l2_tensor.get_reverse_remap_mapping()[j]

            # Skip core axis if requested
            if exclude_core_axis and hasattr(self.l2_tensor, 'core_map') and self.l2_tensor.core_map is not None:
                if reverse_idx == self.l2_tensor.core_map.axis and (self.l2_tensor.core_map.parallel_unit_num > 1):
                    continue

            inner_static_strides *= self.l2_hint_shape[reverse_idx]
            inner_strides *= self.l2_tensor.shape[reverse_idx]

        # Apply element bytes
        inner_strides *= self.l2_tensor.ele_bytes
        inner_static_strides *= self.l2_tensor.ele_bytes

        return inner_strides, inner_static_strides

    def _update_static_product_safe(self, static_product, dim_size, hint_value):
        """
        Update static_product based on dimension type
        
        Args:
            static_product: current static product value
            dim_size: dimension size (may be Expr)
            hint_value: hint value for this dimension
            
        Returns:
            updated static_product
        """
        if isinstance(dim_size, Expr):
            return static_product * hint_value
        else:
            return static_product * dim_size

    def _can_merge_dimensions(self, i, j):
        """
        Check if dimensions i and j can be merged
        Conditions:
        1. i and j are adjacent in original order (j = i + 1)
        2. They are also adjacent after permutation
        3. Neither is a special core axis that needs special handling
        """
        if j != i + 1:
            return False

        # Check if there's a special core axis that needs special handling
        if self._is_special_core_axis(i) or self._is_special_core_axis(j):
            return False

        # Get positions after permutation
        perm_i = self.l2_tensor.get_remap_index_mapping()[i]
        perm_j = self.l2_tensor.get_remap_index_mapping()[j]

        # Check if they are also adjacent after permutation
        return (perm_j - perm_i) == 1

    def _is_special_core_axis(self, axis):
        """
        Check if this is a special core axis that needs special handling
        """
        if not self.l2_tensor or not hasattr(self.l2_tensor, 'core_map') or self.l2_tensor.core_map is None:
            return False
        return (axis == self.l2_tensor.core_map.axis and not isinstance(self.l2_tensor.shape[axis], Expr) and
                self.l2_tensor.core_map.parallel_unit_num > 1)

    def _find_mergeable_groups(self):
        """
        Find all mergeable dimension groups, considering core axis limitations
        Returns: [(start_idx, end_idx), ...] list
        """
        groups = []
        i = 0
        while i < len(self.l2_tensor.shape):
            if self._is_special_core_axis(i):
                i += 1
                continue

            start = i
            while i + 1 < len(self.l2_tensor.shape) and self._can_merge_dimensions(i, i + 1):
                i += 1

            if i > start:
                groups.append((start, i))
            i += 1

        return groups

    def generate_l2_strides(self):
        """
        L2 stride generation with dimension merging optimization
        """
        # Find mergeable dimension groups
        mergeable_groups = self._find_mergeable_groups()
        merge_map = {}  # Record which merge group each dimension belongs to
        for group_id, (start, end) in enumerate(mergeable_groups):
            for i in range(start, end + 1):
                merge_map[i] = (group_id, start, end)

        l2_lengths = []
        l2_static_lengths = []
        l2_strides = []
        l2_static_strides = []
        product = 1
        static_product = 1
        accumulated_start_idx = None  # Track first dimension in accumulated product

        i = 0
        while i < len(self.l2_tensor.shape):
            dim_size = self.l2_tensor.shape[i]

            # Handle special core axis
            if self._is_special_core_axis(i):
                if i != 0:
                    if isinstance(product, Expr) or static_product > 1:
                        l2_lengths.append(product)
                        l2_static_lengths.append(static_product)
                        stride_idx = accumulated_start_idx if accumulated_start_idx is not None else i
                        inner_strides, inner_static_strides = self._compute_inner_strides_safe(stride_idx)
                        l2_strides.append(inner_strides)
                        l2_static_strides.append(inner_static_strides)

                l2_lengths.append(self.l2_tensor.core_map.parallel_unit_num)
                l2_static_lengths.append(self.l2_tensor.core_map.parallel_unit_num)
                l2_strides.append(L2.L2_SIZE)
                l2_static_strides.append(L2.L2_SIZE)
                product = 1
                static_product = 1
                accumulated_start_idx = None
                i += 1
                continue

            # Check if in merge group
            if i in merge_map:
                group_id, start, end = merge_map[i]
                if i == start:  # Handle entire merge group
                    # Check if merge group needs transpose
                    if self.need_transpose(start):
                        # Output previously accumulated values
                        if static_product != 1 or isinstance(product, Expr):
                            l2_lengths.append(product)
                            l2_static_lengths.append(static_product)
                            stride_idx = accumulated_start_idx if accumulated_start_idx is not None else start
                            inner_strides, inner_static_strides = self._compute_inner_strides_safe(stride_idx)
                            l2_strides.append(inner_strides)
                            l2_static_strides.append(inner_static_strides)

                        # Calculate total size of merge group
                        merged_size = 1
                        merged_static_size = 1
                        for j in range(start, end + 1):
                            merged_size *= self.l2_tensor.shape[j]
                            merged_static_size *= self.l2_hint_shape[j]

                        l2_lengths.append(merged_size)
                        l2_static_lengths.append(merged_static_size)

                        # Calculate stride for merge group (based on first dimension)
                        inner_strides, inner_static_strides = self._compute_inner_strides_safe(end, exclude_core_axis=True)

                        l2_strides.append(inner_strides)
                        l2_static_strides.append(inner_static_strides)

                        product = 1
                        static_product = 1
                        accumulated_start_idx = None
                    else:
                        # No transpose needed, accumulate to product
                        for j in range(start, end + 1):
                            product *= self.l2_tensor.shape[j]
                            static_product = self._update_static_product_safe(static_product, self.l2_tensor.shape[j], self.l2_hint_shape[j])

                    i = end + 1
                    continue
                elif i < end:
                    # Inside merge group but not start position, skip
                    i += 1
                    continue

            # Original single dimension processing logic
            if not self.need_transpose(i):
                if accumulated_start_idx is None:
                    accumulated_start_idx = i  # Mark start of accumulation
                product *= dim_size
                static_product = self._update_static_product_safe(static_product, dim_size, self.l2_hint_shape[i])
            else:
                if static_product != 1 or isinstance(product, Expr):
                    l2_lengths.append(product)
                    l2_static_lengths.append(static_product)
                    # Use the index of first accumulated dimension, not current i
                    stride_idx = accumulated_start_idx if accumulated_start_idx is not None else i
                    inner_strides, inner_static_strides = self._compute_inner_strides_safe(stride_idx)
                    l2_strides.append(inner_strides)
                    l2_static_strides.append(inner_static_strides)

                l2_lengths.append(self.l2_tensor.shape[i])
                l2_static_lengths.append(self.l2_hint_shape[i])
                inner_strides, inner_static_strides = self._compute_inner_strides_safe(i, exclude_core_axis=True)
                l2_static_strides.append(inner_static_strides)
                l2_strides.append(inner_strides)

                product = 1
                static_product = 1
                accumulated_start_idx = None  # Reset after flushing accumulated product

            i += 1

        last_dim = len(self.l2_tensor.shape) - 1
        if self.need_transpose(last_dim):
            constraints = []

            # Add all l2_static_strides constraints
            for stride in l2_static_strides:
                if stride > 1:
                    constraints.append(stride)

        else:
            product = product * self.l2_tensor.ele_bytes
            static_product *= self.l2_tensor.ele_bytes
            l2_lengths.append(product)

            assert len(l2_lengths) <= 4, "complex situation"

            constraints = []

            #tmp_len0
            constraints.append(static_product)

            # Add all l2_static_strides constraints
            for stride in l2_static_strides:
                if stride > 1:
                    constraints.append(stride)


            l2_lengths[-1] = l2_lengths[-1] // L2.DMA_UNITS
            l2_strides.append(L2.DMA_UNITS)

        #if not 4-D
        l2_lengths.reverse()
        l2_strides.reverse()

        for k in range(4 - len(l2_lengths)):
            l2_lengths.append(1)
            l2_strides.append(0)

        # Linear access optimization: when outer loop dimensions are all 1,
        # use linear DMA instead of complex 4D stride configuration
        # Reuses the same logic as TCM side for consistency
        if not self.last_check(l2_lengths):
            return None

        # Apply DMA_UNITS division to strides
        l2_strides = [s // L2.DMA_UNITS for s in l2_strides]
        return [l2_lengths, l2_strides]

    def need_transpose(self, index):
        if index == self.l2_tensor.get_remap_index_mapping()[index]:
            return False
        else:
            return True

    def last_check(self, lengths):
        """
        Check if stride configuration should use linear access optimization.
        
        When the three outer loop dimensions (lengths[1], lengths[2], lengths[3]) 
        are all static value 1, the 4D nested loop simplifies to a 1D linear access.
        In this case, returning False triggers the None return optimization.
        
        Args:
            lengths: 4-element list [len0, len1, len2, len3] representing loop dimensions
            
        Returns:
            False: Triggers linear access optimization (None return)
            True: Requires complex stride configuration
        """
        if not isinstance(lengths[3], Expr) and lengths[3] == 1:
            if not isinstance(lengths[2], Expr) and lengths[2] == 1:
                if not isinstance(lengths[1], Expr) and lengths[1] == 1:
                    # All outer dimensions are 1 -> linear access is optimal
                    return False
        return True

    def _get_static_value_with_hint(self, value, actual_dim_index):
        """Simplified using Symbol - just return the hint value"""
        return self.symbols[actual_dim_index].hint

    def _precompute_cumulative_strides(self, tiling_axes):
        """Updated to use symbols"""
        shape_len = len(self.tcm_tensor.shape)
        cumulative_strides = [1] * (shape_len + 1)
        cumulative_static_strides = [1] * (shape_len + 1)

        # Build cumulative products from right to left
        for i in range(shape_len - 1, -1, -1):
            symbol = self.symbols[i]
            cumulative_strides[i] = cumulative_strides[i + 1] * symbol.original

            # Use symbol.hint for static calculations
            cumulative_static_strides[i] = cumulative_static_strides[i + 1] * symbol.hint

        return cumulative_strides, cumulative_static_strides

    def _finalize_stride_config(self, product, src_lengths, src_strides):
        """Finalize the stride configuration with last dimension"""
        if self.src_ele_bytes == 0.5:
            last_lengths = product // 2
        else:
            last_lengths = product * self.src_ele_bytes

        src_strides.append(L2.DMA_UNITS)
        src_lengths.append(last_lengths // L2.DMA_UNITS)

    def _extract_tiling_axes(self, remap_analysis):
        """Extract tiling axes from remap analysis

        Tiling occurs when a character changes case from original to target.
        We need to track each character individually, not compare by position.

        Example: "abcde->Dabce"
        - 'a' (pos 0) -> 'a' (pos 1): no case change -> not tiling
        - 'b' (pos 1) -> 'b' (pos 2): no case change -> not tiling
        - 'c' (pos 2) -> 'c' (pos 3): no case change -> not tiling
        - 'd' (pos 3) -> 'D' (pos 0): case change! -> IS tiling, axis=3
        - 'e' (pos 4) -> 'e' (pos 4): no case change -> not tiling
        """
        tiling_axes = []
        original = remap_analysis.original
        target = remap_analysis.target

        # Track each original character to find its appearance in target
        for orig_idx, orig_char in enumerate(original):
            # Find this character in target (case-insensitive search)
            target_char = None
            for target_char_candidate in target:
                if orig_char.lower() == target_char_candidate.lower():
                    target_char = target_char_candidate
                    break

            # Check if case changed
            if target_char is not None:
                if (orig_char.isupper() and target_char.islower()) or \
                   (orig_char.islower() and target_char.isupper()):
                    tiling_axes.append(orig_idx)

        return tuple(tiling_axes)

    def _extract_permute_axes(self, remap_analysis):
        """Extract permute axes from remap analysis"""
        permute_axes = []
        original = remap_analysis.original
        target = remap_analysis.target

        # Create mapping from original to target positions
        for i, orig_char in enumerate(original):
            # Find where this character appears in target (ignoring case)
            target_pos = -1
            for j, target_char in enumerate(target):
                if orig_char.lower() == target_char.lower():
                    target_pos = j
                    break

            # If character moved to a different position, it's a permute axis
            if target_pos != -1 and target_pos != i:
                permute_axes.append(i)

        return tuple(permute_axes)

    def _generate_src_strides(self):
        """
        Generate strides for source端 remap

        Core logic:
        - Traversal order: target order (right side of remap arrow)
        - Stride calculation: based on source layout (left side of remap arrow)
        - Supports both PURE_PERMUTE and PURE_TILING patterns
        - Dimension merging: from left to right
        """
        # Check for identity pattern
        if self.src_tensor.remap_fn is None:
            return None

        # Parse remap pattern
        analyzer = RemapPatternAnalyzer()
        remap_analysis = analyzer.analyze(self.src_tensor.remap_fn)

        # Handle identity case
        if remap_analysis.pattern == RemapPattern.IDENTITY:
            return None

        # Handle PURE_TILING pattern (TCM case)
        if remap_analysis.pattern == RemapPattern.PURE_TILING and self.src_tensor.loc == BufferType.TCM:
            # Use existing TCM logic for tiling
            return self.generate_tcm_strides()

        # Handle PURE_PERMUTE and PERMUTE_TILING patterns
        # Extract permutation (supports both PURE_PERMUTE and PERMUTE_TILING)
        permutation = self._extract_permutation_from_remap(self.src_tensor.remap_fn)

        # Create reverse mapping: target_idx -> original_idx
        reverse_mapping = {target_idx: orig_idx for target_idx, orig_idx in enumerate(permutation) if orig_idx >= 0}

        # Precompute cumulative strides in source layout (both dynamic and static)
        src_cumulative_strides, static_src_cumulative_strides = self._precompute_src_cumulative_strides()
    
        # Traverse in target order
        target_order = [reverse_mapping[i] for i in range(len(self.src_tensor.shape))]

        # Identify contiguous blocks (from left to right in target order)
        tiling_axes = self._extract_tiling_axes(remap_analysis)
        blocks = self._identify_src_contiguous_blocks(target_order, tiling_axes)

        # Generate strides and lengths for each block
        lengths = []
        strides = []
        for block in blocks:
            # Calculate total size of this block
            block_size = 1
            for orig_dim_idx in block:
                block_size *= self.src_tensor.shape[orig_dim_idx]

            # Calculate stride for this block
            # Use LAST dimension's stride (innermost in the block)
            last_dim = block[-1]
            block_stride = src_cumulative_strides[last_dim] * self.src_ele_bytes  # Dynamic stride

            lengths.append(block_size)
            strides.append(block_stride)

        # Apply innermost block optimization
        if self._is_innermost_contiguous(blocks[-1]) if blocks else False:
            # Use dynamic calculation for final length (preserves Variable Exprs)
            dynamic_total_bytes = lengths[-1] * self.src_ele_bytes
            lengths[-1] = dynamic_total_bytes // L2.DMA_UNITS
            strides[-1] = L2.DMA_UNITS

        # Map to 4D format (from left to right, then reverse)
        return self._format_to_4d(lengths, strides)

    def _precompute_src_cumulative_strides(self):
        """
        Precompute cumulative strides in source layout

        Returns two sets of cumulative_strides:
        1. Dynamic: uses original shape values (may contain Variable/Expr)
        2. Static: uses hint values for compile-time analysis

        cumulative_strides[i] = product of all dimensions to the right of i
        """
        shape_len = len(self.src_tensor.shape)
        cumulative_strides = [1] * shape_len  # Dynamic version
        static_cumulative_strides = [1] * shape_len  # Static version

        for i in range(shape_len - 1, -1, -1):
            if i == shape_len - 1:
                cumulative_strides[i] = 1
                static_cumulative_strides[i] = 1
            else:
                # Dynamic: use original shape value (may be Variable)
                cumulative_strides[i] = cumulative_strides[i + 1] * self.src_tensor.shape[i + 1]
                # Static: use hint for compile-time calculations
                static_cumulative_strides[i] = static_cumulative_strides[i + 1] * self.symbols[i + 1].hint

        return cumulative_strides, static_cumulative_strides

    def _identify_src_contiguous_blocks(self, target_order, tiling_axes):
        """
        Identify contiguous blocks from left to right in target order

        A block is contiguous if:
        1. Dimensions are consecutive in original shape
        2. Dimensions are consecutive in target shape
        3. Relative order is preserved
        4. No tiling involved
        """

        blocks = []
        current_block = []

        for i, orig_dim_idx in enumerate(target_order):
            # Check if this dimension can be merged with current block
            if not current_block:
                # Start new block
                current_block = [orig_dim_idx]
            elif self._can_merge_src(current_block, orig_dim_idx, target_order, tiling_axes):
                # Merge with current block
                current_block.append(orig_dim_idx)
            else:
                # Save current block and start new one
                blocks.append(current_block)
                current_block = [orig_dim_idx]

        # Don't forget the last block
        if current_block:
            blocks.append(current_block)

        return blocks

    def _can_merge_src(self, current_block, new_dim, target_order, tiling_axes):
        """
        Check if new_dim can be merged with current_block

        Conditions:
        1. new_dim is consecutive in original shape (new_dim = last + 1)
        2. new_dim is consecutive in target order
        3. No tiling on new_dim
        """
        if not current_block:
            return True

        last_dim = current_block[-1]

        # Check if consecutive in original shape
        if new_dim != last_dim + 1:
            return False

        # Check if new_dim has tiling
        if new_dim in tiling_axes:
            return False

        # Check if consecutive in target order
        last_target_pos = target_order.index(last_dim)
        new_target_pos = target_order.index(new_dim)
        if new_target_pos != last_target_pos + 1:
            return False

        return True

    def _is_innermost_contiguous(self, block):
        """Check if block is innermost and contiguous"""
        # For now, simple check: block extends to rightmost dimension
        if not block:
            return False
        return block[-1] == len(self.src_tensor.shape) - 1

    def _format_to_4d(self, lengths, strides):
        """
        Format lengths and strides to 4D hardware format

        Args:
            lengths: list of length values (left to right)
            strides: list of stride values (left to right)

        Returns:
            [[len0, len1, len2, len3], [str0, str1, str2, str3]] or None
        """
        # Reverse to match hardware convention (innermost first)
        lengths_reversed = list(reversed(lengths))
        strides_reversed = list(reversed(strides))

        # Pad to 4D
        while len(lengths_reversed) < 4:
            lengths_reversed.append(1)
            strides_reversed.append(0)

        # Check for linear optimization
        if not self.last_check(lengths_reversed):
            return None

        # Apply DMA_UNITS division to strides
        strides_reversed = [s // L2.DMA_UNITS for s in strides_reversed]
        return [lengths_reversed, strides_reversed]

    def _generate_dst_strides(self):
        """
        Generate strides for destination端 remap

        Key principle: Permute and Tiling only occur on TCM
        - If dst is TCM with any remap pattern → use TCM stride logic
        - If dst is L2 with remap → use L2 stride logic
        """
        # Check if dst tensor has remap
        if not self.dst_tensor or not hasattr(self.dst_tensor, 'remap_fn') or self.dst_tensor.remap_fn is None:
            result = self.generate_l2_strides()
            return result

        # KEY FIX: Check buffer type (loc) FIRST, not pattern!
        # Permute and Tiling only occur on TCM
        if hasattr(self.dst_tensor, 'loc') and self.dst_tensor.loc == BufferType.TCM:
            # DST is TCM: use TCM stride logic for any remap (PURE_TILING, PURE_PERMUTE, PERMUTE_TILING, even IDENTITY)
            result = self.generate_tcm_strides(mode=Mode.DST)
            return result

        # DST is L2 or other: analyze pattern and use L2 stride logic
        analyzer = RemapPatternAnalyzer()
        remap_analysis = analyzer.analyze(self.dst_tensor.remap_fn)

        # Skip IDENTITY pattern for L2
        if remap_analysis.pattern == RemapPattern.IDENTITY and self.dst_tensor.loc == BufferType.L2:
            result = self.generate_l2_strides()
            return result

        # L2 with non-IDENTITY remap: use L2 stride logic
        result = self.generate_l2_strides()
        return result

    def _generate_tcm_strides_unified(self, remap_analysis, mode):
        """Unified algorithm for all TCM remap patterns

        Handles: PURE_TILING, PURE_PERMUTE, PERMUTE_TILING
        Supports: TCM as SRC or DST

        Algorithm:
        1. Determine traversal order based on mode (SRC/DST)
        2. Select shape (tiled or original) based on uppercase/lowercase
        3. Calculate strides from memory layout cumulative_strides
        4. Merge consecutive dimensions into blocks

        Args:
            remap_analysis: RemapPatternAnalysis object
            mode: Mode.SRC or Mode.DST

        Returns:
            [[len0, len1, len2, len3], [str0, str1, str2, str3]] or None
        """
        # Step 1: Determine traversal order and stride calculation shape
        if mode == Mode.SRC:
            # SRC: traverse in target order (right side of arrow)
            # Build traversal order based on remap pattern
            traversal_order = self._get_traversal_order_src(remap_analysis)
            # Lengths based on TCM tensor shape
            length_shape = self.tcm_tensor.shape
        else:  # Mode.DST
            # DST: traverse in original order (left side of arrow)
            traversal_order = self._get_traversal_order_dst(remap_analysis)
            # Lengths based on SRC tensor shape (data source)
            length_shape = self.dst_tensor.shape

        # Step 2: Extract tiling axes
        tiling_axes = self._extract_tiling_axes(remap_analysis)
     
        # Step 3: Precompute cumulative strides for stride calculation
        if mode == Mode.SRC:
            # SRC: Standard row-major strides based on TCM tensor shape
            cumulative_strides, static_cumulative_strides = \
                self._precompute_cumulative_strides_for_shape(self.tcm_tensor.shape, tiling_axes)
        else:  # Mode.DST
            # DST: Compute permuted strides (physical layout mapped to original order)
            cumulative_strides, static_cumulative_strides = \
                self._compute_permuted_strides(self.tcm_tensor)

        # Step 4: Build lengths and strides for each dimension in traversal order
        raw_lengths = []
        raw_strides = []
        static_lengths = []

        for orig_dim_idx in traversal_order:
            # Select length based on mode and tiling
            if mode == Mode.DST:
                # DST mode: Always use tiled_shape for all dimensions
                # tiled_shape represents the actual size of current tile
                length = self.tiled_shape[orig_dim_idx]
                static_length = self._get_static_value_with_hint(
                    self.tiled_shape[orig_dim_idx], orig_dim_idx)
            elif orig_dim_idx in tiling_axes:
                # SRC mode with tiling: use tiled_shape
                length = self.tiled_shape[orig_dim_idx]
                static_length = self._get_static_value_with_hint(
                    self.tiled_shape[orig_dim_idx], orig_dim_idx)
            else:
                # SRC mode without tiling: use TCM tensor shape
                length = length_shape[orig_dim_idx]
                static_length = self.symbols[orig_dim_idx].hint

            # Calculate stride from cumulative_strides
            stride = cumulative_strides[orig_dim_idx] * self.src_ele_bytes

            raw_lengths.append(length)
            raw_strides.append(stride)
            static_lengths.append(static_length)

        # Step 5: Merge consecutive dimensions into blocks
        blocks = self._identify_contiguous_blocks(
            traversal_order, tiling_axes, static_cumulative_strides, static_lengths, mode)

        lengths, strides = self._merge_blocks(
            blocks, raw_lengths, raw_strides, static_lengths, [], traversal_order)

        # Step 6: Apply innermost block optimization for DST mode
        if mode == Mode.DST and blocks:
            # Check if last block can be optimized
            permutation = self._extract_permutation_from_remap(self.tcm_tensor.remap_fn)
            if self._is_innermost_optimizable_dst(blocks[-1], permutation, static_lengths, traversal_order):
                # Use raw_lengths for dynamic shape preservation
                block_dynamic_elements = 1
                for logical_idx in blocks[-1]:
                    pos = traversal_order.index(logical_idx)
                    block_dynamic_elements *= raw_lengths[pos]

                # Convert to bytes and divide by DMA_UNITS
                block_dynamic_bytes = block_dynamic_elements * self.src_ele_bytes
                lengths[-1] = block_dynamic_bytes // L2.DMA_UNITS
                strides[-1] = L2.DMA_UNITS

        # Step 7: Format to 4D
        return self._format_to_4d(lengths, strides)

    def _compute_target_shape(self, tensor):
        """Compute logical shape (original order) from physical tensor for DST stride calculation

        For DST mode with remap:
        - tensor.shape is physical layout (after permute)
        - We need logical layout (original order) for stride calculation

        Args:
            tensor: SHTensor with remap_fn

        Returns:
            tuple: logical shape in original dimension order
        """
        if not tensor.remap_fn:
            return tensor.shape

        reverse_mapping = tensor.get_reverse_remap_mapping()

        # reverse_mapping: target_idx -> orig_idx
        # We need to invert it: orig_idx -> target_idx
        forward_mapping = {orig_idx: target_idx for target_idx, orig_idx in reverse_mapping.items()}

        # Build logical shape in original dimension order
        logical_shape = [None] * len(tensor.shape)
        for orig_idx in range(len(tensor.shape)):
            target_idx = forward_mapping[orig_idx]
            logical_shape[orig_idx] = tensor.shape[target_idx]

        return tuple(logical_shape)

    def _precompute_cumulative_strides_for_shape(self, shape, tiling_axes):
        """Generalized cumulative strides computation for any shape

        Args:
            shape: tuple of dimension sizes (may contain Expr)
            tiling_axes: tuple of tiling axis indices

        Returns:
            tuple: (cumulative_strides, static_cumulative_strides)
        """
        shape_len = len(shape)
        cumulative_strides = [1] * (shape_len + 1)
        static_cumulative_strides = [1] * (shape_len + 1)

        for i in range(shape_len - 1, -1, -1):
            # Dynamic version
            cumulative_strides[i] = cumulative_strides[i + 1] * shape[i]

            # Static version: use hint for dynamic dimensions
            if isinstance(shape[i], Expr):
                # Get hint from symbols
                static_cumulative_strides[i] = \
                    static_cumulative_strides[i + 1] * self.symbols[i].hint
            else:
                static_cumulative_strides[i] = \
                    static_cumulative_strides[i + 1] * shape[i]

        return cumulative_strides, static_cumulative_strides

    def _extract_permutation_from_remap(self, remap_fn):
        """Extract permutation from remap function (supports both PURE_PERMUTE and PERMUTE_TILING)

        For PERMUTE_TILING like "abcde->Dabce":
        - Normalize case: "abcde" -> "dabce"
        - Find position mapping: permutation[target_idx] = orig_idx

        Args:
            remap_fn: Remap function string like "abc->bac" or "abcde->Dabce"

        Returns:
            list: permutation where permutation[target_idx] = orig_idx
        """
        analyzer = RemapPatternAnalyzer()
        analysis = analyzer.analyze(remap_fn)

        # For PURE_PERMUTE, permutation is directly available
        if analysis.permutation is not None:
            return analysis.permutation

        # For PERMUTE_TILING, need to extract permutation by normalizing case
        original = analysis.original
        target = analysis.target

        # Normalize to lowercase
        original_normalized = original.lower()
        target_normalized = target.lower()

        # Build position mapping for original
        from collections import defaultdict
        orig_positions = defaultdict(list)
        for i, char in enumerate(original_normalized):
            orig_positions[char].append(i)

        # Build permutation: permutation[target_idx] = orig_idx
        permutation = []
        char_usage = defaultdict(int)

        for target_idx, target_char in enumerate(target_normalized):
            usage_count = char_usage[target_char]
            if target_char in orig_positions and usage_count < len(orig_positions[target_char]):
                orig_idx = orig_positions[target_char][usage_count]
                permutation.append(orig_idx)
                char_usage[target_char] += 1
            else:
                # This shouldn't happen for valid remap
                permutation.append(-1)

        return permutation

    def _compute_permuted_strides(self, tensor):
        """Compute strides for original dimensions when writing to permuted physical layout

        For DST mode with remap:
        - tensor.shape is LOGICAL shape (before permute), e.g., (a, b, c) = (3, M, 16)
        - tensor.remap_fn describes permute to physical layout, e.g., "abc->Bac"
        - Physical shape is derived from logical shape + permutation: (M, 3, 16)
        - We compute row-major strides in physical layout, then map back to logical order

        Args:
            tensor: SHTensor with remap_fn and logical shape

        Returns:
            tuple: (cumulative_strides, static_cumulative_strides) in original dimension order
        """
        if not tensor.remap_fn:
            # No permute, use standard row-major strides
            return self._precompute_cumulative_strides_for_shape(tensor.shape, ())

        # CRITICAL: Extract permutation for correct symbol index mapping
        # permutation[target_idx] = orig_idx (physical index -> logical index)
        permutation = self._extract_permutation_from_remap(tensor.remap_fn)

        # Step 1: Derive physical shape from logical shape + permutation
        # logical shape: tensor.shape (e.g., (3, M, 16) for "abc")
        # permutation: [1, 0, 2] for "abc->Bac"
        # physical shape: [shape[1], shape[0], shape[2]] = (M, 3, 16)
        logical_shape = tensor.shape
        ndim = len(logical_shape)
        physical_shape = [logical_shape[orig_idx] for orig_idx in permutation]

        physical_strides = [1] * (ndim + 1)
        static_physical_strides = [1] * (ndim + 1)

        # Set innermost dimension stride = 1
        physical_strides[ndim - 1] = 1
        static_physical_strides[ndim - 1] = 1

        # Compute strides from second-innermost to outermost: stride[i] = stride[i+1] * shape[i+1]
        for i in range(ndim - 2, -1, -1):
            physical_strides[i] = physical_strides[i + 1] * physical_shape[i + 1]
            if isinstance(physical_shape[i + 1], Expr):
                # FIX: Map physical index to original index to get correct symbol hint
                # symbols are indexed by logical (original) dimension order
                # but we're iterating through physical layout, so we need to map indices
                orig_dim_idx = permutation[i + 1]
                static_physical_strides[i] = static_physical_strides[i + 1] * self.symbols[orig_dim_idx].hint
            else:
                static_physical_strides[i] = static_physical_strides[i + 1] * physical_shape[i + 1]

        # Step 2: Map physical strides back to original dimension order
        # (permutation already extracted above, reuse it)

        # Create reverse mapping: target_idx -> orig_idx
        reverse_mapping = {target_idx: orig_idx for target_idx, orig_idx in enumerate(permutation) if orig_idx >= 0}

        # Create original_strides by mapping: orig_idx -> stride at target position
        original_strides = [None] * (ndim + 1)
        static_original_strides = [None] * (ndim + 1)

        for target_idx, orig_idx in reverse_mapping.items():
            # orig_idx goes to target_idx, so stride for orig_idx = physical_stride at target_idx
            original_strides[orig_idx] = physical_strides[target_idx]
            static_original_strides[orig_idx] = static_physical_strides[target_idx]

        # Set the last element (cumulative_strides always has shape_len + 1 elements)
        original_strides[ndim] = 1
        static_original_strides[ndim] = 1

        return original_strides, static_original_strides

    def _can_merge_dst_dimension(self, current_block, new_dim, tiling_axes, permutation):
        """
        Check if new_dim can merge with current_block in DST mode

        Three conditions (confirmed with user):
        1. new_dim is consecutive in traversal order (new_dim = last + 1 in logical order)
        2. new_dim is consecutive in target layout (physical positions are consecutive)
        3. Neither last_dim nor new_dim is a tiling dimension

        Args:
            current_block: list of dimension indices already in current block
            new_dim: dimension index to potentially add
            tiling_axes: tuple of tiling axis indices
            permutation: permutation array (phys[i] = logical[permutation[i]])

        Returns:
            bool: True if new_dim can be merged into current_block
        """
        if not current_block:
            return True

        last_dim = current_block[-1]

        # Condition 1: Consecutive in traversal order (logical order)
        if new_dim != last_dim + 1:
            return False

        # Condition 3a: No tiling on last dimension
        if last_dim in tiling_axes:
            return False

        # Condition 3b: No tiling on new dimension
        if new_dim in tiling_axes:
            return False

        # Condition 2: Consecutive in physical layout (target)
        # Get forward mapping: logical_idx -> physical_idx
        forward_mapping = {orig_idx: target_idx for target_idx, orig_idx in enumerate(permutation)}

        last_phys_pos = forward_mapping[last_dim]
        new_phys_pos = forward_mapping[new_dim]

        if new_phys_pos != last_phys_pos + 1:
            return False

        return True

    def _is_innermost_optimizable_dst(self, block, permutation, static_lengths, traversal_order):
        """Check if innermost contiguous block can be optimized by absorbing into granularity

        Four conditions must all be satisfied:
        1. No permutation: logical[i] -> physical[i] for all i in block
        2. Block at physical rightmost: block occupies positions [ndim-len(block), ndim)
        3. Physically contiguous: guaranteed by conditions 1+2
        4. Block bytes divisible by some granularity

        Args:
            block: list of logical dimension indices in the last contiguous block
            permutation: permutation array from _extract_permutation_from_remap
            static_lengths: list of static dimension lengths
            traversal_order: dimension traversal order

        Returns:
            bool: True if optimization can be applied
        """
        if not block:
            return False

        # Build forward mapping: logical_idx -> physical_idx
        forward_mapping = {orig_idx: target_idx
                          for target_idx, orig_idx in enumerate(permutation)}

        # Condition 1: No permutation
        # Each dimension must map to itself: logical[i] -> physical[i]
        for logical_idx in block:
            if logical_idx != forward_mapping[logical_idx]:
                return False  # Permutation detected, cannot optimize

        # Condition 2: Block at physical rightmost positions
        # For a block of length N in an ndim-dimensional space,
        # it should occupy physical positions [ndim-N, ndim-N+1, ..., ndim-1]
        ndim = len(permutation)
        physical_positions = sorted([forward_mapping[idx] for idx in block])
        expected_rightmost = list(range(ndim - len(block), ndim))

        if physical_positions != expected_rightmost:
            return False  # Block not at rightmost, cannot optimize

        # Condition 4: Block total bytes divisible by some granularity
        block_static_bytes = 1
        for logical_idx in block:
            pos = traversal_order.index(logical_idx)
            block_static_bytes *= static_lengths[pos]
        block_static_bytes *= self.src_ele_bytes

        return False  # No valid granularity found

    def _identify_contiguous_blocks(self, traversal_order, tiling_axes,
                                    static_cumulative_strides, static_lengths, mode=None):
        """Identify blocks of consecutive dimensions that can be merged

        Args:
            traversal_order: list of dimension indices in traversal order
            tiling_axes: tuple of tiling axis indices
            static_cumulative_strides: list of static cumulative strides
            static_lengths: list of static lengths
            mode: Mode.SRC or Mode.DST (optional, if None uses stride-based logic)

        Returns:
            list: list of blocks, each block is a list of dimension indices
        """
        if not traversal_order:
            return []

        blocks = []
        current_block = [traversal_order[0]]

        # Extract permutation once if in DST mode
        permutation = None
        if mode == Mode.DST:
            permutation = self._extract_permutation_from_remap(self.tcm_tensor.remap_fn)

        for i in range(1, len(traversal_order)):
            curr_dim = traversal_order[i]

            # Mode-specific merge check
            if mode == Mode.DST:
                can_merge = self._can_merge_dst_dimension(
                    current_block, curr_dim, tiling_axes, permutation)
            else:
                # Use existing stride-based logic (for SRC or backward compatibility)
                prev_dim = traversal_order[i - 1]
                prev_dim_size = static_lengths[traversal_order.index(prev_dim)]
                expected_stride = static_cumulative_strides[prev_dim] // prev_dim_size
                can_merge = (static_cumulative_strides[curr_dim] == expected_stride)

            if can_merge:
                current_block.append(curr_dim)
            else:
                blocks.append(current_block)
                current_block = [curr_dim]

        blocks.append(current_block)
        return blocks

    def _merge_blocks(self, blocks, raw_lengths, raw_strides,
                      static_lengths, static_strides, traversal_order):
        """Merge consecutive dimensions within each block

        Args:
            blocks: list of blocks, each block is a list of dimension indices
            raw_lengths: list of raw lengths (in traversal order)
            raw_strides: list of raw strides (in traversal order)
            static_lengths: list of static lengths (in traversal order)
            static_strides: list of static strides (in traversal order)
            traversal_order: list of dimension indices in traversal order

        Returns:
            tuple: (merged_lengths, merged_strides)
        """
        merged_lengths = []
        merged_strides = []

        for block in blocks:
            # FIX: Use raw_lengths (dynamic) to preserve Variable Exprs
            block_length = 1
            for dim_idx in block:
                # Find position of this dimension in traversal order
                pos = traversal_order.index(dim_idx)
                block_length *= raw_lengths[pos] if pos < len(raw_lengths) else 1

            # FIX: Use raw_strides (dynamic) to preserve Variable Exprs
            last_dim_idx = block[-1]
            last_dim_pos = traversal_order.index(last_dim_idx)
            if last_dim_pos < len(raw_strides):
                block_stride = raw_strides[last_dim_pos]
            else:
                block_stride = 0

            merged_lengths.append(block_length)
            merged_strides.append(block_stride)

        return merged_lengths, merged_strides

    def _get_traversal_order_src(self, remap_analysis):
        """Get traversal order for SRC mode (target order)

        For different patterns:
        - PURE_TILING (e.g., "aBc->aBc"): Identity mapping [0, 1, 2]
        - PURE_PERMUTE (e.g., "abc->bac"): Extract from permutation [1, 0, 2]
        - PERMUTE_TILING (e.g., "aBc->Bac"): Extract from permutation (ignore case)

        Args:
            remap_analysis: RemapPatternAnalysis object

        Returns:
            list: traversal order (target positions mapped to original indices)
        """
        pattern = remap_analysis.pattern

        if pattern == RemapPattern.PURE_TILING or pattern == RemapPattern.IDENTITY:
            # No permute, use identity mapping
            return list(range(len(self.tcm_tensor.shape)))

        elif pattern == RemapPattern.PURE_PERMUTE or pattern == RemapPattern.PERMUTE_TILING:
            # Extract permutation (permutation is target_pos -> orig_pos)
            permutation = remap_analysis.permutation
            if not permutation:
                # Fallback to identity
                return list(range(len(self.tcm_tensor.shape)))
            return list(permutation)

        else:
            # Unknown pattern, fallback to identity
            return list(range(len(self.tcm_tensor.shape)))

    def _get_traversal_order_dst(self, remap_analysis):
        """Get traversal order for DST mode (original order)

        DST always traverses in original order, so return identity mapping.

        Args:
            remap_analysis: RemapPatternAnalysis object

        Returns:
            list: identity mapping [0, 1, 2, ...]
        """
        return list(range(len(self.tcm_tensor.shape)))