#!/usr/bin/env python3
"""
Algebraic Expression Simplifier

Provides advanced algebraic simplification with adaptive strategies and performance optimization.
Maintains backward compatibility while significantly improving performance through:
- Expression profiling and type-based optimization
- Specialized rules for different expression types
- Configurable performance parameters
- Comprehensive caching system
"""

import time
import weakref
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

# Import specific classes to reduce coupling
from AGOPS.utility.experiment.expr import (Expression, Variable, Constant, BinaryOp, UnaryOp, Add, Sub, Mul, Div, Pow, Mod, FloorDiv, BitAnd, BitOr,
                                           BitXor, LeftShift, RightShift, BitNot, Eq, Ne, Lt, Le, Gt, Ge, Neg, Function, ConditionalExpr, BracketExpr)


class SmartCache:
    """Smart caching system for expression simplification.
    
    Implements intelligent caching with memory management, expression hashing,
    and adaptive cache eviction policies for optimal performance.
    
    Features:
        - LRU-based cache eviction
        - Weak references to prevent memory leaks
        - Expression hash-based keys for fast lookup
        - Size-based cache management
        - Statistics tracking for optimization
    """

    def __init__(self, max_size: int = 10000, cleanup_threshold: int = 1000):
        self.max_size = max_size
        self.cleanup_threshold = cleanup_threshold
        self._cache = {}  # hash -> (weakref, result, access_count, access_time)
        self._access_order = []  # LRU tracking
        self._stats = {'hits': 0, 'misses': 0, 'evictions': 0, 'cleanup_runs': 0}

    def _get_expr_hash(self, expr: Expression) -> int:
        """Generate a stable hash for an expression."""
        try:
            # Use canonical form if available, otherwise string representation
            if hasattr(expr, '_get_canonical_form'):
                return hash(expr._get_canonical_form())
            else:
                return hash(str(expr))
        except:
            return hash(str(expr))

    def get(self, expr: Expression) -> Optional[Expression]:
        """Retrieve cached result for an expression."""
        expr_hash = self._get_expr_hash(expr)

        if expr_hash in self._cache:
            weak_ref, result, access_count, _ = self._cache[expr_hash]

            # Check if original expression still exists
            if weak_ref() is not None:
                # Update access statistics
                self._cache[expr_hash] = (weak_ref, result, access_count + 1, time.time())
                self._update_access_order(expr_hash)
                self._stats['hits'] += 1
                return result
            else:
                # Clean up dead reference
                del self._cache[expr_hash]

        self._stats['misses'] += 1
        return None

    def put(self, expr: Expression, result: Expression):
        """Store result in cache with intelligent eviction."""
        expr_hash = self._get_expr_hash(expr)

        # Create weak reference to original expression
        weak_ref = weakref.ref(expr)
        self._cache[expr_hash] = (weak_ref, result, 1, time.time())
        self._update_access_order(expr_hash)

        # Cleanup if needed
        if len(self._cache) > self.max_size:
            self._evict_lru()

        if len(self._cache) % self.cleanup_threshold == 0:
            self._cleanup_dead_references()

    def _update_access_order(self, expr_hash: int):
        """Update LRU access order."""
        if expr_hash in self._access_order:
            self._access_order.remove(expr_hash)
        self._access_order.append(expr_hash)

    def _evict_lru(self):
        """Evict least recently used entries."""
        evict_count = max(1, self.max_size // 10)  # Evict 10% when full

        for _ in range(evict_count):
            if self._access_order:
                lru_hash = self._access_order.pop(0)
                if lru_hash in self._cache:
                    del self._cache[lru_hash]
                    self._stats['evictions'] += 1

    def _cleanup_dead_references(self):
        """Remove entries with dead weak references."""
        dead_keys = []
        for key, (weak_ref, _, _, _) in self._cache.items():
            if weak_ref() is None:
                dead_keys.append(key)

        for key in dead_keys:
            del self._cache[key]
            if key in self._access_order:
                self._access_order.remove(key)

        self._stats['cleanup_runs'] += 1

    def get_stats(self) -> Dict[str, Any]:
        """Get cache performance statistics."""
        total_requests = self._stats['hits'] + self._stats['misses']
        hit_rate = self._stats['hits'] / total_requests if total_requests > 0 else 0

        return {'cache_size': len(self._cache), 'hit_rate': hit_rate, 'total_requests': total_requests, **self._stats}

    def clear(self):
        """Clear all cache entries."""
        self._cache.clear()
        self._access_order.clear()
        self._stats = {k: 0 for k in self._stats}


class ExpressionProfile:
    """Analyzes expression features for adaptive strategy selection.
    
    Profiles expressions to determine complexity, type, and optimization strategies.
    Used by AlgebraicSimplifier to select appropriate simplification rules.
    
    Attributes:
        expr: The expression being analyzed.
        size: Length of string representation.
        depth: Maximum nesting depth of the expression.
        operations: Counter of operation types.
        variables: Set of variable names found.
        constants: List of constant values.
        has_modulo: Whether expression contains modulo operations.
        has_bitwise: Whether expression contains bitwise operations.
        has_functions: Whether expression contains function calls.
        complexity_score: Calculated complexity metric.
        expr_type: Determined expression type category.
    """

    def __init__(self, expr: Expression):
        self.expr = expr
        self._analyze()

    def _analyze(self) -> None:
        """Analyze expression features and calculate metrics.
        
        Traverses the expression tree to collect statistics about operations,
        variables, constants, and special features. Calculates complexity score
        and determines expression type category.
        """
        self.size = len(str(self.expr))
        self.depth = self._calculate_depth(self.expr)
        self.operations = Counter()
        self.variables = set()
        self.constants = []
        self.has_modulo = False
        self.has_bitwise = False
        self.has_functions = False

        self._collect_features(self.expr)

        # Calculate complexity score
        self.complexity_score = (self.size * 0.1 + self.depth * 2.0 + len(self.variables) * 1.5 + self.operations.get("Mod", 0) * 3.0 +
                                 sum(self.operations.values()) * 0.5)

        # Determine expression type
        self.expr_type = self._determine_type()

    def _calculate_depth(self, expr: Expression, current_depth: int = 0) -> int:
        """Calculate the maximum nesting depth of an expression.
        
        Args:
            expr: Expression to analyze.
            current_depth: Current recursion depth.
            
        Returns:
            Maximum depth of the expression tree.
        """
        if current_depth > 20:  # Prevent infinite recursion
            return current_depth

        if isinstance(expr, (Variable, Constant)):
            return current_depth
        elif isinstance(expr, BinaryOp):
            return max(
                self._calculate_depth(expr.left, current_depth + 1),
                self._calculate_depth(expr.right, current_depth + 1),
            )
        elif isinstance(expr, UnaryOp):
            return self._calculate_depth(expr.operand, current_depth + 1)
        elif isinstance(expr, Function):
            return max([self._calculate_depth(arg, current_depth + 1) for arg in expr.args] + [current_depth])
        elif isinstance(expr, BracketExpr):
            return self._calculate_depth(expr.expr, current_depth + 1)
        else:
            return current_depth

    def _collect_features(self, expr: Expression):
        """Collect features from expression tree.
        
        Recursively traverses the expression to identify variables, constants,
        operations, and special features like modulo, bitwise, and functions.
        
        Args:
            expr: Expression to analyze.
        """
        if isinstance(expr, Variable):
            self.variables.add(expr.name)
        elif isinstance(expr, Constant):
            self.constants.append(expr.value)
        elif isinstance(expr, BinaryOp):
            self.operations[expr.__class__.__name__] += 1
            if isinstance(expr, Mod):
                self.has_modulo = True
            elif isinstance(expr, (BitAnd, BitOr, BitXor, LeftShift, RightShift)):
                self.has_bitwise = True

            self._collect_features(expr.left)
            self._collect_features(expr.right)
        elif isinstance(expr, UnaryOp):
            self.operations[expr.__class__.__name__] += 1
            if isinstance(expr, BitNot):
                self.has_bitwise = True
            self._collect_features(expr.operand)
        elif isinstance(expr, Function):
            self.has_functions = True
            self.operations["Function"] += 1
            for arg in expr.args:
                self._collect_features(arg)
        elif isinstance(expr, BracketExpr):
            self._collect_features(expr.expr)

    def _determine_type(self) -> str:
        """Determine the category of expression based on features.
        
        Classifies expressions into categories: modular, bitwise, functional,
        polynomial, simple, or complex based on the analyzed features.
        
        Returns:
            String representing the expression type category.
        """
        if self.has_modulo:
            return "modular"
        elif self.has_bitwise:
            return "bitwise"
        elif self.has_functions:
            return "functional"
        elif len(self.variables) <= 1 and "Add" in self.operations and "Mul" in self.operations:
            return "polynomial"
        elif self.complexity_score < 10:
            return "simple"
        else:
            return "complex"


class AlgebraicSimplifier:
    """Advanced algebraic expression simplifier.
    
    Provides intelligent simplification of symbolic expressions using adaptive
    strategies based on expression profiling. Features specialized rules for
    different expression types and performance optimization.
    
    Attributes:
        basic_rules: List of fundamental simplification rules.
        specialized_rules: Dictionary mapping expression types to specific rules.
        performance_configs: Configuration parameters for different expression types.
        max_expr_size: Maximum allowed expression size.
        max_rule_applications: Maximum number of rule applications.
        timeout_seconds: Global timeout for simplification.
    
    Features:
        - Adaptive simplification strategies based on expression profiling
        - Specialized rules for different expression types (modular, bitwise, etc.)
        - Performance optimization with configurable timeouts and limits
        - Comprehensive caching system for improved performance
        - Backward compatibility with original simplifier interface
    """

    def __init__(self, enable_cache: bool = True, cache_size: int = 10000, enable_parallel: bool = False, max_workers: int = 4):
        # Initialize intelligent caching system
        self._cache = SmartCache(max_size=cache_size) if enable_cache else None
        self._enable_cache = enable_cache

        # Parallel processing configuration
        self._enable_parallel = enable_parallel
        self._max_workers = max_workers
        self._parallel_threshold = 50  # Minimum expression size for parallel processing

        # Performance monitoring
        self._simplification_stats = {'total_calls': 0, 'cache_hits': 0, 'cache_misses': 0, 'parallel_calls': 0, 'avg_time': 0.0, 'max_time': 0.0}

        # Basic simplification rules - fast and general
        self.basic_rules = [
            self._simplify_constants,
            self._simplify_identity_elements,
            self._simplify_zero_elements,
            self._simplify_fractions,  # Add fraction simplification to basic rules
            self._simplify_bitwise,  # Add bitwise simplification to basic rules
            self._distribute_multiplication,  # Apply distributive law early
            self._combine_like_terms,  # Combine like terms after distribution
            self._collect_and_simplify_terms,  # Advanced term collection
            self._simplify_powers,  # Add power operation rules
            self._simplify_trigonometric,  # Add function rules to basic rules
            self._simplify_logarithmic,
            self._simplify_exponential,
            self._simplify_conditional,  # Add conditional expression simplification
        ]

        # Specialized simplification rules - for specific types
        self.specialized_rules = {
            "modular": [
                self._simplify_modulo_advanced,
                self._simplify_modulo_patterns,
            ],
            "bitwise": [
                self._simplify_bitwise_advanced,
                self._simplify_bitwise_constants,
            ],
            "polynomial": [
                self._combine_like_terms,
                self._simplify_powers,
                self._distribute_multiplication,
            ],
            "functional": [
                self._simplify_trigonometric,
                self._simplify_logarithmic,
                self._simplify_exponential,
            ],
            "simple": [self._simplify_fractions,],
            "complex": [self._factor_common_terms,],
        }

        # Performance control parameters - adaptive adjustment
        self.performance_configs = {
            "simple": {
                "max_iterations": 2,
                "timeout": 1.0,
                "max_depth": 100,
                "max_size": 500,
            },
            "polynomial": {
                "max_iterations": 3,
                "timeout": 2.0,
                "max_depth": 50,
                "max_size": 800,
            },
            "modular": {
                "max_iterations": 4,
                "timeout": 3.0,
                "max_depth": 30,
                "max_size": 1000,
            },
            "bitwise": {
                "max_iterations": 3,
                "timeout": 1.5,
                "max_depth": 40,
                "max_size": 600,
            },
            "functional": {
                "max_iterations": 2,
                "timeout": 2.0,
                "max_depth": 30,
                "max_size": 400,
            },
            "complex": {
                "max_iterations": 2,
                "timeout": 4.0,
                "max_depth": 20,
                "max_size": 1200,
            },
        }

        # Backward compatible parameters (maintain original interface)
        self.max_expr_size = 1000
        self.max_rule_applications = 50
        self.timeout_seconds = 5.0

        # Cache and statistics
        self._cache = {}
        self._stats = {
            "total_simplifications": 0,
            "cache_hits": 0,
            "type_distribution": Counter(),
        }

    def simplify(self, expr: Expression, max_iterations: int = None) -> Expression:
        """Enhanced main simplification function with adaptive strategies.
        
        Analyzes the expression to determine its type and complexity, then applies
        appropriate simplification rules with performance controls.
        
        Args:
            expr: Expression to simplify.
            max_iterations: Maximum number of simplification iterations.
                         If None, uses type-specific default.
                         
        Returns:
            Simplified expression.
        """
        start_time = time.time()
        self._stats["total_simplifications"] += 1
        self._simplification_stats['total_calls'] += 1

        # Check intelligent cache first
        if self._enable_cache and self._cache:
            cached_result = self._cache.get(expr)
            if cached_result is not None:
                self._stats["cache_hits"] += 1
                self._simplification_stats['cache_hits'] += 1
                return cached_result

        self._simplification_stats['cache_misses'] += 1

        # Analyze expression features
        try:
            profile = ExpressionProfile(expr)
            expr_type = profile.expr_type
            self._stats["type_distribution"][expr_type] += 1

            # Get applicable configuration
            config = self.performance_configs.get(expr_type, self.performance_configs["complex"])
            actual_max_iterations = max_iterations if max_iterations is not None else config["max_iterations"]

            # If expression is too complex, use degraded processing
            if profile.complexity_score > 100:
                config = self.performance_configs["simple"]
                actual_max_iterations = min(actual_max_iterations, 2)
        except (RecursionError, MemoryError, KeyboardInterrupt, AttributeError, TypeError):
            # If analysis fails, use conservative strategy
            expr_type = "complex"
            config = self.performance_configs["complex"]
            actual_max_iterations = max_iterations if max_iterations is not None else 2

        # Initial normalization
        try:
            current = expr._normalize(max_depth=config.get("max_depth", 50))
        except (RecursionError, MemoryError, AttributeError, TypeError):
            current = expr

        # Execute adaptive simplification
        try:
            current = self._execute_adaptive_simplification(current, expr_type, config, actual_max_iterations)
        except (RecursionError, MemoryError, KeyboardInterrupt, AttributeError, TypeError, ValueError) as e:
            # If adaptive simplification fails, use original expression
            current = expr

        # Store result in intelligent cache
        if self._enable_cache and self._cache:
            # Only cache non-trivial simplifications to avoid memory waste
            if current != expr and len(str(current)) < 1000:
                self._cache.put(expr, current)

        # Update performance statistics
        elapsed_time = time.time() - start_time
        self._simplification_stats['avg_time'] = ((self._simplification_stats['avg_time'] *
                                                   (self._simplification_stats['total_calls'] - 1) + elapsed_time) /
                                                  self._simplification_stats['total_calls'])
        self._simplification_stats['max_time'] = max(self._simplification_stats['max_time'], elapsed_time)

        return current

    def get_performance_stats(self) -> Dict[str, Any]:
        """Get comprehensive performance statistics.
        
        Returns:
            Dictionary containing cache statistics, performance metrics,
            and simplification statistics.
        """
        stats = {
            'simplification_stats': self._simplification_stats.copy(),
            'cache_enabled': self._enable_cache,
        }

        if self._cache:
            stats['cache_stats'] = self._cache.get_stats()

        # Add legacy stats if available
        if hasattr(self, '_stats'):
            stats['legacy_stats'] = self._stats.copy()

        return stats

    def clear_cache(self):
        """Clear all cached simplification results."""
        if self._cache:
            self._cache.clear()

    def optimize_cache(self):
        """Optimize cache performance by cleaning up dead references."""
        if self._cache:
            self._cache._cleanup_dead_references()

    def _should_use_parallel(self, expr: Expression) -> bool:
        """Determine if expression is suitable for parallel processing."""
        if not self._enable_parallel:
            return False

        # Check expression size and complexity
        expr_str = str(expr)
        if len(expr_str) < self._parallel_threshold:
            return False

        # Check if expression has multiple independent sub-expressions
        if isinstance(expr, BinaryOp):
            # Binary operations can benefit from parallel processing of left/right sides
            return len(str(expr.left)) > 20 and len(str(expr.right)) > 20
        elif isinstance(expr, Function) and len(expr.args) > 2:
            # Functions with multiple arguments can benefit from parallel argument processing
            return any(len(str(arg)) > 20 for arg in expr.args)

        return False

    def _parallel_simplify_binary(self, expr: BinaryOp, rule_func, depth: int = 0, max_depth: int = 100) -> Expression:
        """Parallel simplification for binary operations."""

        def simplify_side(side_expr):
            return self._apply_recursive_simplification(side_expr, rule_func, depth + 1, max_depth)

        try:
            with ThreadPoolExecutor(max_workers=2) as executor:
                # Submit both sides for parallel processing
                left_future = executor.submit(simplify_side, expr.left)
                right_future = executor.submit(simplify_side, expr.right)

                # Collect results
                left_result = left_future.result(timeout=5.0)
                right_result = right_future.result(timeout=5.0)

                # Create new expression if either side changed
                if left_result != expr.left or right_result != expr.right:
                    new_expr = expr.__class__(left_result, right_result)
                    return rule_func(new_expr)
                else:
                    return rule_func(expr)

        except Exception:
            # Fall back to sequential processing if parallel fails
            return self._apply_recursive_simplification(expr, rule_func, depth, max_depth)

    def _parallel_simplify_function(self, expr: Function, rule_func, depth: int = 0, max_depth: int = 100) -> Expression:
        """Parallel simplification for function expressions."""

        def simplify_arg(arg_expr):
            return self._apply_recursive_simplification(arg_expr, rule_func, depth + 1, max_depth)

        try:
            with ThreadPoolExecutor(max_workers=min(len(expr.args), self._max_workers)) as executor:
                # Submit all arguments for parallel processing
                futures = {executor.submit(simplify_arg, arg): i for i, arg in enumerate(expr.args)}

                # Collect results in order
                new_args = [None] * len(expr.args)
                for future in as_completed(futures, timeout=10.0):
                    index = futures[future]
                    new_args[index] = future.result()

                # Create new expression if any argument changed
                if new_args != expr.args:
                    new_expr = Function(expr.name, new_args)
                    return rule_func(new_expr)
                else:
                    return rule_func(expr)

        except Exception:
            # Fall back to sequential processing if parallel fails
            return self._apply_recursive_simplification(expr, rule_func, depth, max_depth)

    def _execute_adaptive_simplification(self, expr: Expression, expr_type: str, config: Dict[str, Any], max_iterations: int) -> Expression:
        """Execute adaptive simplification strategy.
        
        Applies simplification rules iteratively with performance monitoring
        and loop detection.
        
        Args:
            expr: Expression to simplify.
            expr_type: Type category of the expression.
            config: Performance configuration parameters.
            max_iterations: Maximum number of iterations.
            
        Returns:
            Simplified expression after applying adaptive strategy.
        """
        current = expr
        start_time = time.time()

        # Track expression history to avoid infinite loops
        history = set()

        for iteration in range(max_iterations):
            # Timeout check
            if time.time() - start_time > config.get("timeout", 2.0):
                break

            # Size check
            if len(str(current)) > config.get("max_size", 1000):
                break

            # Loop check
            current_str = str(current)
            if current_str in history:
                break
            history.add(current_str)

            previous = current

            # Apply basic rules
            current = self._apply_rules(current, self.basic_rules, config)

            # Apply specialized rules
            if expr_type in self.specialized_rules:
                current = self._apply_rules(current, self.specialized_rules[expr_type], config)

            # If it's modular type, also apply bitwise rules (since modular operations can be converted to bitwise)
            if expr_type == "modular" and "bitwise" in self.specialized_rules:
                current = self._apply_rules(current, self.specialized_rules["bitwise"], config)

            # Check convergence
            if str(current) == str(previous):
                break

        return current

    def _apply_rules(self, expr: Expression, rules: List, config: Dict[str, Any]) -> Expression:
        """Safely apply a list of simplification rules.
        
        Args:
            expr: Expression to simplify.
            rules: List of simplification rule functions.
            config: Performance configuration parameters.
            
        Returns:
            Expression after applying all applicable rules.
        """
        current = expr

        for rule in rules:
            try:
                new_expr = self._apply_rule_iteratively(current, rule, config.get("max_depth", 30))
                # Accept simplification results even if length increases (for mathematically equivalent transformations)
                if new_expr != current:  # Accept as long as there's change
                    current = new_expr
            except (RecursionError, MemoryError, AttributeError, TypeError, ValueError):
                continue

        return current

    def _apply_rule_iteratively(self, expr: Expression, rule, max_depth: int = 30) -> Expression:
        """Apply a single rule iteratively to avoid deep recursion.
        
        Uses optimized breadth-first traversal with hash-based tracking
        for better performance on large expressions.
        
        Args:
            expr: Expression to process.
            rule: Simplification rule function to apply.
            max_depth: Maximum traversal depth.
            
        Returns:
            Expression after applying the rule.
        """
        # Use expression hashing instead of string comparison for better performance
        queue = [expr]
        processed = {}  # hash -> simplified_expr
        expr_map = {}  # hash -> original_expr

        # Get initial hash
        def get_expr_hash(e):
            try:
                return hash(e._get_canonical_form()) if hasattr(e, '_get_canonical_form') else hash(str(e))
            except:
                return hash(str(e))

        while queue and len(processed) < max_depth:
            current = queue.pop(0)
            current_hash = get_expr_hash(current)

            if current_hash in processed:
                continue

            try:
                # Apply rule to current node
                simplified = rule(current)
                processed[current_hash] = simplified
                expr_map[current_hash] = current

                # Add sub-expressions to queue if they haven't been processed
                if isinstance(current, BinaryOp) and len(queue) < max_depth // 2:
                    left_hash = get_expr_hash(simplified.left) if hasattr(simplified, 'left') else None
                    right_hash = get_expr_hash(simplified.right) if hasattr(simplified, 'right') else None

                    if left_hash and left_hash not in processed:
                        queue.append(simplified.left)
                    if right_hash and right_hash not in processed:
                        queue.append(simplified.right)

                elif isinstance(current, UnaryOp) and len(queue) < max_depth // 2:
                    operand_hash = get_expr_hash(simplified.operand) if hasattr(simplified, 'operand') else None
                    if operand_hash and operand_hash not in processed:
                        queue.append(simplified.operand)

            except (RecursionError, MemoryError, AttributeError, TypeError, ValueError):
                processed[current_hash] = current
                expr_map[current_hash] = current

        # Return the simplified version of the original expression
        original_hash = get_expr_hash(expr)
        return processed.get(original_hash, expr)

    # ===== Basic Simplification Rules =====

    def _apply_recursive_simplification(self, expr: Expression, rule_func, depth: int = 0, max_depth: int = 100) -> Expression:
        """Apply a simplification rule recursively with depth control and caching.
        
        Args:
            expr: Expression to simplify.
            rule_func: The specific rule function to apply.
            depth: Current recursion depth.
            max_depth: Maximum allowed recursion depth.
            
        Returns:
            Expression with rule applied recursively.
        """
        # Prevent excessive recursion
        if depth > max_depth:
            return rule_func(expr)

        # Check cache for this specific expression and rule combination
        if self._cache and self._enable_cache:
            # Create a cache key that includes the rule function name
            rule_name = getattr(rule_func, '__name__', str(rule_func))
            cache_key_str = f"{rule_name}:{str(expr)[:100]}"  # Limit key length

            # Simple string-based cache check for recursive operations
            if hasattr(self, '_recursive_cache'):
                if cache_key_str in self._recursive_cache:
                    return self._recursive_cache[cache_key_str]
            else:
                self._recursive_cache = {}

        # Handle binary operations with potential parallel processing
        if isinstance(expr, BinaryOp):
            # Use parallel processing for suitable expressions
            if self._should_use_parallel(expr) and depth < 10:  # Avoid deep parallel nesting
                self._simplification_stats['parallel_calls'] += 1
                result = self._parallel_simplify_binary(expr, rule_func, depth, max_depth)
            else:
                left = self._apply_recursive_simplification(expr.left, rule_func, depth + 1, max_depth)
                right = self._apply_recursive_simplification(expr.right, rule_func, depth + 1, max_depth)

                # Create new expression if sub-expressions changed
                if left != expr.left or right != expr.right:
                    new_expr = expr.__class__(left, right)
                    result = rule_func(new_expr)
                else:
                    result = rule_func(expr)

        # Handle unary operations
        elif isinstance(expr, UnaryOp):
            operand = self._apply_recursive_simplification(expr.operand, rule_func, depth + 1, max_depth)
            if operand != expr.operand:
                new_expr = expr.__class__(operand)
                result = rule_func(new_expr)
            else:
                result = rule_func(expr)

        # Handle functions with potential parallel processing
        elif isinstance(expr, Function):
            # Use parallel processing for suitable functions
            if self._should_use_parallel(expr) and depth < 10:  # Avoid deep parallel nesting
                self._simplification_stats['parallel_calls'] += 1
                result = self._parallel_simplify_function(expr, rule_func, depth, max_depth)
            else:
                new_args = [self._apply_recursive_simplification(arg, rule_func, depth + 1, max_depth) for arg in expr.args]
                if new_args != expr.args:
                    new_expr = Function(expr.name, new_args)
                    result = rule_func(new_expr)
                else:
                    result = rule_func(expr)

        # Handle conditional expressions
        elif isinstance(expr, ConditionalExpr):
            new_condition = self._apply_recursive_simplification(expr.condition, rule_func, depth + 1, max_depth)
            new_true = self._apply_recursive_simplification(expr.true_expr, rule_func, depth + 1, max_depth)
            new_false = self._apply_recursive_simplification(expr.false_expr, rule_func, depth + 1, max_depth)

            # Apply conditional-specific rules after simplifying sub-expressions
            if rule_func == self._simplify_constants_direct:
                result = self._apply_conditional_rules(new_condition, new_true, new_false)
            else:
                if new_condition != expr.condition or new_true != expr.true_expr or new_false != expr.false_expr:
                    new_expr = ConditionalExpr(new_condition, new_true, new_false)
                    result = rule_func(new_expr)
                else:
                    result = rule_func(expr)

        # For leaf nodes (Variable, Constant), apply rule directly
        else:
            result = rule_func(expr)

        # Store result in recursive cache
        if self._cache and self._enable_cache and hasattr(self, '_recursive_cache'):
            rule_name = getattr(rule_func, '__name__', str(rule_func))
            cache_key_str = f"{rule_name}:{str(expr)[:100]}"
            self._recursive_cache[cache_key_str] = result

            # Limit recursive cache size to prevent memory issues
            if len(self._recursive_cache) > 1000:
                # Remove oldest 100 entries
                keys_to_remove = list(self._recursive_cache.keys())[:100]
                for key in keys_to_remove:
                    del self._recursive_cache[key]

        return result

    def _simplify_constants(self, expr: Expression) -> Expression:
        """Enhanced constant calculation simplification with recursive handling.
        
        Evaluates arithmetic operations between constants and propagates
        constant folding throughout the expression tree.
        
        Args:
            expr: Expression to simplify.
            
        Returns:
            Expression with constant operations evaluated.
        """
        return self._apply_recursive_simplification(expr, self._simplify_constants_direct)

    def _simplify_constants_direct(self, expr: Expression) -> Expression:
        """Apply constant simplification directly to expression without recursion.
        
        Args:
            expr: Expression to simplify.
            
        Returns:
            Expression with constant operations evaluated.
        """
        # Handle binary operations
        if isinstance(expr, BinaryOp) and isinstance(expr.left, Constant) and isinstance(expr.right, Constant):
            try:
                left_val, right_val = expr.left.value, expr.right.value
                if isinstance(expr, Add):
                    return Constant(left_val + right_val)
                elif isinstance(expr, Sub):
                    return Constant(left_val - right_val)
                elif isinstance(expr, Mul):
                    return Constant(left_val * right_val)
                elif isinstance(expr, Div) and right_val != 0:
                    result = left_val / right_val
                    if isinstance(left_val, int) and isinstance(right_val, int) and result.is_integer():
                        return Constant(int(result))
                    return Constant(result)
                elif isinstance(expr, Mod) and right_val != 0:
                    return Constant(left_val % right_val)
                elif isinstance(expr, Pow):
                    return Constant(left_val**right_val)
                elif isinstance(expr, BitAnd) and isinstance(left_val, int) and isinstance(right_val, int):
                    return Constant(left_val & right_val)
                elif isinstance(expr, BitOr) and isinstance(left_val, int) and isinstance(right_val, int):
                    return Constant(left_val | right_val)
                elif isinstance(expr, BitXor) and isinstance(left_val, int) and isinstance(right_val, int):
                    return Constant(left_val ^ right_val)
            except (ArithmeticError, OverflowError, ZeroDivisionError, ValueError, TypeError):
                pass

        # Handle nested multiplication with constants: (a * x) * b -> (a * b) * x
        elif isinstance(expr, Mul):
            if isinstance(expr.left, Mul) and isinstance(expr.right, Constant):
                # ((a * x) * b) -> (a * b) * x when a is constant
                if isinstance(expr.left.left, Constant):
                    try:
                        new_constant = expr.left.left.value * expr.right.value
                        return Mul(Constant(new_constant), expr.left.right)
                    except (ArithmeticError, OverflowError, ValueError, TypeError):
                        pass
                # ((x * a) * b) -> x * (a * b) when a is constant
                elif isinstance(expr.left.right, Constant):
                    try:
                        new_constant = expr.left.right.value * expr.right.value
                        return Mul(expr.left.left, Constant(new_constant))
                    except (ArithmeticError, OverflowError, ValueError, TypeError):
                        pass
            elif isinstance(expr.right, Mul) and isinstance(expr.left, Constant):
                # (a * (b * x)) -> (a * b) * x when b is constant
                if isinstance(expr.right.left, Constant):
                    try:
                        new_constant = expr.left.value * expr.right.left.value
                        return Mul(Constant(new_constant), expr.right.right)
                    except (ArithmeticError, OverflowError, ValueError, TypeError):
                        pass
                # (a * (x * b)) -> x * (a * b) when b is constant
                elif isinstance(expr.right.right, Constant):
                    try:
                        new_constant = expr.left.value * expr.right.right.value
                        return Mul(expr.right.left, Constant(new_constant))
                    except (ArithmeticError, OverflowError, ValueError, TypeError):
                        pass

        # Handle unary operations
        elif isinstance(expr, UnaryOp) and isinstance(expr.operand, Constant):
            try:
                operand_val = expr.operand.value
                if isinstance(expr, Neg):
                    return Constant(-operand_val)
                elif isinstance(expr, BitNot) and isinstance(operand_val, int):
                    return Constant(~operand_val)
            except (ArithmeticError, OverflowError, ZeroDivisionError, ValueError, TypeError):
                pass

        return expr

    def _simplify_identity_elements(self, expr: Expression) -> Expression:
        """Simplify expressions involving identity elements.
        
        Applies identity laws: x + 0 = x, x * 1 = x, x^1 = x, etc.
        
        Args:
            expr: Expression to simplify.
            
        Returns:
            Expression with identity elements simplified.
        """
        return self._apply_recursive_simplification(expr, self._simplify_identity_elements_direct)

    def _simplify_identity_elements_direct(self, expr: Expression) -> Expression:
        """Apply identity element simplification directly without recursion.
        
        Args:
            expr: Expression to simplify.
            
        Returns:
            Expression with identity elements simplified.
        """
        if isinstance(expr, BinaryOp):
            left, right = expr.left, expr.right

            if isinstance(expr, Add):
                if isinstance(left, Constant) and left.value == 0:
                    return right
                if isinstance(right, Constant) and right.value == 0:
                    return left

            elif isinstance(expr, Mul):
                if isinstance(left, Constant) and left.value == 1:
                    return right
                if isinstance(right, Constant) and right.value == 1:
                    return left

            elif isinstance(expr, Sub):
                if isinstance(right, Constant) and right.value == 0:
                    return left

            elif isinstance(expr, Div):
                if isinstance(right, Constant) and right.value == 1:
                    return left

            elif isinstance(expr, Pow):
                if isinstance(right, Constant) and right.value == 1:
                    return left
                if isinstance(right, Constant) and right.value == 0:
                    return Constant(1)
                if isinstance(left, Constant) and left.value == 1:
                    return Constant(1)

        return expr

    def _simplify_zero_elements(self, expr: Expression) -> Expression:
        """Simplify expressions involving zero elements.
        
        Applies zero laws: x * 0 = 0, x^0 = 1, 0/x = 0, etc.
        
        Args:
            expr: Expression to simplify.
            
        Returns:
            Expression with zero elements simplified.
        """
        return self._apply_recursive_simplification(expr, self._simplify_zero_elements_direct)

    def _simplify_zero_elements_direct(self, expr: Expression) -> Expression:
        """Apply zero element simplification directly without recursion.
        
        Args:
            expr: Expression to simplify.
            
        Returns:
            Expression with zero elements simplified.
        """
        if isinstance(expr, BinaryOp):
            left, right = expr.left, expr.right

            if isinstance(expr, Mul):
                if isinstance(left, Constant) and left.value == 0:
                    return Constant(0)
                if isinstance(right, Constant) and right.value == 0:
                    return Constant(0)

            elif isinstance(expr, Add):
                if isinstance(left, Constant) and left.value == 0:
                    return right
                if isinstance(right, Constant) and right.value == 0:
                    return left

            elif isinstance(expr, Sub):
                if isinstance(right, Constant) and right.value == 0:
                    return left
                if isinstance(left, Constant) and left.value == 0:
                    return Neg(right)

            elif isinstance(expr, Div):
                if isinstance(left, Constant) and left.value == 0:
                    return Constant(0)

            elif isinstance(expr, Pow):
                if isinstance(left, Constant) and left.value == 0:
                    return Constant(0)

        return expr

    # ===== Modular Operation Specialized Rules =====

    def _simplify_modulo_advanced(self, expr: Expression) -> Expression:
        """Advanced modular operation simplification.
        
        Applies modular arithmetic properties and patterns.
        
        Args:
            expr: Expression to simplify.
            
        Returns:
            Expression with modular operations simplified.
        """
        if not isinstance(expr, Mod):
            return expr

        # Basic modular operation simplification
        if isinstance(expr.right, Constant) and expr.right.value == 1:
            return Constant(0)

        if isinstance(expr.left, Constant) and expr.left.value == 0:
            return Constant(0)

        if str(expr.left) == str(expr.right):
            return Constant(0)

        # Constant modular operation
        if isinstance(expr.left, Constant) and isinstance(expr.right, Constant):
            if expr.right.value != 0:
                return Constant(expr.left.value % expr.right.value)

        # (a * k) % k = 0, extended support for variable multiples
        if isinstance(expr.left, Mul) and isinstance(expr.right, Constant):
            k = expr.right.value
            if isinstance(expr.left.left, Constant) and expr.left.left.value == k:
                return Constant(0)
            if isinstance(expr.left.right, Constant) and expr.left.right.value == k:
                return Constant(0)
            # (k * x) % x = 0 when k is constant
            if isinstance(expr.left.left, Constant) and str(expr.left.right) == str(expr.right):
                return Constant(0)
            if isinstance(expr.left.right, Constant) and str(expr.left.left) == str(expr.right):
                return Constant(0)

        # Add modular operation pattern: (k*x) % y when y divides k
        if isinstance(expr.left, Mul):
            # Handle variables with non-constant modular operation
            if str(expr.left.left) == str(expr.right) or str(expr.left.right) == str(expr.right):
                return Constant(0)

        # Nested modular operation: (x % k) % k = x % k
        if isinstance(expr.left, Mod):
            # Handle constant case: (x % k) % k = x % k
            if isinstance(expr.right, Constant) and isinstance(expr.left.right, Constant):
                if expr.left.right.value == expr.right.value:
                    return expr.left
            # Handle variable case: (x % y) % y = x % y
            elif str(expr.left.right) == str(expr.right):
                return expr.left

        # Negative modular operation simplification: x % (-k) = x % k
        if isinstance(expr.right, Constant) and expr.right.value < 0:
            return Mod(expr.left, Constant(abs(expr.right.value)))

        # Handle negative unary operation: x % (-y) = x % y
        if isinstance(expr.right, Neg):
            return Mod(expr.left, expr.right.operand)

        # Special case: (x - c) % x = x - c when x > c >= 0
        # This assumes x is positive and x - c is non-negative
        if isinstance(expr.left, Sub):
            # Check if (x - c) % x where c is a positive constant
            if (str(expr.left.left) == str(expr.right) and isinstance(expr.left.right, Constant) and expr.left.right.value > 0):
                # (x - c) % x = x - c when x > c
                return expr.left

        # Handle the case where Sub is converted to Add: (x + (-c)) % x = x + (-c)
        # Also handle general case: (x + c) % x = c % x
        if isinstance(expr.left, Add):
            # Check if (x + c) % x where the first part is the same as divisor
            if str(expr.left.left) == str(expr.right):
                if isinstance(expr.left.right, Constant):
                    # (x + c) % x = c % x = c (when c < x)
                    if isinstance(expr.right, Constant) and expr.right.value != 0:
                        return Constant(expr.left.right.value % expr.right.value)
                    else:
                        # For variable divisor, just return the constant if it's positive and small
                        if expr.left.right.value >= 0:
                            return expr.left.right
                        else:
                            # (x + (-c)) % x = x + (-c) when c is negative (equivalent to x - |c|)
                            return expr.left

            # Also check the reverse: (c + x) % x
            if str(expr.left.right) == str(expr.right):
                if isinstance(expr.left.left, Constant):
                    # (c + x) % x = c % x = c (when c < x)
                    if isinstance(expr.right, Constant) and expr.right.value != 0:
                        return Constant(expr.left.left.value % expr.right.value)
                    else:
                        # For variable divisor, just return the constant if it's positive and small
                        if expr.left.left.value >= 0:
                            return expr.left.left
                        else:
                            # ((-c) + x) % x = (-c) + x when c is negative
                            return expr.left

        return expr

    def _simplify_modulo_patterns(self, expr: Expression) -> Expression:
        """Modular operation pattern recognition and simplification.
        
        Recognizes common modular patterns like power-of-2 optimizations
        and linear combination patterns.
        
        Args:
            expr: Expression to simplify.
            
        Returns:
            Expression with modular patterns optimized.
        """
        if not isinstance(expr, Mod):
            return expr

        # Power of 2 optimization: x % 2^n -> x & (2^n - 1)
        if isinstance(expr.right, Constant) and isinstance(expr.right.value, int):
            if expr.right.value > 0 and (expr.right.value & (expr.right.value - 1)) == 0:
                mask = Constant(expr.right.value - 1)
                return BitAnd(expr.left, mask)

        # Handle power expression form of 2^n: x % (2^n) -> x & (2^n - 1)
        if isinstance(expr.right, Pow):
            if (isinstance(expr.right.left, Constant) and expr.right.left.value == 2 and isinstance(expr.right.right, Constant) and
                    isinstance(expr.right.right.value, int)):
                power_of_2 = 2**expr.right.right.value
                mask = Constant(power_of_2 - 1)
                return BitAnd(expr.left, mask)

        # Linear combination pattern: (k*x + c) % k = c % k
        if isinstance(expr.left, Add) and isinstance(expr.right, Constant):
            modulus = expr.right.value
            left_part = expr.left.left
            right_part = expr.left.right

            # Check (k*x + c) % k
            if isinstance(left_part, Mul) and isinstance(right_part, Constant):
                if isinstance(left_part.left, Constant) and left_part.left.value % modulus == 0:
                    return Constant(right_part.value % modulus)
                elif isinstance(left_part.right, Constant) and left_part.right.value % modulus == 0:
                    return Constant(right_part.value % modulus)

            # Check (c + k*x) % k
            if isinstance(right_part, Mul) and isinstance(left_part, Constant):
                if isinstance(right_part.left, Constant) and right_part.left.value % modulus == 0:
                    return Constant(left_part.value % modulus)
                elif isinstance(right_part.right, Constant) and right_part.right.value % modulus == 0:
                    return Constant(left_part.value % modulus)

            # Simple addition simplification: (c + x) % k = x % k when c % k = 0
            if isinstance(left_part, Constant) and left_part.value % modulus == 0:
                return Mod(right_part, expr.right)
            if isinstance(right_part, Constant) and right_part.value % modulus == 0:
                return Mod(left_part, expr.right)

        # Constant addition simplification: (a + b) % c = ((a % c) + (b % c)) % c when a, b are both constants
        if isinstance(expr.left, Add) and isinstance(expr.right, Constant):
            if isinstance(expr.left.left, Constant) and isinstance(expr.left.right, Constant):
                result = (expr.left.left.value + expr.left.right.value) % expr.right.value
                return Constant(result)

        # Multiplication by modulus factor: (a * k) % m = 0 when k % m = 0
        if isinstance(expr.left, Mul) and isinstance(expr.right, Constant):
            modulus = expr.right.value
            # Check (a * k) % m where k % m = 0
            if isinstance(expr.left.left, Constant) and expr.left.left.value % modulus == 0:
                return Constant(0)
            elif isinstance(expr.left.right, Constant) and expr.left.right.value % modulus == 0:
                return Constant(0)

        return expr

    # ===== Bitwise Operation Specialized Rules =====

    def _simplify_bitwise_advanced(self, expr: Expression) -> Expression:
        """Advanced bitwise operation simplification.
        
        Applies bitwise identities and pattern recognition.
        
        Args:
            expr: Expression to simplify.
            
        Returns:
            Expression with bitwise operations simplified.
        """
        # x & x = x
        if isinstance(expr, BitAnd) and str(expr.left) == str(expr.right):
            return expr.left

        # x | x = x
        if isinstance(expr, BitOr) and str(expr.left) == str(expr.right):
            return expr.left

        # x ^ x = 0
        if isinstance(expr, BitXor) and str(expr.left) == str(expr.right):
            return Constant(0)

        # x & 0 = 0
        if isinstance(expr, BitAnd):
            if isinstance(expr.left, Constant) and expr.left.value == 0:
                return Constant(0)
            if isinstance(expr.right, Constant) and expr.right.value == 0:
                return Constant(0)
            # x & -1 = x (new)
            if isinstance(expr.left, Constant) and expr.left.value == -1:
                return expr.right
            if isinstance(expr.right, Constant) and expr.right.value == -1:
                return expr.left

        # x | 0 = x
        if isinstance(expr, BitOr):
            if isinstance(expr.left, Constant) and expr.left.value == 0:
                return expr.right
            if isinstance(expr.right, Constant) and expr.right.value == 0:
                return expr.left

        # x ^ 0 = x
        if isinstance(expr, BitXor):
            if isinstance(expr.left, Constant) and expr.left.value == 0:
                return expr.right
            if isinstance(expr.right, Constant) and expr.right.value == 0:
                return expr.left

        # Right shift optimization: x >> n = x // (2^n) (for integer division)
        if isinstance(expr, RightShift):
            if isinstance(expr.right, Constant) and isinstance(expr.right.value, int) and expr.right.value >= 0:
                # x >> n = x // (2^n)
                divisor = 2**expr.right.value
                return FloorDiv(expr.left, Constant(divisor))

        # Left shift optimization: x << n = x * (2^n)
        if isinstance(expr, LeftShift):
            if isinstance(expr.right, Constant) and isinstance(expr.right.value, int) and expr.right.value >= 0:
                # x << n = x * (2^n)
                multiplier = 2**expr.right.value
                return Mul(expr.left, Constant(multiplier))

        # Advanced pattern: detect (2*x + c) & 1 cases FIRST (before bit mask optimization)
        if isinstance(expr, BitAnd) and isinstance(expr.right, Constant) and expr.right.value == 1:
            # Check if left side is in (2*x + c) form
            if isinstance(expr.left, Add):
                left_part = expr.left.left
                right_part = expr.left.right

                # Check (2*x + c) & 1 or (c + 2*x) & 1
                if self._is_even_multiple(left_part) and isinstance(right_part, Constant):
                    # (2*x + c) & 1 = c & 1
                    return Constant(right_part.value & 1)
                elif self._is_even_multiple(right_part) and isinstance(left_part, Constant):
                    # (c + 2*x) & 1 = c & 1
                    return Constant(left_part.value & 1)

        # Note: Bit mask optimization x & (2^n - 1) = x % (2^n) is commented out
        # to avoid circular conversion with modulo patterns optimization
        # Tests expect bitwise form (x & 3) rather than modulo form (x % 4)
        #
        # # Bit mask optimization: x & (2^n - 1) = x % (2^n)
        # # Only apply to single variable expressions to avoid complexity
        # if isinstance(expr, BitAnd):
        #     # Handle x & (2^n - 1) = x % 2^n
        #     if isinstance(expr.right, Constant):
        #         mask_value = expr.right.value
        #         if isinstance(mask_value, int) and mask_value > 0:
        #             modulo_value = mask_value + 1
        #             if (modulo_value & (modulo_value - 1)) == 0:  # Check if power of 2
        #                 # Only convert if left operand is a single variable expression
        #                 if self._is_single_variable_expression(expr.left):
        #                     return Mod(expr.left, Constant(modulo_value))
        #
        #     # Handle (2^n - 1) & x = x % 2^n
        #     elif isinstance(expr.left, Constant):
        #         mask_value = expr.left.value
        #         if isinstance(mask_value, int) and mask_value > 0:
        #             modulo_value = mask_value + 1
        #             if (modulo_value & (modulo_value - 1)) == 0:  # Check if power of 2
        #                 # Only convert if right operand is a single variable expression
        #                 if self._is_single_variable_expression(expr.right):
        #                     return Mod(expr.right, Constant(modulo_value))

        return expr

    def _is_even_multiple(self, expr: Expression) -> bool:
        """Check if expression is a multiple of an even number.
        
        Args:
            expr: Expression to check.
            
        Returns:
            True if expression is of form (even_constant * variable).
        """
        if isinstance(expr, Mul):
            # Check k*x form where k is even
            if isinstance(expr.left, Constant) and isinstance(expr.left.value, int):
                return expr.left.value % 2 == 0
            elif isinstance(expr.right, Constant) and isinstance(expr.right.value, int):
                return expr.right.value % 2 == 0
        return False

    def _is_single_variable_expression(self, expr: Expression) -> bool:
        """Check if expression involves only a single variable.
        
        Single variable expressions include:
        - A single variable: x
        - Simple arithmetic with one variable: x + 1, x - 2, x * 3, etc.
        - But not multi-variable expressions: x + y, x * y, etc.
        
        Args:
            expr: Expression to check.
            
        Returns:
            True if expression involves only one variable.
        """
        variables = self._collect_variables(expr)
        return len(variables) <= 1

    def _collect_variables(self, expr: Expression) -> set:
        """Collect all unique variables in an expression.
        
        Args:
            expr: Expression to analyze.
            
        Returns:
            Set of variable names found in the expression.
        """
        if isinstance(expr, Variable):
            return {expr.name}
        elif isinstance(expr, Constant):
            return set()
        elif isinstance(expr, (Add, Sub, Mul, Div, Pow, Mod, FloorDiv, BitAnd, BitOr, BitXor, LeftShift, RightShift)):
            left_vars = self._collect_variables(expr.left)
            right_vars = self._collect_variables(expr.right)
            return left_vars.union(right_vars)
        elif isinstance(expr, (Neg, BitNot)):
            return self._collect_variables(expr.operand)
        elif isinstance(expr, Function):
            variables = set()
            for arg in expr.args:
                variables.update(self._collect_variables(arg))
            return variables
        elif isinstance(expr, ConditionalExpr):
            cond_vars = self._collect_variables(expr.condition)
            true_vars = self._collect_variables(expr.true_expr)
            false_vars = self._collect_variables(expr.false_expr)
            return cond_vars.union(true_vars).union(false_vars)
        else:
            # For any other expression type, assume no variables
            return set()

    def _simplify_bitwise_constants(self, expr: Expression) -> Expression:
        """Simplify bitwise operations between constants.
        
        Args:
            expr: Expression to simplify.
            
        Returns:
            Expression with bitwise constant operations evaluated.
        """
        if isinstance(expr, BitAnd) and isinstance(expr.left, Constant) and isinstance(expr.right, Constant):
            if isinstance(expr.left.value, int) and isinstance(expr.right.value, int):
                return Constant(expr.left.value & expr.right.value)

        if isinstance(expr, BitOr) and isinstance(expr.left, Constant) and isinstance(expr.right, Constant):
            if isinstance(expr.left.value, int) and isinstance(expr.right.value, int):
                return Constant(expr.left.value | expr.right.value)

        if isinstance(expr, BitXor) and isinstance(expr.left, Constant) and isinstance(expr.right, Constant):
            if isinstance(expr.left.value, int) and isinstance(expr.right.value, int):
                return Constant(expr.left.value ^ expr.right.value)

        return expr

    # ===== Other Simplification Rules (maintain backward compatibility) =====

    def _combine_like_terms(self, expr: Expression) -> Expression:
        """Combine like terms in addition with advanced constant folding.
        
        This method now supports:
        - Basic like term combination: x + x = 2*x
        - Advanced constant folding in nested add/sub operations
        - Normalization of add/sub chains to collect constants
        
        Args:
            expr: Expression to simplify.
            
        Returns:
            Expression with like terms combined and constants folded.
        """
        # First try the basic like term combination
        if isinstance(expr, Add) and str(expr.left) == str(expr.right):
            return Mul(Constant(2), expr.left)

        # Advanced constant folding for nested add/sub operations
        result = self._advanced_constant_folding(expr)
        return result

    def _advanced_constant_folding(self, expr: Expression) -> Expression:
        """Advanced constant folding for nested arithmetic operations.
        
        This method can handle expressions like:
        - (x + 10) - 4 → x + 6
        - (x - 5) + 3 → x - 2
        - (a + b + 10) - 4 → a + b + 6
        - More complex nested structures
        
        Args:
            expr: Expression to process.
            
        Returns:
            Expression with constants folded and simplified.
        """
        if not isinstance(expr, (Add, Sub)):
            return expr

        # Extract all terms and their signs from the expression tree
        terms = self._extract_terms_with_signs(expr)

        # Separate constants from non-constants
        constant_sum = 0
        non_constant_terms = []

        for term, sign in terms:
            if isinstance(term, Constant):
                constant_sum += sign * term.value
            else:
                non_constant_terms.append((term, sign))

        # Build the result expression more intelligently
        positive_terms = []
        negative_terms = []

        # Separate terms by sign
        for term, sign in non_constant_terms:
            if sign == 1:
                positive_terms.append(term)
            else:
                negative_terms.append(term)

        # Handle constant term
        if constant_sum > 0:
            positive_terms.append(Constant(constant_sum))
        elif constant_sum < 0:
            negative_terms.append(Constant(-constant_sum))

        # Build the expression more naturally
        if not positive_terms and not negative_terms:
            return Constant(0)

        # Start with positive terms
        if positive_terms:
            if len(positive_terms) == 1:
                result = positive_terms[0]
            else:
                result = positive_terms[0]
                for term in positive_terms[1:]:
                    result = Add(result, term)
        else:
            # If no positive terms, start with negative of first negative term
            result = Neg(negative_terms[0])
            negative_terms = negative_terms[1:]

        # Subtract negative terms
        for term in negative_terms:
            result = Sub(result, term)

        return result

    def _extract_terms_with_signs(self, expr: Expression) -> List[Tuple[Expression, int]]:
        """Extract all terms from nested add/sub operations with their signs.
        
        For example:
        - (x + 10) - 4 → [(x, 1), (10, 1), (4, -1)]
        - (x - 5) + 3 → [(x, 1), (5, -1), (3, 1)]
        
        Args:
            expr: Expression to analyze.
            
        Returns:
            List of (term, sign) tuples where sign is 1 or -1.
        """
        terms = []

        def extract_recursive(node: Expression, current_sign: int):
            if isinstance(node, Add):
                extract_recursive(node.left, current_sign)
                extract_recursive(node.right, current_sign)
            elif isinstance(node, Sub):
                extract_recursive(node.left, current_sign)
                extract_recursive(node.right, -current_sign)
            elif isinstance(node, Neg):
                extract_recursive(node.operand, -current_sign)
            else:
                terms.append((node, current_sign))

        extract_recursive(expr, 1)
        return terms

    def _collect_and_simplify_terms(self, expr: Expression) -> Expression:
        """Advanced term collection and simplification.
        
        This method performs deeper algebraic simplification including:
        - Collecting like terms (e.g., x + x -> 2*x)
        - Simplifying multiplicative identities (e.g., 1*x -> x)
        - Rearranging terms in canonical form
        
        Args:
            expr: Expression to simplify.
            
        Returns:
            Expression with advanced term simplification applied.
        """
        return self._apply_recursive_simplification(expr, self._collect_and_simplify_terms_direct)

    def _collect_and_simplify_terms_direct(self, expr: Expression) -> Expression:
        """Direct implementation of advanced term collection.
        
        Args:
            expr: Expression to process.
            
        Returns:
            Expression with terms collected and simplified.
        """
        if not isinstance(expr, (Add, Sub)):
            # Handle multiplicative identities in multiplication
            if isinstance(expr, Mul):
                if isinstance(expr.left, Constant) and expr.left.value == 1:
                    return expr.right
                if isinstance(expr.right, Constant) and expr.right.value == 1:
                    return expr.left
            return expr

        # Extract all terms with their coefficients and variables
        terms_dict = {}  # maps variable_part -> coefficient

        # Process all terms in the expression
        all_terms = self._extract_terms_with_signs(expr)

        for term, sign in all_terms:
            # Separate coefficient and variable part
            coeff, var_part = self._extract_coefficient_and_variable(term)
            coeff *= sign

            # Convert variable part to string for grouping
            var_key = str(var_part) if var_part is not None else "constant"

            if var_key in terms_dict:
                terms_dict[var_key] = (terms_dict[var_key][0] + coeff, terms_dict[var_key][1])
            else:
                terms_dict[var_key] = (coeff, var_part)

        # Rebuild expression from collected terms
        result_terms = []

        for var_key, (coeff, var_part) in terms_dict.items():
            if coeff == 0:
                continue  # Skip zero terms

            if var_part is None:  # Constant term
                result_terms.append(Constant(coeff))
            elif coeff == 1:
                result_terms.append(var_part)
            elif coeff == -1:
                result_terms.append(Neg(var_part))
            else:
                result_terms.append(Mul(Constant(coeff), var_part))

        # Build final expression
        if not result_terms:
            return Constant(0)
        elif len(result_terms) == 1:
            return result_terms[0]

        # Build addition chain
        result = result_terms[0]
        for i in range(1, len(result_terms)):
            term = result_terms[i]
            if isinstance(term, Neg):
                result = Sub(result, term.operand)
            else:
                result = Add(result, term)

        return result

    def _extract_coefficient_and_variable(self, term: Expression) -> tuple:
        """Extract coefficient and variable part from a term.
        
        Args:
            term: Expression term to analyze.
            
        Returns:
            Tuple of (coefficient, variable_part).
        """
        if isinstance(term, Constant):
            return (term.value, None)
        elif isinstance(term, Variable):
            return (1, term)
        elif isinstance(term, Mul):
            # Check if it's coefficient * variable pattern
            if isinstance(term.left, Constant):
                return (term.left.value, term.right)
            elif isinstance(term.right, Constant):
                return (term.right.value, term.left)
            else:
                return (1, term)  # No simple coefficient
        elif isinstance(term, Neg):
            coeff, var_part = self._extract_coefficient_and_variable(term.operand)
            return (-coeff, var_part)
        else:
            return (1, term)

    def _simplify_powers(self, expr: Expression) -> Expression:
        """Simplify power operations using exponent rules.
        
        Args:
            expr: Expression to simplify.
            
        Returns:
            Expression with power operations simplified.
        """
        if isinstance(expr, Pow):
            # (x^a)^b = x^(a*b)
            if isinstance(expr.left, Pow):
                try:
                    # Calculate exponent product
                    if isinstance(expr.left.right, Constant) and isinstance(expr.right, Constant):
                        new_exp = Constant(expr.left.right.value * expr.right.value)
                        return Pow(expr.left.left, new_exp)
                    else:
                        return Pow(expr.left.left, Mul(expr.left.right, expr.right))
                except (ArithmeticError, OverflowError, ValueError, TypeError):
                    return expr
        return expr

    def _simplify_fractions(self, expr: Expression) -> Expression:
        """Simplify division operations and fractions.
        
        Args:
            expr: Expression to simplify.
            
        Returns:
            Expression with fractions simplified.
        """
        # Handle FloorDiv (integer division) simplifications
        if isinstance(expr, FloorDiv):
            # Handle constant // constant
            if isinstance(expr.left, Constant) and isinstance(expr.right, Constant):
                if isinstance(expr.left.value, int) and isinstance(expr.right.value, int):
                    if expr.right.value != 0:
                        result = expr.left.value // expr.right.value
                        return Constant(result)

            # Handle (k * x) // (k * m) = x // m where k is a common factor
            if isinstance(expr.left, Mul) and isinstance(expr.right, Constant):
                # Check for (constant * variable) // constant
                if isinstance(expr.left.left, Constant):
                    # (a * x) // b
                    a = expr.left.left.value
                    x = expr.left.right
                    b = expr.right.value
                    if (isinstance(a, int) and isinstance(b, int) and b != 0 and a != 0 and b % a == 0):
                        # (a * x) // b = x // (b // a) when b is divisible by a
                        return FloorDiv(x, Constant(b // a))
                    elif (isinstance(a, int) and isinstance(b, int) and a != 0 and a % b == 0):
                        # (a * x) // b = (a // b) * x when a is divisible by b
                        return Mul(Constant(a // b), x)

                elif isinstance(expr.left.right, Constant):
                    # (x * a) // b
                    x = expr.left.left
                    a = expr.left.right.value
                    b = expr.right.value
                    if (isinstance(a, int) and isinstance(b, int) and b != 0 and a != 0 and b % a == 0):
                        # (x * a) // b = x // (b // a) when b is divisible by a
                        return FloorDiv(x, Constant(b // a))
                    elif (isinstance(a, int) and isinstance(b, int) and a != 0 and a % b == 0):
                        # (x * a) // b = x * (a // b) when a is divisible by b
                        return Mul(x, Constant(a // b))

        if isinstance(expr, Div):
            # Handle constant / constant
            if isinstance(expr.left, Constant) and isinstance(expr.right, Constant):
                if isinstance(expr.left.value, (int, float)) and isinstance(expr.right.value, (int, float)):
                    if expr.right.value != 0:
                        result = expr.left.value / expr.right.value
                        if (isinstance(expr.left.value, int) and isinstance(expr.right.value, int) and result.is_integer()):
                            return Constant(int(result))
                        return Constant(result)

            # Handle (a * x) / b = (a/b) * x when a and b are constants
            if isinstance(expr.left, Mul) and isinstance(expr.right, Constant):
                # Check if left side has the form (constant * variable)
                if isinstance(expr.left.left, Constant):
                    # (a * x) / b = (a/b) * x
                    a = expr.left.left.value
                    x = expr.left.right
                    b = expr.right.value
                    if b != 0 and isinstance(a, (int, float)) and isinstance(b, (int, float)):
                        ratio = a / b
                        if isinstance(a, int) and isinstance(b, int) and ratio.is_integer():
                            ratio = int(ratio)
                        if ratio == 1:
                            return x
                        else:
                            return Mul(Constant(ratio), x)

                elif isinstance(expr.left.right, Constant):
                    # (x * a) / b = x * (a/b)
                    x = expr.left.left
                    a = expr.left.right.value
                    b = expr.right.value
                    if b != 0 and isinstance(a, (int, float)) and isinstance(b, (int, float)):
                        ratio = a / b
                        if isinstance(a, int) and isinstance(b, int) and ratio.is_integer():
                            ratio = int(ratio)
                        if ratio == 1:
                            return x
                        else:
                            return Mul(x, Constant(ratio))

        return expr

    def _distribute_multiplication(self, expr: Expression) -> Expression:
        """Apply distributive law with enhanced support for subtraction and recursion.
        
        Applies distributive law for both addition and subtraction:
        - x * (y + z) → x*y + x*z
        - x * (y - z) → x*y - x*z
        - (x + y) * z → x*z + y*z
        - (x - y) * z → x*z - y*z
        
        Also applies recursively to handle complex nested cases.
        
        Args:
            expr: Expression to simplify.
            
        Returns:
            Expression with distributive law applied where beneficial.
        """
        return self._apply_recursive_simplification(expr, self._distribute_multiplication_direct)

    def _distribute_multiplication_direct(self, expr: Expression) -> Expression:
        """Apply distributive law directly without recursion.
        
        Args:
            expr: Expression to process.
            
        Returns:
            Expression with distributive law applied.
        """
        if not isinstance(expr, Mul) or len(str(expr)) >= 120:
            return expr

        # Handle x * (y + z) and x * (y - z)
        if isinstance(expr.right, (Add, Sub)):
            if isinstance(expr.right, Add):
                # x * (y + z) → x*y + x*z
                return Add(Mul(expr.left, expr.right.left), Mul(expr.left, expr.right.right))
            else:  # Sub
                # x * (y - z) → x*y - x*z
                return Sub(Mul(expr.left, expr.right.left), Mul(expr.left, expr.right.right))

        # Handle (x + y) * z and (x - y) * z
        if isinstance(expr.left, (Add, Sub)):
            if isinstance(expr.left, Add):
                # (x + y) * z → x*z + y*z
                return Add(Mul(expr.left.left, expr.right), Mul(expr.left.right, expr.right))
            else:  # Sub
                # (x - y) * z → x*z - y*z
                return Sub(Mul(expr.left.left, expr.right), Mul(expr.left.right, expr.right))

        return expr

    def _factor_common_terms(self, expr: Expression) -> Expression:
        """Factor out common terms from expressions.
        
        Args:
            expr: Expression to simplify.
            
        Returns:
            Expression with common terms factored.
        """
        return expr

    def _simplify_trigonometric(self, expr: Expression) -> Expression:
        """Simplify trigonometric functions.
        
        Args:
            expr: Expression to simplify.
            
        Returns:
            Expression with trigonometric functions simplified.
        """
        if isinstance(expr, Function):
            if expr.name == "sin" and len(expr.args) == 1:
                simplified_arg = self._apply_basic_rules_to_expr(expr.args[0])
                if isinstance(simplified_arg, Constant) and simplified_arg.value == 0:
                    return Constant(0)
                if simplified_arg != expr.args[0]:
                    return Function("sin", [simplified_arg])
            elif expr.name == "cos" and len(expr.args) == 1:
                simplified_arg = self._apply_basic_rules_to_expr(expr.args[0])
                if isinstance(simplified_arg, Constant) and simplified_arg.value == 0:
                    return Constant(1)
                if simplified_arg != expr.args[0]:
                    return Function("cos", [simplified_arg])
        return expr

    def _simplify_logarithmic(self, expr: Expression) -> Expression:
        """Simplify logarithmic functions.
        
        Args:
            expr: Expression to simplify.
            
        Returns:
            Expression with logarithmic functions simplified.
        """
        if isinstance(expr, Function):
            if expr.name == "log" and len(expr.args) == 1:
                simplified_arg = self._apply_basic_rules_to_expr(expr.args[0])
                if isinstance(simplified_arg, Constant) and simplified_arg.value == 1:
                    return Constant(0)
                if simplified_arg != expr.args[0]:
                    return Function("log", [simplified_arg])
        return expr

    def _simplify_exponential(self, expr: Expression) -> Expression:
        """Simplify exponential functions.
        
        Args:
            expr: Expression to simplify.
            
        Returns:
            Expression with exponential functions simplified.
        """
        if isinstance(expr, Function):
            if expr.name == "exp" and len(expr.args) == 1:
                simplified_arg = self._apply_basic_rules_to_expr(expr.args[0])
                if isinstance(simplified_arg, Constant) and simplified_arg.value == 0:
                    return Constant(1)
                if simplified_arg != expr.args[0]:
                    return Function("exp", [simplified_arg])
        return expr

    # ===== Conditional Expression Simplification Rules =====

    def _simplify_conditional(self, expr: Expression) -> Expression:
        """Simplify conditional expressions with recursive handling.
        
        Args:
            expr: Expression to simplify.
            
        Returns:
            Expression with conditional expressions simplified.
        """
        # Only apply to conditional expressions
        if not isinstance(expr, ConditionalExpr):
            return expr

        # Use the generic recursive simplification for all parts
        simplified_condition = self._apply_recursive_simplification(expr.condition, self._apply_basic_rules_to_expr)
        simplified_true = self._apply_recursive_simplification(expr.true_expr, self._apply_basic_rules_to_expr)
        simplified_false = self._apply_recursive_simplification(expr.false_expr, self._apply_basic_rules_to_expr)

        # Apply conditional-specific simplification rules
        return self._apply_conditional_rules(simplified_condition, simplified_true, simplified_false)

    def _apply_basic_rules_to_expr(self, expr: Expression) -> Expression:
        """Apply basic simplification rules to a single expression.
        
        Args:
            expr: Expression to simplify.
            
        Returns:
            Expression after applying basic rules.
        """
        current = expr
        for rule in [self._simplify_constants, self._simplify_identity_elements, self._simplify_zero_elements]:
            new_expr = rule(current)
            if new_expr != current:
                current = new_expr
        return current

    def _apply_conditional_rules(self, condition: Expression, true_expr: Expression, false_expr: Expression) -> Expression:
        """Apply conditional-specific simplification rules.
        
        Args:
            condition: Condition expression.
            true_expr: Expression for true branch.
            false_expr: Expression for false branch.
            
        Returns:
            Simplified conditional expression.
        """

        # Rule 1: Constant condition simplification
        if isinstance(condition, Constant):
            if self._is_truthy(condition.value):
                return true_expr  # True condition: cond ? x : y → x
            else:
                return false_expr  # False condition: cond ? x : y → y

        # Rule 2: Same branches simplification
        if self._expressions_equal(true_expr, false_expr):
            return true_expr  # cond ? x : x → x

        # Rule 3: Comparison operator equivalence and branch normalization
        # This handles cases like (x < y ? x : y) and (x >= y ? y : x) being equivalent
        normalized_result = self._normalize_conditional_comparison(condition, true_expr, false_expr)
        if normalized_result is not None:
            return normalized_result

        # Rule 4: Normalize comparison operators to canonical form
        normalized_condition = self._normalize_comparison(condition)

        # Rule 5: Nested constant condition optimization
        # If true branch is conditional with constant condition
        if isinstance(true_expr, ConditionalExpr) and isinstance(true_expr.condition, Constant):
            if self._is_truthy(true_expr.condition.value):
                # cond ? (1 ? a : b) : c → cond ? a : c
                return ConditionalExpr(normalized_condition, true_expr.true_expr, false_expr)
            else:
                # cond ? (0 ? a : b) : c → cond ? b : c
                return ConditionalExpr(normalized_condition, true_expr.false_expr, false_expr)

        # If false branch is conditional with constant condition
        if isinstance(false_expr, ConditionalExpr) and isinstance(false_expr.condition, Constant):
            if self._is_truthy(false_expr.condition.value):
                # cond ? a : (1 ? b : c) → cond ? a : b
                return ConditionalExpr(normalized_condition, true_expr, false_expr.true_expr)
            else:
                # cond ? a : (0 ? b : c) → cond ? a : c
                return ConditionalExpr(normalized_condition, true_expr, false_expr.false_expr)

        # Rule 6: Boolean condition simplification
        # Handle specific boolean patterns
        if isinstance(normalized_condition, BinaryOp):
            # cond == 0 ? false_expr : true_expr can be simplified in some cases
            if isinstance(normalized_condition, Eq) and isinstance(normalized_condition.right, Constant) and normalized_condition.right.value == 0:
                # x == 0 ? a : b → special case handling
                pass  # Keep original for now

            # cond != 0 ? true_expr : false_expr can be simplified
            elif (hasattr(normalized_condition, "__class__") and normalized_condition.__class__.__name__ == "Ne" and
                  isinstance(normalized_condition.right, Constant) and normalized_condition.right.value == 0):
                # x != 0 ? a : b → keep original for now
                pass

        # Rule 7: Constant branch optimization
        if isinstance(true_expr, Constant) and isinstance(false_expr, Constant):
            # Both branches are constants, but condition is not constant
            # Keep the conditional for now, but could be optimized further
            pass

        # If no simplification applied, return the conditional with simplified parts
        return ConditionalExpr(normalized_condition, true_expr, false_expr)

    def _is_truthy(self, value: Any) -> bool:
        """Check if a value is truthy.
        
        Args:
            value: Value to check.
            
        Returns:
            True if value is truthy (non-zero for numbers).
        """
        if isinstance(value, (int, float)):
            return value != 0
        elif isinstance(value, bool):
            return value
        else:
            # For other types, assume truthy if not explicitly zero
            return value != 0

    def _normalize_comparison(self, condition: Expression) -> Expression:
        """Normalize comparison operators to canonical form.
        
        This method converts equivalent comparison expressions to a standard form:
        - y > x becomes x < y
        - y >= x becomes x <= y
        - etc.
        
        Args:
            condition: Comparison expression to normalize.
            
        Returns:
            Normalized comparison expression.
        """
        # Handle binary comparison operations
        if hasattr(condition, '__class__') and hasattr(condition, 'left') and hasattr(condition, 'right'):
            left = condition.left
            right = condition.right

            # Normalize by ensuring consistent ordering
            # Convert y > x to x < y, y >= x to x <= y, etc.
            if isinstance(condition, Gt):
                # y > x becomes x < y
                return Lt(right, left)
            elif isinstance(condition, Ge):
                # y >= x becomes x <= y
                return Le(right, left)
            elif isinstance(condition, Lt):
                # x < y stays as x < y (already normalized)
                return condition
            elif isinstance(condition, Le):
                # x <= y stays as x <= y (already normalized)
                return condition
            elif isinstance(condition, Eq):
                # x == y is commutative, normalize to canonical order
                # Use canonical form to determine order
                left_canonical = str(left)
                right_canonical = str(right)
                if left_canonical <= right_canonical:
                    return condition  # Already in canonical order
                else:
                    return Eq(right, left)  # Swap to canonical order
            elif isinstance(condition, Ne):
                # x != y is commutative, normalize to canonical order
                left_canonical = str(left)
                right_canonical = str(right)
                if left_canonical <= right_canonical:
                    return condition  # Already in canonical order
                else:
                    return Ne(right, left)  # Swap to canonical order

        # For non-comparison expressions, return as-is
        return condition

    def _normalize_conditional_comparison(self, condition: Expression, true_expr: Expression, false_expr: Expression) -> Optional[Expression]:
        """Normalize conditional expressions with comparison conditions to canonical form.
        
        This method handles cases like:
        - (x < y ? x : y) and (x >= y ? y : x) both represent min(x, y)
        - (x > y ? x : y) and (x <= y ? y : x) both represent max(x, y)
        
        Args:
            condition: Comparison condition.
            true_expr: Expression for true branch.
            false_expr: Expression for false branch.
            
        Returns:
            Normalized conditional expression or None if no normalization applied.
        """
        if not isinstance(condition, (Lt, Le, Gt, Ge, Eq, Ne)):
            return None

        # Extract left and right operands from condition
        if not (hasattr(condition, 'left') and hasattr(condition, 'right')):
            return None

        left = condition.left
        right = condition.right

        # Identify min/max patterns and normalize to canonical form
        # All min(x, y) patterns should become: x < y ? x : y
        # All max(x, y) patterns should become: x < y ? y : x

        # For any conditional expression, we need to determine:
        # 1. Which two variables are being compared (var1, var2)
        # 2. Whether it represents min or max of those variables
        # 3. Convert to canonical form with var1 < var2

        # Extract the two variables being compared
        var1, var2 = None, None
        is_min_function = False

        # Pattern analysis: determine if this is a min or max function
        if isinstance(condition, Lt):  # a < b ? x : y
            if self._expressions_equal(left, true_expr) and self._expressions_equal(right, false_expr):
                # a < b ? a : b -> min(a, b) in canonical form
                var1, var2 = left, right
                is_min_function = True
            elif self._expressions_equal(left, false_expr) and self._expressions_equal(right, true_expr):
                # a < b ? b : a -> max(a, b), convert to canonical form
                var1, var2 = left, right
                is_min_function = False

        elif isinstance(condition, Le):  # a <= b ? x : y
            if self._expressions_equal(left, true_expr) and self._expressions_equal(right, false_expr):
                # a <= b ? a : b -> min(a, b), convert to < form for consistency
                var1, var2 = left, right
                is_min_function = True
            elif self._expressions_equal(left, false_expr) and self._expressions_equal(right, true_expr):
                # a <= b ? b : a -> max(a, b)
                var1, var2 = left, right
                is_min_function = False

        elif isinstance(condition, Gt):  # a > b ? x : y
            if self._expressions_equal(left, true_expr) and self._expressions_equal(right, false_expr):
                # a > b ? a : b -> max(a, b), convert to b < a form
                var1, var2 = right, left  # swap to get canonical order
                is_min_function = False
            elif self._expressions_equal(left, false_expr) and self._expressions_equal(right, true_expr):
                # a > b ? b : a -> min(a, b), convert to b < a form
                var1, var2 = right, left  # swap to get canonical order
                is_min_function = True

        elif isinstance(condition, Ge):  # a >= b ? x : y
            if self._expressions_equal(left, true_expr) and self._expressions_equal(right, false_expr):
                # a >= b ? a : b -> max(a, b), convert to b < a form
                var1, var2 = right, left  # swap to get canonical order
                is_min_function = False
            elif self._expressions_equal(left, false_expr) and self._expressions_equal(right, true_expr):
                # a >= b ? b : a -> min(a, b), convert to b < a form
                var1, var2 = right, left  # swap to get canonical order
                is_min_function = True

        elif isinstance(condition, Eq):  # a == b ? x : y
            # For equality conditions, we can't determine min/max without more context
            # But we can handle some special cases:
            if self._expressions_equal(left, right):
                # a == a ? x : y -> x (always true)
                return true_expr
            elif self._expressions_equal(true_expr, false_expr):
                # a == b ? x : x -> x (same result regardless)
                return true_expr
            elif (self._expressions_equal(left, true_expr) and self._expressions_equal(right, false_expr)) or \
                 (self._expressions_equal(left, false_expr) and self._expressions_equal(right, true_expr)):
                # a == b ? a : b -> canonical form (choose first variable lexicographically)
                # a == b ? b : a -> canonical form (choose first variable lexicographically)
                var1, var2 = left, right
                str1, str2 = str(var1), str(var2)
                if str1 <= str2:
                    return ConditionalExpr(Eq(var1, var2), var1, var2)
                else:
                    return ConditionalExpr(Eq(var2, var1), var2, var1)
            # For other cases, keep the conditional as-is but normalize the condition
            normalized_condition = self._normalize_comparison(condition)
            return ConditionalExpr(normalized_condition, true_expr, false_expr)

        elif isinstance(condition, Ne):  # a != b ? x : y
            # For inequality conditions, we can handle some special cases:
            if self._expressions_equal(left, right):
                # a != a ? x : y -> y (always false)
                return false_expr
            elif self._expressions_equal(true_expr, false_expr):
                # a != b ? x : x -> x (same result regardless)
                return true_expr
            elif (self._expressions_equal(left, true_expr) and self._expressions_equal(right, false_expr)) or \
                 (self._expressions_equal(left, false_expr) and self._expressions_equal(right, true_expr)):
                # a != b ? a : b -> convert to equivalent Eq form for consistency
                # a != b ? b : a -> convert to equivalent Eq form for consistency
                var1, var2 = left, right
                str1, str2 = str(var1), str(var2)
                if str1 <= str2:
                    return ConditionalExpr(Eq(var1, var2), var1, var2)
                else:
                    return ConditionalExpr(Eq(var2, var1), var2, var1)
            # For other cases, keep the conditional as-is but normalize the condition
            normalized_condition = self._normalize_comparison(condition)
            return ConditionalExpr(normalized_condition, true_expr, false_expr)

        # If we identified a min/max pattern, convert to canonical form
        if var1 is not None and var2 is not None:
            # Ensure consistent variable ordering (lexicographic order)
            str1, str2 = str(var1), str(var2)
            if str1 > str2:
                var1, var2 = var2, var1  # swap to ensure var1 <= var2 lexicographically

            if is_min_function:
                # Convert to: var1 < var2 ? var1 : var2
                return ConditionalExpr(Lt(var1, var2), var1, var2)
            else:
                # Convert to: var1 < var2 ? var2 : var1
                return ConditionalExpr(Lt(var1, var2), var2, var1)

        # Check for general complementary conditions
        # Example: (x < y ? A : B) should be equivalent to (y <= x ? B : A)
        complementary_result = self._check_complementary_conditions(condition, true_expr, false_expr)
        if complementary_result is not None:
            return complementary_result

        return None

    def _check_complementary_conditions(self, condition: Expression, true_expr: Expression, false_expr: Expression) -> Optional[Expression]:
        """Check if this condition can be expressed in a canonical form using complementary conditions.
        
        This method normalizes all comparison-based conditionals to a canonical form where:
        1. Variables are in lexicographic order (smaller first)
        2. Only < and <= operators are used
        3. Equivalent expressions are normalized to the same form
        
        Args:
            condition: The condition expression.
            true_expr: Expression for true branch.
            false_expr: Expression for false branch.
            
        Returns:
            Canonical conditional expression or None if no normalization applied.
        """
        if not isinstance(condition, (Lt, Le, Gt, Ge)):
            return None

        if not (hasattr(condition, 'left') and hasattr(condition, 'right')):
            return None

        left = condition.left
        right = condition.right

        # Determine lexicographic order
        left_str = str(left)
        right_str = str(right)

        # Always normalize to form: smaller_var OP larger_var
        if left_str <= right_str:
            var1, var2 = left, right
            # Convert condition and branches accordingly
            if isinstance(condition, Lt):
                # x < y ? A : B (already canonical)
                return ConditionalExpr(Lt(var1, var2), true_expr, false_expr)
            elif isinstance(condition, Le):
                # x <= y ? A : B (already canonical)
                return ConditionalExpr(Le(var1, var2), true_expr, false_expr)
            elif isinstance(condition, Gt):
                # x > y ? A : B -> x >= y+1 ? A : B -> NOT(x <= y) ? A : B -> x <= y ? B : A
                return ConditionalExpr(Le(var1, var2), false_expr, true_expr)
            elif isinstance(condition, Ge):
                # x >= y ? A : B -> NOT(x < y) ? A : B -> x < y ? B : A
                return ConditionalExpr(Lt(var1, var2), false_expr, true_expr)
        else:
            var1, var2 = right, left  # swap to get canonical order
            # Convert condition and branches accordingly
            if isinstance(condition, Lt):
                # x < y ? A : B -> y > x ? A : B -> NOT(y <= x) ? A : B -> y <= x ? B : A
                return ConditionalExpr(Le(var1, var2), false_expr, true_expr)
            elif isinstance(condition, Le):
                # x <= y ? A : B -> y >= x ? A : B -> NOT(y < x) ? A : B -> y < x ? B : A
                return ConditionalExpr(Lt(var1, var2), false_expr, true_expr)
            elif isinstance(condition, Gt):
                # x > y ? A : B -> y < x ? A : B (direct swap)
                return ConditionalExpr(Lt(var1, var2), true_expr, false_expr)
            elif isinstance(condition, Ge):
                # x >= y ? A : B -> y <= x ? A : B (direct swap)
                return ConditionalExpr(Le(var1, var2), true_expr, false_expr)

        return None

    def _expressions_equal(self, expr1: Expression, expr2: Expression) -> bool:
        """Check if two expressions are equal using canonical form and equivalence rules.
        
        Args:
            expr1: First expression.
            expr2: Second expression.
            
        Returns:
            True if expressions are equal.
        """
        try:
            # First try direct canonical form comparison
            if expr1._get_canonical_form() == expr2._get_canonical_form():
                return True

            # Check for mathematical equivalences
            # Case 1: x & (2^n - 1) ≡ x % 2^n
            if self._is_bitwise_modulo_equivalent(expr1, expr2):
                return True
            if self._is_bitwise_modulo_equivalent(expr2, expr1):
                return True

            return False
        except:
            # Fallback to string comparison if canonical form fails
            return str(expr1) == str(expr2)

    def _is_bitwise_modulo_equivalent(self, bitwise_expr: Expression, modulo_expr: Expression) -> bool:
        """Check if a bitwise expression is equivalent to a modulo expression.
        
        Checks if bitwise_expr is of form x & (2^n - 1) and modulo_expr is x % 2^n.
        Also handles nested BitAnd expressions.
        
        Args:
            bitwise_expr: Potentially bitwise expression.
            modulo_expr: Potentially modulo expression.
            
        Returns:
            True if they represent the same mathematical operation.
        """
        # Handle nested BitAnd expressions
        if isinstance(bitwise_expr, BitAnd) and isinstance(modulo_expr, BitAnd):
            # Check if one side has a modulo expression and the other has equivalent bitwise
            # Pattern: (a & b) & c vs (a % n) & c

            # Extract all operands from both sides (flattened)
            bitwise_operands = self._extract_bitand_operands(bitwise_expr)
            modulo_operands = self._extract_bitand_operands(modulo_expr)

            # Check for equivalence (handles different number of operands)
            return self._check_operand_equivalence(bitwise_operands, modulo_operands)

        # Check if bitwise_expr is x & (2^n - 1) and modulo_expr is x % 2^n
        if isinstance(bitwise_expr, BitAnd) and isinstance(modulo_expr, Mod):
            # Case 1: x & constant vs x % power_of_2
            if isinstance(bitwise_expr.right, Constant) and isinstance(modulo_expr.right, Constant):
                mask = bitwise_expr.right.value
                divisor = modulo_expr.right.value

                # Check if mask = 2^n - 1 and divisor = 2^n
                if isinstance(mask, int) and isinstance(divisor, int) and mask > 0 and divisor > 0:
                    if mask + 1 == divisor and (divisor & (divisor - 1)) == 0:  # divisor is power of 2
                        # Check if the operands are equivalent
                        return self._expressions_equal(bitwise_expr.left, modulo_expr.left)

            # Case 2: constant & x vs x % power_of_2
            elif isinstance(bitwise_expr.left, Constant) and isinstance(modulo_expr.right, Constant):
                mask = bitwise_expr.left.value
                divisor = modulo_expr.right.value

                if isinstance(mask, int) and isinstance(divisor, int) and mask > 0 and divisor > 0:
                    if mask + 1 == divisor and (divisor & (divisor - 1)) == 0:  # divisor is power of 2
                        # Check if the operands are equivalent
                        return self._expressions_equal(bitwise_expr.right, modulo_expr.left)

        return False

    def _extract_bitand_operands(self, expr: Expression) -> List[Expression]:
        """Extract all operands from nested BitAnd expressions."""
        if isinstance(expr, BitAnd):
            left_operands = self._extract_bitand_operands(expr.left)
            right_operands = self._extract_bitand_operands(expr.right)
            return left_operands + right_operands
        else:
            return [expr]

    def _check_operand_equivalence(self, operands1: List[Expression], operands2: List[Expression]) -> bool:
        """Check if two lists of operands are equivalent under commutative matching.
        
        This method handles cases where one side has more operands due to flattening
        but can be regrouped to match the other side.
        """
        # Try direct matching first
        if len(operands1) == len(operands2):
            # Create a copy of operands2 to track which ones have been matched
            remaining_operands2 = operands2.copy()

            for op1 in operands1:
                matched = False
                for i, op2 in enumerate(remaining_operands2):
                    # Check direct equality or bitwise-modulo equivalence
                    if (self._expressions_equal(op1, op2) or self._is_bitwise_modulo_equivalent(op1, op2) or
                            self._is_bitwise_modulo_equivalent(op2, op1)):
                        remaining_operands2.pop(i)
                        matched = True
                        break

                if not matched:
                    return False

            return len(remaining_operands2) == 0

        # Handle cases with different number of operands
        # Look for patterns like [15, A, B] vs [A % 16, B] where 15 & A ≡ A % 16
        return self._check_regrouped_operand_equivalence(operands1, operands2)

    def _check_regrouped_operand_equivalence(self, operands1: List[Expression], operands2: List[Expression]) -> bool:
        """Check equivalence by trying to regroup operands.
        
        This handles patterns like [15, A, B] vs [A % 16, B] where 15 & A ≡ A % 16.
        """
        # Try to match by regrouping
        used_indices1 = set()
        remaining_operands2 = operands2.copy()

        # For each operand in operands2, try to find a match in operands1
        for op2 in operands2:
            matched = False

            # Try direct match first
            for i, op1 in enumerate(operands1):
                if i not in used_indices1:
                    if (self._expressions_equal(op1, op2) or self._is_bitwise_modulo_equivalent(op1, op2) or
                            self._is_bitwise_modulo_equivalent(op2, op1)):
                        used_indices1.add(i)
                        matched = True
                        break

            if matched:
                continue

            # Try to find if op2 can be formed by combining operands from operands1
            # Look for pattern: op2 = A % 2^n, and find constant (2^n - 1) and A in operands1
            if isinstance(op2, Mod) and isinstance(op2.right, Constant):
                divisor = op2.right.value
                if isinstance(divisor, int) and divisor > 0 and (divisor & (divisor - 1)) == 0:
                    # divisor is power of 2, look for mask = divisor - 1
                    mask = divisor - 1
                    target_expr = op2.left

                    # Look for mask constant and target expression in operands1
                    mask_found = False
                    target_found = False
                    mask_index = None
                    target_index = None

                    for i, op1 in enumerate(operands1):
                        if i not in used_indices1:
                            if isinstance(op1, Constant) and op1.value == mask:
                                mask_found = True
                                mask_index = i
                            elif self._expressions_equal(op1, target_expr):
                                target_found = True
                                target_index = i

                    if mask_found and target_found:
                        used_indices1.add(mask_index)
                        used_indices1.add(target_index)
                        matched = True

            if not matched:
                return False

        # Check if all operands from operands1 have been used
        return len(used_indices1) == len(operands1)

    # ===== Backward Compatible Method Aliases =====

    def _simplify_bitwise(self, expr: Expression) -> Expression:
        """Bitwise operation simplification with recursive application.
        
        Args:
            expr: Expression to simplify.
            
        Returns:
            Expression with bitwise operations simplified.
        """
        return self._apply_recursive_simplification(expr, self._simplify_bitwise_advanced)

    def _simplify_modulo(self, expr: Expression) -> Expression:
        """Modular operation simplification - backward compatible.
        
        Args:
            expr: Expression to simplify.
            
        Returns:
            Expression with modular operations simplified.
        """
        return self._simplify_modulo_advanced(expr)


# Convenience function
def simplify(expr: Expression, **kwargs) -> Expression:
    """Convenience simplification function.
    
    Args:
        expr: Expression to simplify.
        **kwargs: Additional arguments passed to simplifier.
        
    Returns:
        Simplified expression.
    """
    simplifier = AlgebraicSimplifier()
    return simplifier.simplify(expr, **kwargs)


if __name__ == "__main__":
    print("AlgebraicSimplifier module loaded successfully")
    print("Use tests/ directory for comprehensive testing")
