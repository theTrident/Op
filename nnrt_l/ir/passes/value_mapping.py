"""Value Mapping for IR Lowering.

This module provides MLIR-style Value mapping for IR lowering passes.

The ValueMapping class maintains a mapping from High-IR Values to KL Values,
following MLIR's IRMapping pattern. This provides a non-invasive way to track
value correspondences during lowering without modifying the High-IR objects.

See: https://mlir.llvm.org/doxygen/classmlir_1_1IRMapping.html
"""

from typing import Dict, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from ..value import Value


class ValueMapping:
    """MLIR-style Value Mapping for IR lowering.

    This class maintains a mapping from High-IR Values to KL Values during
    the lowering process. Unlike the previous approach of storing kl_value
    directly on High-IR Value objects (invasive), this provides a clean
    separation between IR levels.

    Design:
    - Uses id(value) as keys to avoid issues with value equality
    - Keeps references to High-IR Values to prevent garbage collection
    - Provides dump() for debugging the mapping state

    Usage:
        mapping = ValueMapping()

        # During lowering, map High-IR value to KL value
        mapping.map(high_ir_value, kl_value)

        # Later, lookup the KL value
        kl_value = mapping.lookup(high_ir_value)
        if kl_value is not None:
            # Use existing KL value
            ...
        else:
            # Create new KL value
            ...

    Attributes:
        _forward: Mapping from id(high_ir_value) to kl_value
        _high_ir_refs: Keeps High-IR Values alive to preserve id() validity
    """

    def __init__(self):
        """Initialize an empty ValueMapping."""
        self._forward: Dict[int, 'Value'] = {}
        self._high_ir_refs: Dict[int, 'Value'] = {}

    def map(self, from_value: 'Value', to_value: 'Value') -> None:
        """Establish a mapping from High-IR Value to KL Value.

        Args:
            from_value: The High-IR Value (source)
            to_value: The KL Value (target)
        """
        key = id(from_value)
        self._forward[key] = to_value
        self._high_ir_refs[key] = from_value

    def lookup(self, value: 'Value') -> Optional['Value']:
        """Look up the KL Value corresponding to a High-IR Value.

        Args:
            value: The High-IR Value to look up

        Returns:
            The corresponding KL Value, or None if not mapped
        """
        return self._forward.get(id(value))

    def lookup_or_default(self, value: 'Value', default: 'Value') -> 'Value':
        """Look up the KL Value or return a default.

        Args:
            value: The High-IR Value to look up
            default: The default value to return if not mapped

        Returns:
            The corresponding KL Value, or the default if not mapped
        """
        result = self._forward.get(id(value))
        return result if result is not None else default

    def contains(self, value: 'Value') -> bool:
        """Check if a High-IR Value has been mapped.

        Args:
            value: The High-IR Value to check

        Returns:
            True if the value has a mapping, False otherwise
        """
        return id(value) in self._forward

    def erase(self, value: 'Value') -> bool:
        """Remove a mapping for a High-IR Value.

        Args:
            value: The High-IR Value whose mapping should be removed

        Returns:
            True if a mapping was removed, False if no mapping existed
        """
        key = id(value)
        if key in self._forward:
            del self._forward[key]
            del self._high_ir_refs[key]
            return True
        return False

    def clear(self) -> None:
        """Remove all mappings."""
        self._forward.clear()
        self._high_ir_refs.clear()

    def __len__(self) -> int:
        """Return the number of mappings."""
        return len(self._forward)

    def __contains__(self, value: 'Value') -> bool:
        """Support 'in' operator."""
        return self.contains(value)

    def dump(self) -> str:
        """Generate a debug dump of all mappings.

        Returns:
            A human-readable string showing all High-IR → KL mappings
        """
        if not self._forward:
            return "ValueMapping (empty)"

        lines = [f"ValueMapping ({len(self)} entries):"]
        for high_id, kl_value in self._forward.items():
            high = self._high_ir_refs.get(high_id)
            high_name = getattr(high, 'name', '<unknown>') if high else '<gc>'
            kl_name = getattr(kl_value, 'name', '<unknown>') if kl_value else '<none>'
            lines.append(f"  %{high_name} -> %{kl_name}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        """Return a brief representation."""
        return f"<ValueMapping with {len(self)} entries>"
