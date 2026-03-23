from enum import Enum, auto
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import re


class RemapPattern(Enum):
    """Remapping pattern enumeration"""
    IDENTITY = auto()  # Identity mapping: no change
    PURE_PERMUTE = auto()  # Pure permutation: only position changes
    PURE_TILING = auto()  # Pure tiling: only case changes (A<->a, B<->b, etc.)
    PERMUTE_TILING = auto()  # Permutation + tiling: both position and character changes
    INVALID = auto()  # Invalid pattern


@dataclass
class RemapAnalysis:
    """Remapping analysis result"""
    pattern: RemapPattern
    original: str
    target: str
    permutation: Optional[List[int]] = None
    tiling_map: Optional[Dict[str, str]] = None
    tiling_dimensions: Optional[List[int]] = None
    changes: Optional[List[Dict]] = None
    error: str = ""


class RemapPatternAnalyzer:

    def __init__(self):
        self.pattern_descriptions = {
            RemapPattern.IDENTITY: "Identity Mapping",
            RemapPattern.PURE_PERMUTE: "Pure Permutation",
            RemapPattern.PURE_TILING: "Pure Tiling (Case Changes)",
            RemapPattern.PERMUTE_TILING: "Permutation + Tiling",
            RemapPattern.INVALID: "Invalid Pattern"
        }

    def analyze(self, input_text: str) -> RemapAnalysis:
        """Analyze remapping pattern with input validation"""
        # Parse input
        parsed = self._parse_input(input_text)
        if not parsed:
            return RemapAnalysis(pattern=RemapPattern.INVALID, original="", target="", error="Input format error: must contain '->'")
            
        original, target = parsed

        # Length check
        if len(original) != len(target):
            return RemapAnalysis(pattern=RemapPattern.INVALID,
                                 original=original,
                                 target=target,
                                 error=f"Length mismatch: {len(original)} vs {len(target)}")

        # Character validation
        char_validation = self._validate_characters(original, target)
        if not char_validation['valid']:
            return RemapAnalysis(pattern=RemapPattern.INVALID, original=original, target=target, error=char_validation['error'])

        # Dimension uniqueness validation
        dimension_validation = self._validate_dimensions(original, target)
        if not dimension_validation['valid']:
            return RemapAnalysis(pattern=RemapPattern.INVALID, original=original, target=target, error=dimension_validation['error'])

        # Analyze specific pattern
        return self._classify_pattern(original, target)

    def _parse_input(self, text: str) -> Optional[Tuple[str, str]]:
        """Parse input text"""
        separators = ['->', '=>', '→']
        text = text.strip()

        # Handle empty string case - treat as identity mapping
        if not text:
            return ("", "")

        for sep in separators:
            if sep in text:
                parts = text.split(sep, 1)
                if len(parts) == 2:
                    original = parts[0].strip()
                    target = parts[1].strip()

                    # Handle cases where one or both sides are empty after splitting
                    # Treat empty->empty as identity
                    if not original and not target:
                        return ("", "")

                    return original, target
        return None

    def _validate_characters(self, original: str, target: str) -> Dict[str, any]:
        """Validate that characters only contain letters and underscores"""
        # Handle empty strings - they are valid for identity mapping
        if not original and not target:
            return {'valid': True, 'error': ''}

        # Allowed characters: letters and underscores
        allowed_pattern = re.compile(r'^[a-zA-Z_]+$')

        # Check original string
        if original and not allowed_pattern.match(original):
            invalid_chars = set(char for char in original if not re.match(r'[a-zA-Z_]', char))
            return {
                'valid':
                    False,
                'error':
                    f"Original string contains invalid characters: {sorted(invalid_chars)}. Only letters (a-z, A-Z) and underscore (_) are allowed."
            }

        # Check target string
        if target and not allowed_pattern.match(target):
            invalid_chars = set(char for char in target if not re.match(r'[a-zA-Z_]', char))
            return {
                'valid':
                    False,
                'error':
                    f"Target string contains invalid characters: {sorted(invalid_chars)}. Only letters (a-z, A-Z) and underscore (_) are allowed."
            }

        return {'valid': True, 'error': ''}

    def _normalize_char(self, char: str) -> str:
        """Normalize character to lowercase for dimension uniqueness check"""
        return char.lower()

    def _validate_dimensions(self, original: str, target: str) -> Dict[str, any]:
        """Validate that each dimension uses a different letter"""
        # Handle empty strings - they are valid for identity mapping
        if not original and not target:
            return {'valid': True, 'error': ''}

        # Check dimension uniqueness in original string
        original_normalized = [self._normalize_char(char) for char in original]
        original_unique = set(original_normalized)

        if len(original_unique) != len(original):
            # Find duplicate dimensions
            from collections import Counter
            char_counts = Counter(original_normalized)
            duplicates = [char for char, count in char_counts.items() if count > 1]
            return {'valid': False, 'error': f"Original string has duplicate dimensions: {duplicates}. Each dimension must use a different letter."}

        # Check dimension uniqueness in target string
        target_normalized = [self._normalize_char(char) for char in target]
        target_unique = set(target_normalized)

        if len(target_unique) != len(target):
            # Find duplicate dimensions
            from collections import Counter
            char_counts = Counter(target_normalized)
            duplicates = [char for char, count in char_counts.items() if count > 1]
            return {'valid': False, 'error': f"Target string has duplicate dimensions: {duplicates}. Each dimension must use a different letter."}

        # Check if both strings use the same dimension set
        if original_unique != target_unique:
            missing_in_target = original_unique - target_unique
            extra_in_target = target_unique - original_unique
            error_parts = []

            if missing_in_target:
                error_parts.append(f"Missing dimensions in target: {sorted(missing_in_target)}")
            if extra_in_target:
                error_parts.append(f"Extra dimensions in target: {sorted(extra_in_target)}")

            return {'valid': False, 'error': f"Dimension mismatch: {'; '.join(error_parts)}"}

        return {'valid': True, 'error': ''}

    def _is_case_variant(self, char1: str, char2: str) -> bool:
        """Check if two characters are case variants"""
        if char1 == char2:
            return True
        return char1.lower() == char2.lower() and char1 != char2

    def _classify_pattern(self, original: str, target: str) -> RemapAnalysis:
        """Classify pattern based on new tiling definition"""
        # 1. Identity mapping
        if original == target:
            return RemapAnalysis(pattern=RemapPattern.IDENTITY, original=original, target=target)

        # 2. Check for pure permutation (same character set)
        if sorted(original) == sorted(target):
            permutation = self._find_permutation(original, target)
            return RemapAnalysis(pattern=RemapPattern.PURE_PERMUTE, original=original, target=target, permutation=permutation)

        # 3. Check for pure tiling (only case changes, same positions)
        elif self._is_pure_case_tiling(original, target):
            tiling_info = self._analyze_tiling(original, target)
            return RemapAnalysis(pattern=RemapPattern.PURE_TILING,
                                 original=original,
                                 target=target,
                                 tiling_map=tiling_info['tiling_map'],
                                 tiling_dimensions=tiling_info['dimensions'],
                                 changes=tiling_info['changes'])

        # 4. Other cases are permutation + tiling
        else:
            tiling_info = self._analyze_tiling(original, target)
            return RemapAnalysis(pattern=RemapPattern.PERMUTE_TILING,
                                 original=original,
                                 target=target,
                                 tiling_map=tiling_info['tiling_map'],
                                 tiling_dimensions=tiling_info['dimensions'],
                                 changes=tiling_info['changes'])

    def _is_pure_case_tiling(self, original: str, target: str) -> bool:
        """Check if transformation is pure case tiling (same positions, only case changes)"""
        for i in range(len(original)):
            if not self._is_case_variant(original[i], target[i]):
                return False
        return True

    def _find_permutation(self, original: str, target: str) -> List[int]:
        """Find permutation mapping"""
        from collections import defaultdict

        # Build position lists for each character
        orig_positions = defaultdict(list)
        for i, char in enumerate(original):
            orig_positions[char].append(i)

        # Build permutation mapping
        permutation = []
        char_usage = defaultdict(int)

        for target_pos in range(len(target)):
            target_char = target[target_pos]
            usage_count = char_usage[target_char]

            # Find corresponding original position
            if target_char in orig_positions and usage_count < len(orig_positions[target_char]):
                orig_pos = orig_positions[target_char][usage_count]
                permutation.append(orig_pos)
                char_usage[target_char] += 1
            else:
                # This shouldn't happen if character sets are the same
                permutation.append(-1)  # Invalid position

        return permutation

    def _analyze_tiling(self, original: str, target: str) -> Dict:
        """Analyze character substitution (tiling) pattern"""
        changes = []
        tiling_map = {}
        tiling_positions = set()

        for i in range(len(original)):
            if original[i] != target[i]:
                changes.append({'position': i, 'from': original[i], 'to': target[i], 'is_case_change': self._is_case_variant(original[i], target[i])})
                # Build tiling map
                if original[i] not in tiling_map:
                    tiling_map[original[i]] = target[i]
                tiling_positions.add(i)

        # Generate dimension list: position indices where tiling occurs
        dimensions = sorted(list(tiling_positions))

        return {'changes': changes, 'tiling_map': tiling_map, 'dimensions': dimensions}


class Layout(Enum):
    """Enum representing different types of UI layouts.
    
    Note: Layout types define the arrangement and positioning behavior
    of UI elements within a container or view.
    
    Values:
        LINEAR: Linear layout for sequential arrangement.
        KMK16: Tensor Feature layout: (K // 16, M, 16).
        KBMK16: Tensor Feature layout which Batch is associated with M: (K // 16, B, M, 16)
        NKN16K16: Tensor Weight layout: (N // 16, K // 16, 16, 16)
        TNKNKN16K16: Tensor Weight layout: (T, tile_n_num, tile_k_num, N // tile_n_num // T // 16, K // tile_k_num //16, 16, 16)
        BMKM16: Tensor Feature layout which Batch is associated with Higher K: (B. M // 16. K, 16)
        BNKN16K16: Tensor Weight layout which Batch is associated with Higher N: (B, N // 16, K // 16, 16, 16)
        LAYOUT_M1: Vector Broadcast (M, N), (M, 1).
        LAYOUT_1N: Vector Broadcast (M, N), (1, N).
        MN: Vector input (M, N)
        Other: Other Layout
    """
    LINEAR = "linear"
    KMK16 = "KMK16"
    KMK1 = "KMK1"
    NMN16 = "NMN16"
    KBMK16 = "KBMK16"
    NKN16K16 = "NKN16K16"
    KNK16N16 = "KNK16N16"
    TNNKN16K16 = "TNNKN16K16"
    TNKNKN16K16 = "TNKNKN16K16"
    TNKNKN16K1 = "TNKNKN16K1"
    TNKNK = "TNKNK"
    BMKM16 = "BMKM16"
    BNKN16K16 = "BNKN16K16"
    LAYOUT_M1 = "LAYOUT_M1"
    LAYOUT_1N = "LAYOUT_1N"
    MN = "MN"
    BNMD = "BNMD"
    BMND = "NMND"
    BMN = 'BMN'
    OTHER = "OTHER"
    LAYOUT_MN = "LAYOUT_MN"
