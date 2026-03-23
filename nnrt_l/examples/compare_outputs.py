"""Compare NumPy backend outputs with ground truth files.

Usage:
    python compare_outputs.py --numpy_dir ./numpy_outputs --gt_dir ./gt_outputs
    python compare_outputs.py --numpy_dir ./numpy_outputs --gt_dir ./gt_outputs --tile_id 0
"""

import os
import argparse
import numpy as np


def compute_mse(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Mean Squared Error."""
    return np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)


def compute_cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Cosine Similarity."""
    a_flat = a.flatten().astype(np.float32)
    b_flat = b.flatten().astype(np.float32)

    dot_product = np.dot(a_flat, b_flat)
    norm_a = np.linalg.norm(a_flat)
    norm_b = np.linalg.norm(b_flat)

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_product / (norm_a * norm_b)


def compare_tile(numpy_file: str, gt_file: str, shape: tuple, dtype: str = 'float16'):
    """Compare a single tile's output with ground truth."""
    if not os.path.exists(numpy_file):
        return None, None, f"NumPy file not found: {numpy_file}"
    if not os.path.exists(gt_file):
        return None, None, f"GT file not found: {gt_file}"

    # Read data
    numpy_data = np.fromfile(numpy_file, dtype=dtype)
    gt_data = np.fromfile(gt_file, dtype=dtype)

    # Reshape if shape provided
    if shape:
        try:
            gt_data = gt_data.reshape(shape)
        except ValueError as e:
            return None, None, f"Cannot reshape GT data to {shape}: {e}"

    # Check sizes match
    if numpy_data.size != gt_data.size:
        return None, None, f"Size mismatch: numpy={numpy_data.size}, gt={gt_data.size}"

    # Flatten for comparison
    numpy_flat = numpy_data.flatten()
    gt_flat = gt_data.flatten()

    mse = compute_mse(numpy_flat, gt_flat)
    cos_sim = compute_cosine_similarity(numpy_flat, gt_flat)

    return mse, cos_sim, None


def main():
    parser = argparse.ArgumentParser(description='Compare NumPy backend outputs with ground truth')
    parser.add_argument('--numpy_dir', type=str, required=True, help='Directory containing NumPy output bin files')
    parser.add_argument('--gt_dir', type=str, required=True, help='Directory containing ground truth bin files')
    parser.add_argument('--tile_id', type=int, default=None, help='Specific tile ID to compare (default: all)')
    parser.add_argument('--num_tiles', type=int, default=52, help='Number of tiles (default: 52)')
    parser.add_argument('--shape', type=str, default='4,320,256', help='GT data shape per tile (default: 4,320,256)')
    parser.add_argument('--dtype', type=str, default='float16', help='Data type (default: float16)')
    parser.add_argument('--gt_pattern', type=str, default='output_gt_tile_{}.bin', help='GT filename pattern')
    parser.add_argument('--numpy_pattern', type=str, default='{}.bin', help='NumPy output filename pattern')

    args = parser.parse_args()

    # Parse shape
    shape = tuple(map(int, args.shape.split(','))) if args.shape else None

    print(f"NumPy dir: {args.numpy_dir}")
    print(f"GT dir: {args.gt_dir}")
    print(f"Shape per tile: {shape}")
    print(f"Dtype: {args.dtype}")
    print()

    # Determine tiles to compare
    if args.tile_id is not None:
        tile_ids = [args.tile_id]
    else:
        tile_ids = range(args.num_tiles)

    # Compare tiles
    results = []
    for tile_id in tile_ids:
        numpy_file = os.path.join(args.numpy_dir, args.numpy_pattern.format(tile_id))
        gt_file = os.path.join(args.gt_dir, args.gt_pattern.format(tile_id))

        mse, cos_sim, error = compare_tile(numpy_file, gt_file, shape, args.dtype)

        if error:
            print(f"Tile {tile_id}: {error}")
        else:
            results.append((tile_id, mse, cos_sim))
            status = "PASS" if cos_sim > 0.99 and mse < 1e-3 else "FAIL"
            print(f"Tile {tile_id:3d}: MSE={mse:.6e}, CosSim={cos_sim:.6f} [{status}]")

    # Summary
    if results:
        print()
        print("=" * 60)
        print("Summary:")
        mse_values = [r[1] for r in results]
        cos_values = [r[2] for r in results]
        print(f"  Tiles compared: {len(results)}")
        print(f"  MSE    - min: {min(mse_values):.6e}, max: {max(mse_values):.6e}, avg: {np.mean(mse_values):.6e}")
        print(f"  CosSim - min: {min(cos_values):.6f}, max: {max(cos_values):.6f}, avg: {np.mean(cos_values):.6f}")

        passed = sum(1 for _, mse, cos in results if cos > 0.99 and mse < 1e-3)
        print(f"  Passed: {passed}/{len(results)}")


if __name__ == "__main__":
    main()
