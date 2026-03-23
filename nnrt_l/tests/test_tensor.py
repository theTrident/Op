"""Tests for Tensor view operations."""

from nnrt_l import Tensor


def test_reshape():
    """Test tensor reshape operation."""
    t = Tensor((1, 4, 8)).reshape((1, 2, 2, 8))
    assert t.stride == [32, 16, 8, 1]
    t1 = Tensor((1, 2, 2, 8)).reshape((1, 4, 8))
    assert t1.stride == [32, 8, 1]


def test_transpose():
    """Test tensor transpose operation."""
    t = Tensor((1, 2, 3, 4, 5)).transpose((0, 3, 1, 2, 4))
    assert t.shape == [1, 4, 2, 3, 5]
    assert t.stride == [120, 5, 60, 20, 1]


def test_subview():
    """Test tensor subview operation."""
    t = Tensor((10, 20, 30)).subview((0, 10, 5), (10, 5, 10))
    assert t.offset == 305
    assert list(t.stride) == [600, 30, 1]
    assert list(t.shape) == [10, 5, 10]


def test_reinterpret_cast():
    """Test tensor reinterpret_cast operation."""
    t = Tensor((10, 20, 30))
    t1 = t.transpose((1, 0, 2))  # (20, 10, 30)
    t2 = t1.reinterpret_cast(0, (20, 10, 30))
    assert t2.stride == [300, 30, 1]
    assert t2.shape == (20, 10, 30)


def test_collapse():
    """Test tensor collapse operation."""
    t = Tensor((10, 20, 30, 40, 50))
    t1 = t.transpose((2, 3, 0, 1, 4))  # (30, 40, 10, 20, 50)
    t2 = t1.collapse()
    assert t2.stride == [50, 60000, 1]
    assert t2.shape == [1200, 200, 50]
    t3 = t.collapse()
    assert t3.stride == [1]
    assert t3.shape == [12000000]
