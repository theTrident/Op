"""Stub classes for debug mode.

这些类提供与真实 AGConfig_DB500 类相同的接口，
但不依赖 SO 库，用于本地调试和代码生成预览。
"""
import numpy as np


class ConfigRegister:
    """Stub for ConfigRegister."""

    def __init__(self, *args, **kwargs):
        self._data = {}
        self._name = kwargs.get('name', '')

    def __setattr__(self, name, value):
        if name.startswith('_'):
            super().__setattr__(name, value)
        else:
            self._data[name] = value

    def __getattr__(self, name):
        if name.startswith('_'):
            return super().__getattribute__(name)
        return self._data.get(name, 0)


class _DynamicAttr:
    """动态属性访问器，支持任意嵌套属性链。"""

    def __init__(self, name="root"):
        self._name = name

    def __getattr__(self, name):
        if name.startswith('_'):
            return super().__getattribute__(name)
        return _DynamicAttr(f"{self._name}.{name}")

    def __getitem__(self, key):
        return _DynamicAttr(f"{self._name}[{key}]")

    def __repr__(self):
        return f"<DynamicAttr: {self._name}>"


class ConfigRegs:
    """Stub for ConfigRegs - 支持任意嵌套属性访问."""
    RDMA = _DynamicAttr("ConfigRegs.RDMA")
    WDMA = _DynamicAttr("ConfigRegs.WDMA")
    TDMA = _DynamicAttr("ConfigRegs.TDMA")
    Vector = _DynamicAttr("ConfigRegs.Vector")
    Tensor = _DynamicAttr("ConfigRegs.Tensor")
    DLT = _DynamicAttr("ConfigRegs.DLT")


class DMAConfig:
    """Stub for DMAConfig base class."""

    # Known integer attributes
    _int_attrs = {'inst_len', 'cfg_len', 'addr', 'size', 'offset'}
    # Known boolean attributes
    _bool_attrs = {'has_inst', 'is_valid', 'enable'}

    def __init__(self, name=""):
        self._name = name
        self.cfg = ConfigRegister()

    @property
    def name(self):
        return self._name

    @name.setter
    def name(self, value):
        self._name = value

    def lowering(self):
        """返回空配置数据，但允许代码生成继续."""
        return np.zeros(64, dtype=np.uint32)

    def get_cfg_size_16B(self):
        """返回配置大小（16字节为单位）."""
        return 4  # Default 64 bytes = 4 * 16B

    def get_config_word_list(self):
        """返回配置字列表 (head, body)."""
        return ([], [])  # Empty config word lists

    def __getattr__(self, name):
        """Return appropriate stub for any unimplemented attribute/method."""
        if name.startswith('_'):
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")
        # Return appropriate default values for known attributes
        if name in self._int_attrs:
            return 0
        if name in self._bool_attrs:
            return False
        # Return a no-op callable that accepts any arguments
        def noop(*args, **kwargs):
            return 0
        return noop


class RDMAConfig(DMAConfig):
    """Stub for RDMAConfig."""
    pass


class WDMAConfig(DMAConfig):
    """Stub for WDMAConfig."""
    pass


class TDMAConfig(DMAConfig):
    """Stub for TDMAConfig."""
    pass


class DLTConfig(DMAConfig):
    """Stub for DLTConfig."""
    pass


class VectorConfig(DMAConfig):
    """Stub for VectorConfig."""
    pass


class TensorConfig(DMAConfig):
    """Stub for TensorConfig."""
    pass


class CustomConfig(DMAConfig):
    """Stub for CustomConfig."""
    pass


class CfgType:
    """Stub for CfgType enum."""
    DMA = 0
    RDMA = 1
    WDMA = 2
    TDMA = 3
    VECTOR = 4
    TENSOR = 5
    DLT = 6
    CUSTOM = 7
    Custom = 7  # Alias for compatibility


# Stub functions for AGConfig_DB500.codegen
def get_modify_idx(*args, **kwargs):
    """Stub for get_modify_idx."""
    return 0


def get_modify_offset(*args, **kwargs):
    """Stub for get_modify_offset."""
    return 0


def get_modify_bits(*args, **kwargs):
    """Stub for get_modify_bits."""
    return 0


# ==========================================
# bf16skl stub - BF16 数据转换
# ==========================================
class bf16skl:
    """Stub for bf16skl module - BF16 data conversion."""

    @staticmethod
    def fp32tobf16(x, round_mode=0):
        """Convert float32 to bfloat16."""
        return np.float16(x)

    @staticmethod
    def fp32tobf16_round(x):
        """Convert float32 to bfloat16 with rounding."""
        return np.float16(x)

    @staticmethod
    def bf16tofp32(x):
        """Convert bfloat16 to float32."""
        return np.float32(x)
