"""NNRT-L Code Generation Module.

This module provides code generation backends for NNRT-L IR:
- AgopsBackend: Maps IR to AGOPS main library, returns SHJob with kernels
- NumpyBackend: Direct executor, runs NumPy operations during IR traversal
- NumpyScriptGenerator: Code generator, produces standalone Python scripts

Usage:
    from AGOPS.nnrt_l.compiler import compile, ASTSource

    result = compile(src)
    job = result.agops      # SHJob with KlRDMA, AddKernel, KlWDMA
    numpy_ref = result.numpy  # NumPy reference code

    # Generate standalone script:
    result.dump_numpy_script('output.py')
"""

from .base import CodeGenBackend, CodeGenerator
from .agops_backend import AgopsBackend
from .numpy_backend import NumpyBackend
from .numpy_codegen import NumpyScriptGenerator

__all__ = [
    # Base
    'CodeGenBackend',
    'CodeGenerator',
    # AGOPS backend
    'AgopsBackend',
    # NumPy backend (direct executor)
    'NumpyBackend',
    # NumPy script generator (code generator)
    'NumpyScriptGenerator',
]
