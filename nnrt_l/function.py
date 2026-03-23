import re
import ast
import inspect
import textwrap
from functools import cached_property

from .types.tensor import Tensor


def _normalize_ty(ty) -> str:
    if isinstance(ty, type):
        return ty.__name__
    elif isinstance(ty, str):
        return ty
    else:
        return str(ty)


class KernelParam:

    def __init__(self, id, param):
        self.id = id
        self.param = param

    @cached_property
    def name(self):
        return self.param.name

    @cached_property
    def annotation(self):
        if not self.param.annotation or self.param.annotation == inspect.Parameter.empty:
            return ""
        return _normalize_ty(self.param.annotation)

    @cached_property
    def annotation_type(self):
        annotation = self.annotation
        for ty1, ty2 in [("uint", "u"), ("int", "i")]:
            width = annotation[annotation.find(ty1) + len(ty1)]
            if width and ty1 in annotation:
                return f"{ty2}{width}"
        if annotation == "bool":
            return "u1"
        return ""

    @cached_property
    def is_constexpr(self):
        return "constexpr" in self.annotation

    @cached_property
    def is_const(self):
        return "const" in self.annotation and not self.is_constexpr

    @property
    def default(self):
        return self.param.default

    @property
    def has_default(self):
        return self.param.default != inspect.Parameter.empty


type_canonicalisation_dict = {
    "bool": "i1",
    "float8e4nv": "fp8e4nv",
    "float8e5": "fp8e5",
    "float8e4b15": "fp8e4b15",
    "float8_e4m3fn": "fp8e4nv",
    "float8e4b8": "fp8e4b8",
    "float8_e4m3fnuz": "fp8e4b8",
    "float8_e5m2": "fp8e5",
    "float8e5b16": "fp8e5b16",
    "float8_e5m2fnuz": "fp8e5b16",
    "float16": "fp16",
    "bfloat16": "bf16",
    "float32": "fp32",
    "float64": "fp64",
    "int8": "i8",
    "int16": "i16",
    "int32": "i32",
    "int64": "i64",
    "uint8": "u8",
    "uint16": "u16",
    "uint32": "u32",
    "uint64": "u64",
}


def mangle_type(arg, is_const=False):
    if arg is None:
        return "none"
    elif isinstance(arg, bool):
        return "i1"
    elif isinstance(arg, int):
        if -(2**31) <= arg and arg <= 2**31 - 1:
            return "int32"
        elif 2**63 <= arg and arg <= 2**64 - 1:
            return "uint64"
        else:
            return "int64"
    elif isinstance(arg, float):
        return "fp32"
    elif hasattr(arg, 'shape'):
        # Convert user-defined tensor-like objects (e.g., SHTensor) to internal Tensor
        return Tensor(shtensor=arg)
    else:
        return arg


class ExecFunc(object):
    def __init__(self, fn, repr=None, task=None):
        self.fn = fn
        self.module = fn.__module__
        self.task = task

        self.signature = inspect.signature(fn)
        self.starting_line_num = inspect.getsourcelines(fn)[1]
        self.repr = lambda _: fn.__name__ if repr is None else repr(_)
        self.params = []
        for i, param in enumerate(self.signature.parameters.values()):
            if param.name == 'self':
                continue
            self.params.append(KernelParam(i, param))

        self.src = inspect.getsource(fn)
        self.src = self.src[re.search(r'^\s*def\s+\w+\s*\(', self.src, re.MULTILINE).start():]
        self.src = textwrap.dedent(self.src)

        self.__name__ = fn.__name__
        self.__globals__ = fn.__globals__

    def __call__(self, *args, **kwargs):
        from .compiler import ASTSource, compile
        sigvals = [mangle_type(arg) for arg in args]
        constants = {}
        signature = {}
        for k, v, orig_arg in zip(self.params, sigvals, args):
            if k.is_constexpr:
                constants[k.name] = orig_arg
                continue
            if v == 'none':
                signature[k.name] = '*8'
            else:
                signature[k.name] = v

        # Pass 'self' (the task instance) as a constant so translator can access self.xxx
        if self.task is not None:
            constants['self'] = self.task

        src = ASTSource(self, signature, constants)
        # Use backend from kwargs or default to "all"
        backend = kwargs.pop('_backend', 'all')
        compiled = compile(src, backend=backend)
        return compiled

    def parse(self):
        tree = ast.parse(self.src)
        return tree


def function(func):
    """Decorator to mark a method as a NNRT-L kernel function."""
    def wrapper(self, *args, **kwargs):
        return ExecFunc(func, task=self)(*args, **kwargs)
    return wrapper
