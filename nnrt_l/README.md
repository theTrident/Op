# NNRT-L

NNRT-L 是一个用于从 Python 代码生成 NNRT IR（基于 MLIR）的领域特定语言（DSL）。

## 概述

NNRT-L 提供了一个高级 Python 接口，用于定义神经网络运行时操作并将其编译为 NNRT IR。开发者可以使用熟悉的 Python 语法编写张量操作，并生成针对硬件执行优化的 IR。

## 使用方式

作为 AGOPS 的子模块使用：

```python
from AGOPS import nnrt_l as l
```

## 快速开始

### 基础示例：向量加法

```python
from AGOPS import nnrt_l as l

class SHTensor:
    """用户的共享张量类型，需要有 `shape` 和 `name` 属性"""
    _counter = 0

    def __init__(self, shape, name=None):
        self.shape = shape
        if name is None:
            SHTensor._counter += 1
            self.name = f"t{SHTensor._counter}"
        else:
            self.name = name


class AddTask:
    """简单的逐元素加法任务"""

    def __init__(self):
        pass

    @l.function
    def compute(self, TA: SHTensor, TB: SHTensor, TC: SHTensor):
        """计算逐元素加法: TC = TA + TB"""
        with l.parallel([TA, TB, TC], axis=[0, 0, 0]) as t:
            with l.core_parallel([t[0], t[1], t[2]], axis=[0, 0, 0]) as c:
                # 从内存加载张量到 L2 缓存
                l_a = l.load(0, c[0])
                l_b = l.load(2 * 32 * 1024, c[1])
                # 执行加法运算
                l_c = l.add(4 * 32 * 1024, l_a, l_b)
                # 将结果存回内存
                l.store(l_c, 4 * 32 * 1024, c[2])

    def generate(self):
        """生成 IR"""
        ta = SHTensor([52, 256, 256])
        tb = SHTensor([52, 256, 256])
        tc = SHTensor([52, 256, 256])
        self.compute(ta, tb, tc)

if __name__ == "__main__":
    task = AddTask()
    task.generate()  # 生成 compute.mlir 文件
```

## API 参考

### 装饰器

- `@l.function` - 标记需要生成 IR 的函数

### 类型

- `Var` - 变量类型
- `Tensor` - 张量类型
- `constexpr` - 编译时常量

### 并行上下文

- `parallel(tensors, axis)` - Tile 级并行上下文
- `core_parallel(tensors, axis)` - Core 级并行上下文

### 张量视图创建

- `make_tensor_view(addr, shape, dtype=None)` - 创建本地 L2 内存视图

### 形状变换

- `reshape(tensor, shape)` - 张量重塑
- `transpose(tensor, dims)` - 张量转置
- `subview(tensor, offsets, sizes)` - 张量子视图
- `pad(tensor, axis, dst_len)` - 张量填充
- `depad(tensor, axis, dst_len)` - 去填充
- `split(tensor, axis, factor)` - 张量切分
- `collapse(tensor, dims)` - 维度合并

### 内存操作

- `load(l2_addr, tensor)` - 从内存加载张量到 L2 缓存
- `store(tensor, from_l2_addr, dst_tensor)` - 将张量存回内存

### 计算操作

- `add(l2_addr, a, b)` - 逐元素加法
- `reduce(l2_addr, tensor, axis)` - 规约操作
- `pow_reduce(l2_addr, tensor, axis)` - 幂次规约
- `muls_adds_rsqrt(...)` - 复合运算
- `mul_mul_op(...)` - 乘法复合运算

### NOC 操作

- `noc_gather(l2_addr, tensor, base_id)` - NoC 数据收集
- `noc_broadcast(l2_addr, tensor, base_id)` - NoC 数据广播
- `core_merge(l2_addr, tensor, axis)` - Core 间数据合并
- `core_broadcast(l2_addr, tensor, src_core)` - Core 间数据广播

## 文档

- [docs/](docs/) - 完整用户文档（编程模型、语言参考、IR 结构等）

## 示例

更多示例请参考 `examples/` 目录：

- `add.py` - 逐元素加法示例
- `rms_norm.py` - RMS 归一化示例

## 版本

当前版本: 0.1.0
