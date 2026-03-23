# 代码生成

本章介绍 NNRT-L 的代码生成后端，包括 AGOPS 后端和 NumPy 后端（计划中）。

---

## 1. 后端概述

### 1.1 可用后端

| 后端 | 输出 | 用途 | 状态 |
|------|------|------|------|
| AGOPS | `test.c` | 硬件执行 | ✅ 已实现 |
| NumPy | Python 代码 | 验证和调试 | ⏳ TODO |
| IR | MLIR 格式 | 调试和分析 | ✅ 已实现 |

### 1.2 选择后端

```python
# 默认：仅生成 IR
result = task.compute(ta, tb, tc)
result.dump_ir('output.mlir')

# 指定后端
result = task.compute(ta, tb, tc, _backend='agops')   # AGOPS 后端
result = task.compute(ta, tb, tc, _backend='numpy')   # NumPy 后端 [TODO]
result = task.compute(ta, tb, tc, _backend='all')     # 所有后端
```

---

## 2. AGOPS 后端

### 2.1 概述

AGOPS 后端将 KL-IR 转换为 SHJob 文件，由AGOPS CodeGen生成最终目标代码。

### 2.2 生成流程

```
KL-IR
  ↓ agops_backend.py
AGOPS API 调用序列
  ↓
test.c
  ↓ RISC-V 编译器
可执行文件
  ↓
硬件执行
```

### 2.3 KL 到 AGOPS 映射

| KL 操作 | AGOPS API |
|---------|-----------|
| `kl.rdma` | `RDMA(src, dst, strides, ...)` |
| `kl.wdma` | `WDMA(src, dst, strides, ...)` |
| `kl.tdma` | `TDMA(src, dst, ...)` |
| `kl.vector` (add) | `AddKernel(...)` |
| `kl.vector` (reduce) | `ReduceSumKernel(...)` |
| `kl.vector` (pow_reduce) | `RMSPowReduceKernel(...)` |

---

## 3. NumPy 后端 [TODO: 尚未实现]

> ⚠️ **注意**：NumPy 后端目前尚未实现，以下内容为计划中的功能设计。

### 3.1 概述

NumPy 后端（计划中）将生成等效的 Python/NumPy 代码，用于：
- 正确性验证
- 快速原型开发
- 无硬件环境调试

### 3.2 生成 NumPy 代码

```python
result = task.generate()

# 导出 NumPy 脚本
result.dump_numpy()  # 输出到控制台

# 或保存到文件
result.dump_numpy('test_numpy.py')
```

### 3.3 运行 NumPy 验证

```python
import numpy as np

# 准备输入
ta = np.random.randn(52, 4, 16, 256).astype(np.float16)
tb = np.random.randn(52, 4, 16, 256).astype(np.float16)

# 运行 NumPy 实现
result = task.run_numpy({'ta': ta, 'tb': tb})

# 对比硬件输出
hardware_result = ...  # 从硬件获取
np.testing.assert_allclose(result['tc'], hardware_result, rtol=1e-3)
```

### 3.4 NumPy 映射

| NNRT-L 操作 | NumPy 实现 |
|-------------|-----------|
| `l.add(a, b)` | `np.add(a, b)` |
| `l.reduce(t, axis)` | `np.sum(t, axis=axis)` |
| `l.pow_reduce(t, axis)` | `np.sum(t**2, axis=axis)` |
| `l.reshape(t, shape)` | `t.reshape(shape)` |
| `l.transpose(t, perm)` | `np.transpose(t, perm)` |
| `l.pad(t, axis, len)` | `np.pad(t, ...)` |

---

## 4. IR 一致性原则

### 4.1 核心原则

> **关键原则**：Printer 打印的 IR 和后端实际处理的数据必须完全一致。

这是因为：
1. 用户无法在本地调试硬件执行
2. IR 是确认正确性的唯一手段
3. IR 不一致会导致难以调试的问题

### 4.2 确保一致性

```python
# 正确做法：共享数据源
computed_shape = compute_shape(tensor)

# Printer 使用
printer.print(f"shape = {computed_shape}")

# Backend 使用
backend.process(computed_shape)

# 错误做法：分别计算
printer.print(f"shape = {raw_shape}")
backend.process(transform(raw_shape))  # 可能不一致！
```

### 4.3 验证方法

```python
# 1. 检查 IR 输出
result.dump_ir()

# 2. 运行 NumPy 验证
numpy_result = result.run_numpy(inputs)

# 3. 对比硬件结果
assert_close(numpy_result, hardware_result)
```

---

## 5. 调试模式下的代码生成

### 5.1 调试模式限制

在调试模式下（无 SO 库）：

| 可用 | 不可用 |
|------|--------|
| IR 生成 | AGOPS 后端完整功能 |
| `dump_ir()` | `test.c` 生成 |
| `dump_numpy()` | 编译执行 |
| `run_numpy()` | 硬件执行 |

### 5.2 调试工作流

```bash
# 1. 激活调试环境
source env_debug.sh

# 2. 运行示例
cd AGOPS/nnrt_l/examples
python add.py

# 3. 查看生成的 IR
cat add.mlir

# 4. （可选）运行 NumPy 验证
python -c "
from add import AddTask
task = AddTask()
result = task.generate()
result.dump_numpy()
"
```

---

## 6. 相关文件

| 文件 | 说明 |
|------|------|
| `codegen/base.py` | 代码生成基类 |
| `codegen/agops_backend.py` | AGOPS 后端实现 |
| `codegen/numpy_backend.py` | NumPy 后端实现 |
| `codegen/numpy_codegen.py` | NumPy 代码生成 |
| `common/stride_utils.py` | Stride 计算工具 |

---

## 下一步

了解代码生成后，继续阅读：
- [调试指南](09-debugging-guide.md) - 详细的调试方法
