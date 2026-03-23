# 快速入门

本章帮助您快速搭建环境并编写第一个 NNRT-L 程序。

> **关于 NNRT-L 是什么、为什么需要它**，请参阅 [README.md](README.md)。

---

## 1. 环境搭建

### 1.1 获取代码

```bash
git clone http://10.10.224.50/agic_algorithm/DB500_OPS.git
cd DB500_OPS
```

### 1.2 系统要求

- Python 3.8+
- 依赖库：numpy

### 1.3 完整安装（需要 SO 库）

完整安装需要以下组件：
- `AGConfig_DB500` 模块
- `bf16skl` 库
- RISC-V 工具链

请参考 AGOPS 完整安装文档。

### 1.4 本地调试安装（推荐入门）

无需硬件环境，可在本地进行 IR 开发和调试：

```bash
# 进入项目目录
cd DB500_OPS

# 激活调试环境
source env_debug.sh

# 进入示例目录
cd AGOPS/nnrt_l/examples

# 运行示例
python add.py
```

**调试模式说明**：

| 可用功能 | 不可用功能 |
|----------|------------|
| IR 生成 | 完整 AGOPS 后端 (test.c) |
| `dump_ir()` 导出 | test.c 编译 |
| NumPy 后端 [TODO] | 硬件执行 |

> **注意**：NumPy 后端（`dump_numpy()`, `run_numpy()`）目前尚未实现，是待开发功能。

### 1.5 运行测试

NNRT-L 的测试位于 `tests/vector_l_test/` 目录：

```bash
# 进入项目目录
cd DB500_OPS

# 激活调试环境
source env_debug.sh

# 运行 Add 算子测试
pytest tests/vector_l_test/test_add.py -v

# 运行 RMS Norm 算子测试
pytest tests/vector_l_test/test_rms_norm.py -v

# 运行所有 vector_l 测试
pytest tests/vector_l_test/ -v
```

**测试说明**：

| 测试文件 | 测试内容 | 依赖 |
|----------|----------|------|
| `test_add.py` | Add 算子 IR 生成测试 | pytest |
| `test_rms_norm.py` | RMS Norm 算子 IR 生成测试 | pytest |

---

## 2. 5 分钟上手

### 2.1 第一个示例：向量加法

创建文件 `my_first_kernel.py`：

```python
from AGOPS import nnrt_l as l
from AGOPS.utility import SHTensor, SHType, BufferType

class AddTask:
    """简单的逐元素加法任务"""

    @l.function
    def compute(self, TA: SHTensor, TB: SHTensor, TC: SHTensor):
        """计算 TC = TA + TB"""
        # 第一级并行：将张量分配到 52 个 Tile
        with l.parallel([TA, TB, TC], axis=[0, 0, 0]) as t:
            # 第二级并行：将数据分配到 4 个 Core
            with l.core_parallel([t[0], t[1], t[2]], axis=[0, 0, 0]) as c:
                # 1. 加载数据到 L2
                l_a = l.load(0, c[0])              # TA 加载到 L2 地址 0
                l_b = l.load(0x10000, c[1])        # TB 加载到 L2 地址 0x10000
                l.synchronize(l_b, sb=1, wb=-1)   # 设置 barrier

                # 2. 计算
                l_c = l.add(0x20000, l_a, l_b)     # 结果存到 L2 地址 0x20000
                l.synchronize(l_c, sb=2, wb=1)

                # 3. 存储结果
                res = l.store(l_c, 0x20000, c[2])  # 从 L2 写回 TCM
                l.synchronize(res, sb=15, wb=2)

    def generate(self):
        """生成 IR"""
        # 定义输入输出张量：[52 tiles, 4 cores, 16, 256]
        shape = (52, 4, 16, 256)
        ta = SHTensor(SHType.fp16, 0, BufferType.TCM, shape, None, name='ta')
        tb = SHTensor(SHType.fp16, 0, BufferType.TCM, shape, None, name='tb')
        tc = SHTensor(SHType.fp16, 0, BufferType.TCM, shape, None, name='tc')
        return self.compute(ta, tb, tc)


if __name__ == "__main__":
    task = AddTask()
    result = task.generate()

    # 导出 IR
    result.dump_ir('my_first_kernel.mlir')
    print("IR 已生成: my_first_kernel.mlir")
```

### 2.2 运行并查看输出

```bash
python my_first_kernel.py
```

输出文件 `my_first_kernel.mlir` 内容示例：

```mlir
module {
  func.func @compute(%ta: tensor<52x4x16x256xf16>,
                     %tb: tensor<52x4x16x256xf16>,
                     %tc: tensor<52x4x16x256xf16>) {
    // Tile 级并行
    nnrt.parallel([%ta, %tb, %tc]) level = "tile", num = 52, axis = [0, 0, 0] {
      ^entry(%t0: tensor<4x16x256xf16>, %t1: tensor<4x16x256xf16>, %t2: tensor<4x16x256xf16>):
        // Core 级并行
        nnrt.parallel([%t0, %t1, %t2]) level = "core", num = 4, axis = [0, 0, 0] {
          ^entry(%c0: tensor<16x256xf16>, %c1: tensor<16x256xf16>, %c2: tensor<16x256xf16>):
            // Load, Add, Store 操作...
        }
    }
    return
  }
}
```

### 2.3 理解代码结构

```python
@l.function                              # 1. 标记为 NNRT-L 函数
def compute(self, TA, TB, TC):
    with l.parallel(...) as t:           # 2. Tile 级并行 (52 tiles)
        with l.core_parallel(...) as c:  # 3. Core 级并行 (4 cores)
            l_a = l.load(...)            # 4. Load: TCM → L2
            l_c = l.add(...)             # 5. Compute: 在 L2 上计算
            l.store(...)                 # 6. Store: L2 → TCM
```

**关键概念**：

| 概念 | 说明 |
|------|------|
| `@l.function` | 装饰器，标记需要编译为 IR 的函数 |
| `l.parallel` | Tile 级并行，将数据分配到 52 个 Tile |
| `l.core_parallel` | Core 级并行，将数据分配到 4 个 Core |
| `l.load` | 将数据从 TCM 加载到 L2 缓存 |
| `l.add` | 在 L2 上执行加法计算 |
| `l.store` | 将结果从 L2 写回 TCM |
| `l.synchronize` | 设置同步屏障 |

---

## 3. 示例代码库导览

### 3.1 示例目录结构

```
AGOPS/nnrt_l/examples/
├── add.py              # 基础加法示例
├── rms_norm.py         # RMS 归一化（包含 NOC 通信）
├── SHTensor.py         # 共享张量工具类
└── ir/                 # 生成的 IR 输出目录
```

### 3.2 add.py - 基础加法

演示最基本的 NNRT-L 用法：
- 两级并行
- Load/Add/Store 流程
- Barrier 同步

```python
# 核心代码
with l.parallel([TA, TB, TC], axis=[0, 0, 0]) as t:
    with l.core_parallel([t[0], t[1], t[2]], axis=[0, 0, 0]) as c:
        l_a = l.load(0, c[0])
        l_b = l.load(0x10000, c[1])
        l_c = l.add(0x20000, l_a, l_b)
        l.store(l_c, 0x20000, c[2])
```

**适合学习**：入门用户

### 3.3 rms_norm.py - 归约操作

演示复杂的计算模式：
- 多次形状变换（reshape, transpose）
- 归约操作（pow_reduce, reduce）
- Core 级通信（core_merge, core_broadcast）
- Tile 级通信（noc_gather, noc_broadcast）
- Gather-Reduce-Broadcast 模式

```python
# 核心流程
# 1. 每个 Tile/Core 计算局部平方和
l_pow_reduce = l.pow_reduce(addr, l_input, axis=[2])
l_partial = l.reduce(addr, l_pow_reduce, axis=[0])

# 2. Tile 0 收集所有部分和并全局归约
if tid == 0:
    l_gather = l.make_tensor_view(addr, shape=[52, 64, 1])
    l_tile_reduce = l.reduce(addr, l_gather, axis=[0])
    l_noc_broadcast = l.noc_broadcast(addr, l_tile_reduce, base_id=0)
else:
    l.noc_gather(addr, l_padded, base_id=0)

# 3. 所有 Tile 接收全局结果并完成计算
l_rms = l.muls_adds_rsqrt(addr, l_global_sum, eps=eps, mean=n)
l_result = l.mul_mul_op(addr, l_input, l_rms, l_weight)
```

**适合学习**：了解 NOC 通信和归约模式

---

## 4. 下一步

完成快速入门后，建议继续阅读：

1. **[硬件架构](02-hardware-architecture.md)** - 深入了解 DB500 的 Tile/Core/内存结构
2. **[编程模型](03-programming-model.md)** - 理解两级并行和 View 系统
3. **[语言参考](04-language-reference.md)** - 完整的 API 文档

---

## 常见问题

### Q: 如何在没有硬件的情况下验证代码？

> **TODO**：NumPy 后端尚未实现，以下为计划中的功能。

使用 NumPy 后端（计划中）：

```python
result = task.generate()
result.dump_numpy()      # 导出 NumPy 代码
result.run_numpy(inputs) # 运行 NumPy 验证
```

目前可通过查看生成的 IR 来验证逻辑正确性。

### Q: IR 文件有什么用？

IR 文件用于：
1. 调试：查看编译器生成的中间表示
2. 验证：确认程序逻辑正确
3. 分析：了解并行和内存访问模式

### Q: 如何选择 L2 地址？

L2 地址需要手动规划：
- 每个 Core 有 64KB L2
- 避免地址冲突
- 典型分配：输入区、中间结果区、输出区

```python
L2_INPUT  = 0x0        # 输入数据
L2_TEMP   = 0x10000    # 中间结果
L2_OUTPUT = 0x20000    # 输出数据
```
