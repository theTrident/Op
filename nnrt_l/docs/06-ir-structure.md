# IR 结构

本章介绍 NNRT-L 的 IR（中间表示）结构。

---

## 1. IR 结构概述

### 1.1 IR 层次结构

```mermaid
graph TB
    subgraph "IR 节点层次结构"
        M["Module<br/>(顶层容器)"]
        F["Func<br/>(函数定义)"]
        B["Block<br/>(基本块)"]
        O["Operation<br/>(操作节点)"]
        OP["Operands<br/>(操作数)"]
        RES["Results<br/>(结果)"]
        REG["Region<br/>(区域)"]
    end

    M --> F
    F --> B
    B --> O
    O --> OP
    O --> RES
    O --> REG
    REG -.->|"嵌套"| B

    style M fill:#e3f2fd
    style F fill:#fff3e0
    style B fill:#e8f5e9
    style O fill:#fce4ec
```

**文字版本**（备用）：

```
Module (模块)
  └── Func (函数)
        └── Block (基本块)
              └── Operation (操作)
                    ├── Operands (操作数)
                    ├── Results (结果)
                    └── Region (区域) - 可选，用于嵌套结构
```

### 1.2 主要组件

| 组件 | 说明 | 示例 |
|------|------|------|
| **Module** | 顶层容器，包含所有函数 | 整个程序 |
| **Func** | 函数定义 | `@compute` |
| **Block** | 基本块，包含操作序列 | entry block |
| **Operation** | 单个操作节点 | `nnrt.add`, `nnrt.load` |
| **Value** | 值，操作的输入/输出 | `%0`, `%1` |
| **Region** | 区域，包含嵌套块 | 循环体、条件分支 |

### 1.3 IR 示例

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
            %0 = nnrt.load(%c0) l2_addr = 0
            %1 = nnrt.load(%c1) l2_addr = 65536
            %2 = nnrt.add(%0, %1) l2_addr = 131072
            nnrt.store(%2, %c2) from_l2_addr = 131072
        }
    }
    return
  }
}
```

---

## 2. IR 基础设施

本节详细介绍 NNRT-L IR 的核心基础设施，帮助理解 IR 的设计和实现。

### 2.1 核心概念

```mermaid
graph LR
    subgraph "IR 核心概念"
        V["Value<br/>值"]
        T["Type<br/>类型"]
        A["Attr<br/>属性"]
        O["Operation<br/>操作"]
    end

    O -->|"产生"| V
    V -->|"具有"| T
    O -->|"携带"| A
    V -->|"作为输入"| O

    style V fill:#e8f5e9
    style T fill:#e3f2fd
    style A fill:#fff3e0
    style O fill:#fce4ec
```

| 概念 | 说明 | 示例 |
|------|------|------|
| **Value** | IR 中的值，由操作产生 | `%0`, `%1`, `%tensor` |
| **Type** | 值的类型信息 | `tensor<4x16x256xf16>`, `i32` |
| **Attribute** | 操作的静态属性 | `l2_addr = 0x10000`, `axis = [0]` |
| **Operation** | IR 中的操作节点 | `nnrt.load`, `nnrt.add`, `nnrt.parallel` |

### 2.2 SSA 形式

NNRT-L IR 采用 **SSA（Static Single Assignment）** 形式：

```mlir
// 每个值只被赋值一次
%0 = nnrt.load(%input) l2_addr = 0           // %0 定义
%1 = nnrt.load(%weight) l2_addr = 0x10000    // %1 定义
%2 = nnrt.add(%0, %1) l2_addr = 0x20000      // %2 定义，使用 %0 和 %1

// 不能重新赋值
// %0 = nnrt.add(%1, %2)  // 错误！%0 已经定义过
```

**SSA 的优势**：

| 优势 | 说明 |
|------|------|
| **定义-使用链清晰** | 每个值的定义点唯一，使用点明确 |
| **便于优化分析** | 数据流分析变得简单 |
| **无副作用** | 值不会被意外修改 |
| **并行友好** | 无数据竞争风险 |

### 2.3 Type 系统

```python
# 张量类型
TensorType(shape, dtype, memory_space)

# 示例
tensor<52x4x16x256xf16>     # shape=[52,4,16,256], dtype=f16
tensor<4x16x256xf16, tcm>   # 带内存空间标注
tensor<4x16x256xf16, l2>    # L2 中的张量
```

**类型属性**：

| 属性 | 说明 | 示例 |
|------|------|------|
| `shape` | 张量形状 | `[4, 16, 256]` |
| `dtype` | 数据类型 | `f16`, `f32`, `i32` |
| `memory_space` | 内存空间 | `tcm`, `l2`, `ddr` |
| `strides` | 步长（可选） | `[4096, 256, 1]` |
| `core_dim_axis` | Core 维度轴 | `0`, `-1`, `None` |

### 2.4 Operation 结构

每个 Operation 包含以下部分：

```python
class Operation:
    name: str              # 操作名称，如 "nnrt.add"
    operands: List[Value]  # 输入操作数
    results: List[Value]   # 输出结果
    attributes: Dict       # 静态属性
    regions: List[Region]  # 嵌套区域（可选）
```

**示例解析**：

```mlir
%2 = nnrt.add(%0, %1) l2_addr = 0x20000
     ^^^^^^^^ ^^^^^^^ ^^^^^^^^^^^^^^^^^^
     name     operands    attributes

     返回 %2 作为 result
```

**带 Region 的操作**：

```mlir
nnrt.parallel([%ta, %tb]) level = "tile", num = 52, axis = [0, 0] {
  ^entry(%t0: tensor<4x16x256xf16>, %t1: tensor<4x16x256xf16>):
    // Region 内的操作
    %0 = nnrt.load(%t0) l2_addr = 0
    nnrt.yield
}
```

### 2.5 Builder 模式

IRBuilder 负责构建 IR，通过维护插入点（insertion point）来追踪当前构建位置：

```python
from AGOPS.nnrt_l.ir.builder import IRBuilder

builder = IRBuilder()

# 创建模块和函数
module = builder.create_module()
func = builder.create_function("compute", param_types)

# 创建并行区域（自动更新插入点到区域内部）
tile_views = builder.create_parallel(tensors, axis, num=52, level="tile")
core_views = builder.create_core_parallel(tile_views, axis, core_num=4)

# 创建操作
l_a = builder.create_load_op(0x0, core_views[0])
l_b = builder.create_load_op(0x10000, core_views[1])
l_c = builder.create_add(0x20000, l_a, l_b)
builder.create_store_op(0x20000, l_c, dst)
```

**Builder 的核心方法**：

| 方法 | 功能 |
|------|------|
| `create_module()` | 创建模块 |
| `create_function(name, params)` | 创建函数 |
| `create_parallel(tensors, axis, num, level)` | 创建并行区域 |
| `create_load_op(l2_addr, tensor)` | 创建 Load 操作 |
| `create_store_op(l2_addr, tensor, dst)` | 创建 Store 操作 |
| `create_add(l2_addr, a, b)` | 创建加法操作 |
| `create_reduce_op(l2_addr, tensor, axis)` | 创建归约操作 |
| `set_insertion_point_to_end(block)` | 设置插入点 |

### 2.6 Printer 机制

Printer 负责将 IR 序列化为可读文本：

```python
from nnrt_l.ir.printer import IRPrinter

printer = IRPrinter()

# 打印整个模块
text = printer.print_module(module)

# 打印单个操作
text = printer.print_operation(op)

# 打印类型
text = printer.print_type(tensor_type)
```

**打印格式规范**：

```mlir
// 操作格式
%result = op_name(%operand1, %operand2) attr1 = value1, attr2 = value2

// 类型格式
tensor<dim0 x dim1 x ... x dimN x dtype>

// Region 格式
{
  ^block_name(%arg0: type0, %arg1: type1):
    // 操作序列
}
```

### 2.7 组件关系图

```mermaid
graph TB
    subgraph "IR 基础设施全景"
        DSL["Python DSL<br/>(@l.function)"]
        TR["Translator<br/>(AST → IR)"]
        BD["Builder<br/>(构建 IR)"]
        IR["IR 数据结构<br/>(Module/Func/Op)"]
        PM["PassManager<br/>(管理变换)"]
        PS["Passes<br/>(变换逻辑)"]
        PR["Printer<br/>(序列化)"]
        CG["CodeGen<br/>(代码生成)"]
    end

    DSL --> TR
    TR --> BD
    BD --> IR
    IR --> PM
    PM --> PS
    PS --> IR
    IR --> PR
    IR --> CG

    style DSL fill:#e3f2fd
    style IR fill:#e8f5e9
    style PM fill:#fff3e0
```

**数据流说明**：

1. **DSL → Translator**：Python 代码被解析为 AST
2. **Translator → Builder**：AST 通过 Builder 转换为 IR
3. **IR ↔ PassManager**：Pass 对 IR 进行变换
4. **IR → Printer**：IR 序列化为文本（调试用）
5. **IR → CodeGen**：IR 生成目标代码

### 2.8 扩展 IR

添加新操作的步骤：

```python
# 1. 定义操作类 (ir/node.py)
class MyNewOp(Operation):
    name = "nnrt.my_new_op"

    def __init__(self, operands, attr1, attr2):
        super().__init__(operands)
        self.attr1 = attr1
        self.attr2 = attr2

    def verify(self):
        """验证操作合法性"""
        assert len(self.operands) == 2
        assert self.attr1 > 0

# 2. 添加 Builder 方法 (ir/builder.py)
def my_new_op(self, a, b, attr1, attr2):
    op = MyNewOp([a, b], attr1, attr2)
    self.insert(op)
    return op.result

# 3. 添加 Printer 支持 (ir/printer.py)
def print_my_new_op(self, op):
    return f"%{op.result.id} = nnrt.my_new_op(%{op.operands[0].id}, %{op.operands[1].id}) attr1 = {op.attr1}, attr2 = {op.attr2}"

# 4. 添加 Lowering Pass (transform/)
class MyNewOpLowering(Pass):
    def run(self, module):
        for op in module.walk():
            if isinstance(op, MyNewOp):
                self.lower(op)
```

---

## 3. IR 节点类型

### 3.1 控制流节点

| 节点 | 说明 | 属性 |
|------|------|------|
| `Parallel` | 并行区域 | `level`, `num`, `axis` |
| `For` | 循环 | `lb`, `ub`, `step` |
| `If` | 条件分支 | `condition` |
| `Yield` | 区域返回值 | - |

> **注意**：`l.static_range` 不生成 IR 节点。它在翻译期展开循环体，每次迭代的循环变量为 `constexpr(int)`，结果直接内联到当前 Block 中。因此在 IR 输出中看不到 `For` 节点，而是展开后的多段独立操作。

### 3.2 张量操作节点

| 节点 | 说明 | 属性 |
|------|------|------|
| `Reshape` | 重塑形状 | `new_shape` |
| `Transpose` | 转置 | `perm` |
| `Subview` | 子视图 | `offsets`, `sizes` |
| `Split` | 切分 | `axis`, `factor` |
| `Collapse` | 合并维度 | `start`, `end` |
| `Pad` | 填充 | `axis`, `dst_len` |
| `Depad` | 去填充 | `axis`, `dst_len` |

### 3.3 内存操作节点

| 节点 | 说明 | 属性 |
|------|------|------|
| `Load` | TCM → L2 | `l2_addr` |
| `Store` | L2 → TCM | `from_l2_addr` |
| `MakeTensorView` | 创建 L2 视图 | `addr`, `shape` |

### 3.4 计算操作节点

| 节点 | 说明 | 属性 |
|------|------|------|
| `Add` | 加法 | `l2_addr` |
| `Reduce` | 归约 | `axis`, `keep_axis` |
| `PowReduce` | 平方归约 | `axis`, `keep_axis` |
| `MulsAddsRsqrt` | 融合 rsqrt | `eps`, `mean` |
| `MulMulOp` | 三元乘法 | `l2_addr` |

### 3.5 通信操作节点

| 节点 | 说明 | 属性 |
|------|------|------|
| `CoreMerge` | Core 合并 | `axis` |
| `CoreBroadcast` | Core 广播 | `src_core` |
| `NocGather` | Tile 收集 | `base_id` |
| `NocBroadcast` | Tile 广播 | `base_id` |
| `NocWrite` | NOC 写 | `dst_tile`, `dst_addr` |
| `NocRead` | NOC 读 | `src_tile`, `src_addr` |

### 3.6 同步节点

| 节点 | 说明 | 属性 |
|------|------|------|
| `Synchronize` | 同步屏障 | `sb`, `wb`, `inter_sb`, `inter_wb` |
| `SetBarrierSemaphore` | 设置信号量 | `barrier_id`, `count` |

---

## 4. KL（Kernel Language）方言

### 4.1 概述

KL 是面向硬件的底层方言，直接映射到硬件操作。

### 4.2 DMA 操作

| KL 操作 | 说明 | 方向 |
|---------|------|------|
| `kl.rdma` | Read DMA | TCM → L2 |
| `kl.wdma` | Write DMA | L2 → TCM/NOC |
| `kl.tdma` | Transfer DMA | L2 ↔ L2 (跨 Core) |

### 4.3 KL RDMA/WDMA 格式

```mlir
%0 = kl.rdma(%src @ tcm:addr -> @ l2:addr) {
    strides = [[len0, len1, len2, len3], [str0, str1, str2, str3]],
    sb = [1], wb = [-1]
}
```

**Strides 格式**：
```
[[len0, len1, len2, len3], [str0, str1, str2, str3]]
```
- `len0`: 每次传输字节数 / 128
- `len1`: Core 数或迭代次数
- `str1`: L2_SIZE_PER_CORE / 128（跨 Core 寻址）

### 4.4 KL TDMA (Core 间传输)

```mlir
%0 = kl.tdma(%src @ l2:addr -> @ l2:addr) {
    src_core = 1, dst_core = 0, core_axis = 0,
    src_strides = [[...], [...]],
    dst_strides = [[...], [...]]
}
```

**CoreMerge**：多 Core 汇聚到单 Core
- `src_strides` 控制跨 Core 读取
- `src_addr_offset` 用于地址偏移

**CoreBroadcast**：单 Core 广播到多 Core
- `src_strides` 中 stride=0 表示重复读取（广播语义）
- `dst_strides` 控制跨 Core 写入

### 4.5 KL 向量操作

```mlir
%0 = kl.vector(%a, %b @ l2:addr) {
    op = "add",
    core_map = {axis = 0, tile_num = 4}
}
```

### 4.6 KL 到 C 代码映射

| KL 操作 | C 函数 |
|---------|--------|
| `kl.rdma` | `RDMA(...)` |
| `kl.wdma` | `WDMA(...)` |
| `kl.tdma` | `TDMA(...)` |
| `kl.vector` (add) | `AddKernel(...)` |
| `kl.vector` (reduce) | `ReduceKernel(...)` |

---

## 5. IR 一致性原则

### 5.1 核心原则

> **关键原则**：Printer 打印的 IR 和后端实际处理的数据必须完全一致。

这意味着：
1. IR 打印显示的值 = 后端看到的值
2. 所有数据转换在 printer 和 backend 中使用相同逻辑
3. 不能出现 printer 显示一个值但 backend 处理另一个值的情况

### 5.2 实践指南

```python
# 正确：使用共享的数据源
shape = compute_shape(tensor)  # 共享计算逻辑
printer.print_shape(shape)
backend.process_shape(shape)

# 错误：printer 和 backend 使用不同逻辑
printer.print_shape(raw_shape)
backend.process_shape(transform(raw_shape))  # 不一致！
```

---

## 6. 查看 IR

### 6.1 dump_ir()

```python
result = task.generate()

# 输出到控制台
result.dump_ir()

# 输出到文件
result.dump_ir('output.mlir')

# 指定 Pass 后的 IR
result.dump_ir('after_lowering.mlir', after_pass='TensorTypeLowering')
```

### 6.2 调试模式

```bash
source env_debug.sh
cd AGOPS/nnrt_l/examples
python add.py
```

### 6.3 验证 core_dim_axis

```python
for op in func.walk():
    if hasattr(op, 'res') and op.res:
        tensor = op.res.get_tensor()
        if tensor:
            print(f"{op}: core_dim_axis = {tensor.core_dim_axis}")
```

---

## 7. 相关文件

| 文件 | 说明 |
|------|------|
| `translator.py` | Python → IR 翻译 |
| `ir/node.py` | IR 操作定义 |
| `ir/printer.py` | IR 打印 |
| `ir/builder.py` | IR 构建 |
| `ir/passes/` | Pass 基础设施 |
| `transform/` | 变换 Pass 实现 |
| `codegen/` | 代码生成后端 |

---

## 下一步

了解 IR 结构后，继续阅读：
- [Pass 参考](07-pass-reference.md) - Pass 基础设施与编译流程
- [代码生成](08-code-generation.md) - 后端代码生成详解
