# 编程模型

本章介绍 NNRT-L 的编程模型，包括两级并行、View 系统、数据流模式和同步机制。

---

## 1. 两级并行模型

### 1.1 概述

NNRT-L 采用**两级并行**模型：

```
               Global (全局)
                    │
        ┌───────────┼───────────┐
        ↓           ↓           ↓
     Tile 0      Tile 1  ...  Tile 51    ← l.parallel (Tile 级)
        │           │           │
    ┌───┴───┐   ┌───┴───┐   ┌───┴───┐
    ↓   ↓   ↓   ↓   ↓   ↓   ↓   ↓   ↓
   C0  C1  C2  C0  C1  C2  C0  C1  C2    ← l.core_parallel (Core 级)
   C3       C3       C3
```

### 1.2 l.parallel - Tile 级并行

```python
with l.parallel(tensors, axis) as tile_views:
    # 代码在 52 个 Tile 上并行执行
    ...
```

**语义**：
- 将张量沿指定轴切分到 52 个 Tile
- 每个 Tile 看到张量的一个切片
- 切分后的维度从形状中移除或缩减

**示例**：
```python
# TA: [52, 8, 16] -> tile_view: [8, 16] (axis=0, 52 tiles)
with l.parallel([TA], axis=[0]) as t:
    # t[0].shape = [8, 16]
    pass
```

### 1.3 l.core_parallel - Core 级并行

```python
with l.core_parallel(tensors, axis) as core_views:
    # 代码在 4 个 Core 上并行执行
    ...
```

**语义**：
- 将张量沿指定轴切分到 4 个 Core
- 每个 Core 看到更小的切片
- 必须在 `l.parallel` 内部使用

**示例**：
```python
# tile_view: [8, m, 16] -> core_view: [2, m, 16] (axis=0, 4 cores)
with l.core_parallel([tile_t], axis=[0]) as c:
    # c[0].shape = [2, m, 16]
    pass
```

### 1.4 嵌套结构

```mermaid
graph TB
    subgraph "两级并行嵌套关系"
        GLOBAL["全局张量<br/>[52, 4, N, M]"]

        subgraph "l.parallel (Tile 级)"
            T0["Tile 0<br/>[4, N, M]"]
            T1["Tile 1<br/>[4, N, M]"]
            T51["Tile 51<br/>[4, N, M]"]

            subgraph "l.core_parallel (Core 级)"
                C0["Core 0: [1, N, M]"]
                C1["Core 1: [1, N, M]"]
                C2["Core 2: [1, N, M]"]
                C3["Core 3: [1, N, M]"]
            end
        end

        GLOBAL --> T0
        GLOBAL --> T1
        GLOBAL --> T51

        T0 --> C0
        T0 --> C1
        T0 --> C2
        T0 --> C3
    end

    style GLOBAL fill:#e3f2fd
    style T0 fill:#fff3e0
    style T1 fill:#fff3e0
    style T51 fill:#fff3e0
    style C0 fill:#e8f5e9
    style C1 fill:#e8f5e9
    style C2 fill:#e8f5e9
    style C3 fill:#e8f5e9
```

典型的程序结构：

```python
@l.function
def compute(self, TA, TB, TC):
    # ===== Tile 级并行 =====
    with l.parallel([TA, TB, TC], axis=[0, 0, 0]) as t:
        tid = l.get_tile_id()  # 获取当前 Tile ID (0~51)

        # ===== Core 级并行 =====
        with l.core_parallel([t[0], t[1], t[2]], axis=[0, 0, 0]) as c:
            cid = l.get_core_id()  # 获取当前 Core ID (0~3)

            # 1. 数据加载 (TCM → L2)
            l_data = l.load(L2_ADDR, c[0])

            # 2. 计算
            l_result = l.add(L2_OUT, l_data, l_data)

            # 3. 数据存储 (L2 → TCM)
            l.store(l_result, L2_OUT, c[1])
```

---

## 2. View 系统

### 2.1 View 概念

**View（视图）** 定义了张量在当前并行上下文中的形状和访问范围。

重要特性：
- View **不复制数据**，只是逻辑划分
- 不同并行层级看到不同的 View
- View 操作只改变逻辑形状，不改变物理布局

### 2.2 View 层次结构

```mermaid
graph TB
    subgraph "View 切换流程"
        GV["Global View<br/>[52, 8, m, 16]<br/>完整张量"]
        TV["Tile View<br/>[8, m, 16]<br/>每个 Tile 的切片"]
        CV["Core View<br/>[2, m, 16]<br/>每个 Core 的切片"]

        GV -->|"l.parallel<br/>axis=0<br/>52 份"| TV
        TV -->|"l.core_parallel<br/>axis=0<br/>4 份"| CV
    end

    style GV fill:#e3f2fd
    style TV fill:#fff3e0
    style CV fill:#e8f5e9
```

**文字版本**（备用）：

```
Global View (全局视图)
    └── Tile View (tile 视图)
            └── Core View (core 视图)
```

| View 层次 | 描述 | 张量形状示例 |
|-----------|------|--------------|
| Global View | 整个张量，跨所有 Tile 和 Core | `[52, 8, m, 16]` |
| Tile View | 单个 Tile 看到的张量切片 | `[8, m, 16]` |
| Core View | 单个 Core 看到的张量切片 | `[2, m, 16]` |

### 2.3 View 切换示例

```python
# Global View: TA shape = [52, 8, m, 16]
with l.parallel([TA, TB, TC], axis=[0, 0, 0]) as t:
    # Tile View: t[0] shape = [8, m, 16]
    # （52 分给 52 个 Tile，所以 axis=0 的维度消失）

    with l.core_parallel([t[0], t[1], t[2]], axis=[0, 0, 0]) as c:
        # Core View: c[0] shape = [2, m, 16]
        # （8 分给 4 个 Core，每个 Core 得到 8/4=2）
        pass
```

---

## 3. 数据流模式

### 3.1 基本模式：Load → Compute → Store

最基本的数据流模式：

```python
with l.core_parallel([t[0], t[1]], axis=[0, 0]) as c:
    # 1. Load: TCM → L2
    l_a = l.load(L2_INPUT, c[0])
    l_b = l.load(L2_INPUT + 0x10000, c[1])
    l.synchronize(l_b, sb=1, wb=-1)

    # 2. Compute: 在 L2 上计算
    l_c = l.add(L2_OUTPUT, l_a, l_b)
    l.synchronize(l_c, sb=2, wb=1)

    # 3. Store: L2 → TCM
    l.store(l_c, L2_OUTPUT, c[2])
    l.synchronize(res, sb=15, wb=2)
```

### 3.2 数据并行（Data Parallelism）

每个 Tile/Core 处理独立的数据分片：

```python
# 输入: [52, 4, N, M]
# 每个 Tile 处理 [4, N, M]
# 每个 Core 处理 [N, M]

with l.parallel([TA, TB], axis=[0, 0]) as t:
    with l.core_parallel([t[0], t[1]], axis=[0, 0]) as c:
        # 完全独立的计算，无需通信
        l_a = l.load(addr, c[0])
        l_result = l.add(addr, l_a, l_a)
        l.store(l_result, addr, c[1])
```

### 3.3 并行分化

不同 Tile 或 Core 可以执行不同的代码路径：

```python
with l.parallel([TA, TB], axis=[0, 0]) as t:
    tid = l.get_tile_id()

    with l.core_parallel([t[0], t[1]], axis=[0, 0]) as c:
        cid = l.get_core_id()

        # Tile 级分化：不同 Tile 执行不同逻辑
        if tid == 0:
            # Tile 0 作为 Hub，负责汇总和广播
            ...
        else:
            # 其他 Tile 发送数据到 Tile 0
            ...

        # Core 级分化：不同 Core 执行不同逻辑
        if cid == 0:
            # Core 0 负责归约
            ...
```

**分化场景**：

| 分化类型 | 条件 | 典型用途 |
|----------|------|----------|
| Tile 分化 | `if tid == 0` | Gather-Reduce-Broadcast 中的 Hub 角色 |
| Core 分化 | `if cid == 0` | Core 间归约后的广播 |
| 边界处理 | `if tid == 51` | 流水线中的最后一个 Tile |

**时序语义**：`if tid == 0` 不只是条件分支，它隐含时序关系：

```python
if tid == 0:
    # 2. 后执行：此时 Tile 0 的 L2 已有其他 Tile 发来的数据
    l_gathered = l.make_tensor_view(addr=L2_GATHER, shape=[52, 32, 1])
    l_reduced = l.reduce(addr, l_gathered, axis=[0])
else:
    # 1. 先执行：其他 Tile 发送数据到 Tile 0
    l.noc_gather(addr, local_data, base_id=0)
```

执行顺序：
```
时间 →
─────────────────────────────────────────────────────
Tile 1~51:  else 分支 (noc_gather)  →  等待 broadcast
Tile 0:     等待数据到达            →  if 分支 (reduce + broadcast)
─────────────────────────────────────────────────────
```

### 3.4 流水线（Pipeline）

数据沿 Ring 拓扑传递：

```python
with l.parallel([TA, TB], axis=[0, 0]) as t:
    tid = l.get_tile_id()

    with l.core_parallel([t[0], t[1]], axis=[0, 0]) as c:
        l_data = l.load(addr, c[0])

        # 等待前一个 Tile 的数据（非 Tile 0）
        if tid != 0:
            l.synchronize(None, inter_wb=1)

        # 处理数据
        l_processed = l.add(addr, l_data, l_data)

        # 发送到下一个 Tile（非最后一个 Tile）
        if tid != 51:
            l.noc_write(l_processed, dst_addr=addr, dst_tile="ring_next")
            l.synchronize(None, inter_sb=1)

        l.store(l_processed, addr, c[1])
```

---

## 4. 同步模型

### 4.1 l.synchronize 用法

```python
l.synchronize(tensor, sb=0, wb=0, inter_sb=None, inter_wb=None)
```

| 参数 | 说明 |
|------|------|
| `tensor` | 要同步的张量（可以为 None） |
| `sb` | 本地 set barrier |
| `wb` | 本地 wait barrier |
| `inter_sb` | Tile 间 set barrier |
| `inter_wb` | Tile 间 wait barrier |

Barrier 追踪的是 tensor 的 **definer**（定义该 tensor 的操作）：

```python
l_a = l.load(addr, c[0])           # l_a 的 definer 是 load 操作
l.synchronize(l_a, sb=1, wb=-1)    # load 完成后 set barrier 1

l_b = l.add(addr, l_a, l_a)        # l_b 的 definer 是 add 操作
l.synchronize(l_b, sb=2, wb=1)     # wait barrier 1，add 完成后 set barrier 2
```

### 4.2 同步示例

```python
# 本地同步：等待 barrier 1，设置 barrier 2
l.synchronize(tensor, sb=2, wb=1)

# 跨 Tile 同步：信号其他 Tile
l.synchronize(tensor, inter_sb=2)

# 跨 Tile 同步：等待其他 Tile
l.synchronize(None, inter_wb=2)

# 组合使用
l.synchronize(tensor, sb=2, wb=1, inter_sb=3, inter_wb=2)
```

### 4.3 典型同步模式

**Load-Compute-Store 同步**：

```python
l_a = l.load(addr, c[0])
l.synchronize(l_a, sb=1, wb=15)      # 等待上一轮 store，信号 load 完成

l_c = l.add(addr, l_a, l_a)
l.synchronize(l_c, sb=2, wb=1)       # 等待 load，信号 compute 完成

l.store(l_c, addr, c[1])
l.synchronize(res, sb=15, wb=2)      # 等待 compute，信号 store 完成
```

**NOC 通信同步**：

```python
# Gather 侧（发送方）
l.synchronize(data, inter_sb=6)      # 通知接收方数据已发送

# Reduce 侧（接收方）
l.synchronize(None, inter_wb=6)      # 等待所有发送方

# Broadcast 侧
l.synchronize(data, inter_sb=7)      # 通知所有 Tile 广播完成

# 接收广播侧
l.synchronize(None, inter_wb=7)      # 等待广播完成
```

---

## 5. 编程原则

NNRT-L 的设计目标是给开发者提供对硬件的最大控制权，以实现高效调度，同时也便于 AI 编程助手生成高性能代码。

### 5.1 显式控制

NNRT-L 采用**显式控制**的编程模型：

1. **手动内存管理** - 开发者显式指定 L2 地址
2. **手动同步控制** - 开发者显式设置 barrier
3. **手动通信编排** - 开发者显式调用 NOC 原语

### 5.2 设计原则

| 原则 | 说明 |
|------|------|
| 只提供基础原语 | 复杂操作需要用原语组合实现 |
| 显式优于隐式 | 所有地址、同步点由开发者指定 |
| 组合优于封装 | 提供可组合的小操作 |

### 5.3 地址规划

开发者需要手动规划 L2 地址空间：

```python
# 典型的地址分配
L2_INPUT    = 0x0        # 输入数据区
L2_TEMP     = 0x10000    # 中间结果区
L2_OUTPUT   = 0x20000    # 输出数据区
L2_RECV     = 0x30000    # NOC 接收缓冲区
```

---

## 6. 小结

### 关键概念

| 概念 | 说明 |
|------|------|
| 两级并行 | Tile 级 (52) + Core 级 (4) |
| View 系统 | 逻辑划分，不复制数据 |
| 数据流 | Load → Compute → Store |
| 同步 | 本地 barrier + 跨 Tile barrier |

### 常见模式

| 模式 | 适用场景 |
|------|----------|
| 数据并行 | 独立元素操作 |
| Gather-Reduce-Broadcast | 全局归约 |
| Pipeline | 数据流处理 |

### 设计原则总结

| 原则 | 原因 |
|------|------|
| 显式控制 | 硬件特性 + 性能可预测性 |
| 两级并行 | 硬件架构自然映射 |
| 零拷贝 View | 内存资源有限 |
| 手动地址管理 | L2 稀缺 + NOC 协调需要 |

---

## 下一步

理解编程模型后，继续阅读：
- [语言参考](04-language-reference.md) - 完整的 API 文档
