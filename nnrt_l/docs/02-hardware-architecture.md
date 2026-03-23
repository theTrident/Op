# 硬件架构

本章介绍 DB500 NPU 的硬件架构，帮助您理解 NNRT-L 编程模型的硬件基础。

---

## 1. DB500 硬件模型

### 1.1 整体架构

DB500 是一个**多 Tile 并行处理器**，单芯片包含 **52 个 Tile**，每个 Tile 内有 **4 个 Core**。

```
+------------------------------- 单芯片 (Chip) -------------------------------+
|                                                                              |
|  +--------+  +--------+  +--------+       +--------+  +--------+             |
|  | Tile 0 |  | Tile 1 |  | Tile 2 |  ...  | Tile50 |  | Tile51 |             |
|  +--------+  +--------+  +--------+       +--------+  +--------+             |
|       |           |           |               |           |                  |
|       +===========+===========+===============+===========+                  |
|                           NOC (片上网络)                                      |
+------------------------------------------------------------------------------+

总计: 52 Tiles × 4 Cores = 208 个计算核心
```

### 1.2 Tile 内部结构

每个 Tile 包含 4 个 Core、共享的 TCM 内存，以及 3 个 DMA 引擎：

```
+-------------------------------------------------------------------+
|                            Tile                                    |
|  +-----------------------------------------------------------+    |
|  |                       TCM (384MB)                          |    |
|  |                    Tile 级共享内存                           |    |
|  +-----------------------------------------------------------+    |
|        ↑                    ↑                    ↑                 |
|     [RDMA]              [WDMA]               [TDMA]                |
|        ↓                    ↓                    ↓                 |
|  +------------+  +------------+  +------------+  +------------+   |
|  |   Core 0   |  |   Core 1   |  |   Core 2   |  |   Core 3   |   |
|  +------------+  +------------+  +------------+  +------------+   |
|  |     L2     |  |     L2     |  |     L2     |  |     L2     |   |
|  |  256 KB    |  |  256 KB    |  |  256 KB    |  |  256 KB    |   |
|  +------------+  +------------+  +------------+  +------------+   |
|                                                                   |
|          Total L2 = 4 × 256KB = 1MB per Tile                      |
+-------------------------------------------------------------------+
```

**DMA 引擎**：

| DMA 类型 | 全称 | 功能 | NNRT-L 对应 |
|----------|------|------|-------------|
| RDMA | Read DMA | TCM → L2（读取数据到 L2） | `l.load()` |
| WDMA | Write DMA | L2 → TCM（写回数据到 TCM） | `l.store()` |
| TDMA | Tile DMA | L2 → L2 或 TCM → TCM（同级内存间搬运） | `l.core_merge()` 等 |

### 1.3 Core 内部结构

每个 Core 包含两个计算部件：

```
+--------------------------------------------------+
|                      Core                         |
|  +--------------------------------------------+  |
|  |                 L2 (256KB)                  |  |
|  +--------------------------------------------+  |
|                        ↓                          |
|  +-------------------+  +---------------------+   |
|  |  Vector 计算部件   |  |  Tensor 计算部件    |   |
|  |                   |  |                     |   |
|  |  +-------------+  |  |   用于矩阵乘法       |   |
|  |  | L1 Buffer   |  |  |                     |   |
|  |  |   16 KB     |  |  |                     |   |
|  |  +-------------+  |  |                     |   |
|  +-------------------+  +---------------------+   |
+--------------------------------------------------+
```

| 部件 | 功能 | 说明 |
|------|------|------|
| Vector 计算部件 | 向量运算 | 包含 16KB L1 Buffer |
| Tensor 计算部件 | 矩阵乘法 | 用于 MatMul 等操作 |

> **注意**：NNRT-L 不涉及 L1 Buffer 的分配，L1 由 AGOPS Kernel 内部管理。NNRT-L 用户只需关注 L2 地址规划。

### 1.4 关键参数

| 参数 | 值 | 说明 |
|------|-----|------|
| Tile 数量 | 52 | 单芯片 Tile 总数 |
| Core 数量 | 4 | 每 Tile 的 Core 数 |
| L2 大小 | 256 KB | 每 Core 的 L2 缓存 |
| L2 总量 | 1 MB | 每 Tile 的 L2 总量 (0x100000) |

---

## 2. 内存层次

### 2.1 内存层级图

```mermaid
graph TB
    subgraph "内存层次结构"
        TCM["TCM (Tile 级)<br/>容量: 384MB/Tile<br/>访问: 中"]
        L2["L2 (Core 级)<br/>容量: 256KB/Core<br/>访问: 快"]
        CORE["Core 计算单元"]
    end

    TCM -->|"RDMA<br/>(l.load)"| L2
    L2 -->|"WDMA<br/>(l.store)"| TCM
    L2 --> CORE
    CORE --> L2

    style TCM fill:#fff3e0
    style L2 fill:#e8f5e9
    style CORE fill:#fce4ec
```

**文字版本**（备用）：

```
┌─────────────────────────────────────────────────────────────┐
│                      TCM (Tile 级)                          │
│               Tile 内共享，384MB/Tile                        │
└─────────────────────────────────────────────────────────────┘
                              ↓ RDMA (l.load)
┌─────────────────────────────────────────────────────────────┐
│                      L2 (Core 级)                           │
│                 Core 私有，256KB/Core                        │
│                 计算操作的直接操作数来源                       │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                      Core 计算单元                           │
│                      执行实际计算                             │
└─────────────────────────────────────────────────────────────┘
```

### 2.2 内存特性对比

| 内存类型 | 层级 | 容量 | 访问速度 | 共享范围 |
|----------|------|------|----------|----------|
| TCM | Tile | 384MB | 中 | Tile 内 |
| L2 | Core | 256KB | 快 | Core 私有 |

### 2.3 数据流路径

```mermaid
graph LR
    subgraph "Tile A"
        TCM_A["TCM"]
        L2_A["L2"]
        CORE_A["Core"]
    end

    subgraph "Tile B"
        L2_B["L2"]
        TCM_B["TCM"]
    end

    TCM_A -->|"1. RDMA<br/>(l.load)"| L2_A
    L2_A -->|"2. 计算"| CORE_A
    CORE_A -->|"3. 结果"| L2_A
    L2_A -->|"4. WDMA<br/>(l.store)"| TCM_A

    L2_A <-->|"NOC<br/>(l.noc_write/read)"| L2_B
    L2_A <-->|"NOC"| TCM_B

    style L2_A fill:#e8f5e9
    style L2_B fill:#e8f5e9
```

**文字版本**（备用）：

```
    TCM (Tile级)
      ↓ (RDMA / l.load)
    L2 (Core级)  ←→  NOC  ←→  其他 Tile 的 L2/TCM
      ↓ (计算)
   Core 计算单元
      ↓ (WDMA / l.store)
    L2 → TCM
```

**在 NNRT-L 中**：
- `l.load()` 对应 RDMA（TCM → L2）
- `l.store()` 对应 WDMA（L2 → TCM）
- 计算操作在 L2 上执行

---

## 3. 并行层次

### 3.1 两级并行模型

```
               Global (全局)
                    │
        ┌───────────┼───────────┐
        ↓           ↓           ↓
     Tile 0      Tile 1  ...  Tile 51    ← l.parallel (Tile 级并行)
        │           │           │
    ┌───┴───┐   ┌───┴───┐   ┌───┴───┐
    ↓   ↓   ↓   ↓   ↓   ↓   ↓   ↓   ↓
   C0  C1  C2  C0  C1  C2  C0  C1  C2    ← l.core_parallel (Core 级并行)
   C3       C3       C3
```

### 3.2 并行层级说明

| 层级 | API | 并行度 | 说明 |
|------|-----|--------|------|
| Tile 级 | `l.parallel` | 52 | 将工作分配到 52 个 Tile |
| Core 级 | `l.core_parallel` | 4 | 在每个 Tile 内分配到 4 个 Core |
| 总并行度 | - | 208 | 52 × 4 = 208 个执行单元 |

### 3.3 并行嵌套规则

```python
# 正确：Tile 并行包含 Core 并行
with l.parallel([TA], axis=[0]) as t:        # Tile 级
    with l.core_parallel([t[0]], axis=[0]) as c:  # Core 级
        # 计算代码
        pass

# 错误：不能单独使用 Core 并行
with l.core_parallel([TA], axis=[0]) as c:  # ❌ 必须在 parallel 内部
    pass
```

---

## 4. NOC（片上网络）

### 4.1 NOC 概述

NOC（Network-on-Chip）连接所有 52 个 Tile，支持：
- 点对点通信
- 广播
- 环形拓扑

```mermaid
graph TB
    subgraph "NOC 拓扑结构"
        T0["Tile 0<br/>(Hub)"]
        T1["Tile 1"]
        T2["Tile 2"]
        T3["..."]
        T50["Tile 50"]
        T51["Tile 51"]

        T0 --- T1
        T1 --- T2
        T2 --- T3
        T3 --- T50
        T50 --- T51
        T51 --- T0
    end

    subgraph "通信模式"
        P2P["点对点<br/>noc_write/read"]
        BC["广播<br/>dst_tile='broadcast'"]
        RING["环形<br/>dst_tile='ring_next'"]
    end

    style T0 fill:#ffcc80
    style T1 fill:#e1f5fe
    style T2 fill:#e1f5fe
    style T50 fill:#e1f5fe
    style T51 fill:#e1f5fe
```

**文字版本**（备用）：

```
+--------+     +--------+     +--------+
| Tile 0 |─────| Tile 1 |─────| Tile 2 |───...
+--------+     +--------+     +--------+
    │              │              │
====│==============│==============│========= NOC
    │              │              │
+--------+     +--------+     +--------+
| Tile51 |─────| Tile50 |─────| Tile49 |───...
+--------+     +--------+     +--------+
```

### 4.2 通信模式

| 模式 | API | 说明 |
|------|-----|------|
| 点对点 | `noc_write`, `noc_read` | 指定 Tile 间通信 |
| 广播 | `noc_broadcast` | 一对多通信 |
| 收集 | `noc_gather` | 多对一通信 |
| Ring | `dst_tile="ring_next"` | 环形拓扑邻居通信 |

### 4.3 预定义 Tile 地址

| 地址常量 | 说明 |
|----------|------|
| `"broadcast"` | 广播到所有 Tile |
| `"ring_next"` | Ring 拓扑的下一个 Tile |
| `"ring_prev"` | Ring 拓扑的上一个 Tile |
| `"hub"` | Hub Tile (Tile 0) |

### 4.4 带宽与延迟

NOC 通信相比本地 L2 访问有更高的延迟，因此：
- 尽量减少跨 Tile 通信
- 使用 barrier 确保数据完整性
- 合理规划通信模式（如 Gather-Reduce-Broadcast）

---

## 5. 同步机制

### 5.1 Barrier 类型

| 类型 | 参数 | 范围 | 说明 |
|------|------|------|------|
| 本地 Barrier | `sb`, `wb` | Tile 内 | 同一 Tile 内的 Core 同步 |
| 跨 Tile Barrier | `inter_sb`, `inter_wb` | 跨 Tile | 不同 Tile 间同步 |

### 5.2 Barrier 工作机制

从硬件角度，Barrier 是一种同步原语：

- **Set Barrier (sb)**：操作完成时设置指定 barrier ID
- **Wait Barrier (wb)**：操作开始前等待指定 barrier ID 被 set

```
操作 A (sb=1)                    操作 B (wb=1)
    │                                │
    ├──── 执行中 ────┐               │ 等待 barrier 1
    │                │               │
    └── set barrier 1 ──────────────→├── barrier 1 已 set，开始执行
                                     │
                                     └── 执行完成
```

**核心规则**：wait barrier 的操作会等待 set 该 barrier 的操作完成。

```python
# 示例：load 完成后才能 compute
l_a = l.load(addr, tensor)
l.synchronize(l_a, sb=1, wb=-1)  # load 完成后 set barrier 1

l_b = l.add(addr, l_a, l_a)
l.synchronize(l_b, sb=2, wb=1)   # wait barrier 1，完成后 set barrier 2
```

**Barrier ID 范围**：0-15（硬件限制）

### 5.3 三次握手协议

NOC 通信需要三次握手确保数据完整性：

```
接收方                              发送方
   │                                  │
   ├── synchronize(inter_sb=1) ─────→ │  "Buffer 准备好了"
   │                                  │
   │                synchronize(inter_wb=1)  等待接收方
   │                                  │
   │ ←─────────── noc_write ──────────┤  写入数据
   │                                  │
   │                synchronize(inter_sb=2)  "写完成"
   │                                  │
synchronize(inter_wb=2) ←─────────────┤  确认写完成
   │                                  │
```

---

## 6. 地址空间

### 6.1 L2 地址规划

每个 Core 有 256KB (0x40000) L2 空间：

```python
# 典型地址分配
L2_INPUT    = 0x0        # 输入数据区
L2_TEMP     = 0x10000    # 中间结果区
L2_OUTPUT   = 0x20000    # 输出数据区

# 按 Group 分配（每 Group 32KB）
L2_G0 = 0x0              # Group 0 (0x00000)
L2_G1 = 32 * 1024        # Group 1 (0x08000)
L2_G2 = 32 * 1024 * 2    # Group 2 (0x10000)
L2_G3 = 32 * 1024 * 3    # Group 3 (0x18000)
# ... 最多 8 个 Group
```

### 6.2 跨 Core L2 寻址

在 Core 间通信时，需要考虑 L2 地址偏移：

```
Core 0 L2: 0x00000 - 0x3FFFF
Core 1 L2: 0x40000 - 0x7FFFF  (+ L2_SIZE)
Core 2 L2: 0x80000 - 0xBFFFF  (+ 2 * L2_SIZE)
Core 3 L2: 0xC0000 - 0xFFFFF  (+ 3 * L2_SIZE)

L2_SIZE = 256KB = 0x40000
Tile L2 Total = 1MB = 0x100000
```

### 6.3 内存对齐要求

DMA 传输通常需要 128B 对齐：

```python
# 数据大小计算（以 128B 为单位）
data_size_128b = (data_bytes + 127) // 128

# Stride 计算
L2_STRIDE_UNIT = 256 * 1024 // 128  # = 2048
```

---

## 7. 小结

### 关键要点

1. **52 Tiles × 4 Cores**：总计 208 个并行执行单元
2. **两级内存**：TCM → L2，越靠近 Core 越快
3. **显式控制**：手动管理地址和同步
4. **NOC 通信**：Tile 间通过片上网络交换数据

### NNRT-L 与硬件的映射

| NNRT-L 概念 | 硬件对应 |
|-------------|----------|
| `l.parallel` | Tile 级并行 (52 Tiles) |
| `l.core_parallel` | Core 级并行 (4 Cores) |
| `l.load` | RDMA (TCM → L2) |
| `l.store` | WDMA (L2 → TCM) |
| `l.add` 等计算 | Core 计算单元 |
| `l.noc_*` | NOC 通信 |
| `l.synchronize` | Barrier 同步 |

---

## 下一步

了解硬件架构后，继续阅读：
- [编程模型](03-programming-model.md) - 学习 View 系统和编程模式
