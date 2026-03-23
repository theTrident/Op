# NOC (Network-on-Chip) IR Operations

本模块定义了用于单芯片内 **tile 间通信** 的 IR 操作。

由于 nnrt-l 的编程模型需要用户**手动指定地址和同步关系**，只提供基础的 NOC 原语操作。
复杂的多步操作（如 AllReduce、ReduceScatter、AllGather）需要用户使用这些原语手动组合实现。

## 目录

- [核心概念](#核心概念)
- [API 概览](#api-概览)
- [Tile ID 操作](#tile-id-操作)
- [Barrier 同步](#barrier-同步)
- [点对点通信](#点对点通信)
- [使用示例](#使用示例)
- [底层实现映射](#底层实现映射)

---

## 核心概念

### 硬件架构

```
+-------------------------------------------------------------------+
|                            Tile 0                                 |
|  +-------------------+                                            |
|  |        TCM        |  <-- Tile 级共享 TCM                        |
|  +-------------------+                                            |
|                                                                   |
|  +------------+  +------------+  +------------+  +------------+   |
|  |   Core 0   |  |   Core 1   |  |   Core 2   |  |   Core 3   |   |
|  +------------+  +------------+  +------------+  +------------+   |
|  |     L2     |  |     L2     |  |     L2     |  |     L2     |   |
|  | (64KB/Core)|  | (64KB/Core)|  | (64KB/Core)|  | (64KB/Core)|   |
|  +------------+  +------------+  +------------+  +------------+   |
+----------------------------------+--------------------------------+
                                   |
=====================================NOC=================================
                                   |
+----------------------------------+--------------------------------+
|                            Tile 1                                 |
|  +-------------------+                                            |
|  |        TCM        |                                            |
|  +-------------------+                                            |
|  +------------+  +------------+  +------------+  +------------+   |
|  |   Core 0   |  |   Core 1   |  |   Core 2   |  |   Core 3   |   |
|  |     L2     |  |     L2     |  |     L2     |  |     L2     |   |
|  +------------+  +------------+  +------------+  +------------+   |
+-------------------------------------------------------------------+
                                 ...
                         (共 52 个 Tile)
```

### 内存层次

```
┌─────────────────────────────────────────────────────────────┐
│                         Tile                                │
│  ┌───────────────────────────────────────────────────────┐  │
│  │                       TCM                             │  │
│  │                                                       │  │
│  └───────────────────────────────────────────────────────┘  │
│                                                             │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐         │
│  │ Core 0  │  │ Core 1  │  │ Core 2  │  │ Core 3  │         │
│  │┌───────┐│  │┌───────┐│  │┌───────┐│  │┌───────┐│         │
│  ││  L2   ││  ││  L2   ││  ││  L2   ││  ││  L2   ││         │
│  ││ 64KB  ││  ││ 64KB  ││  ││ 64KB  ││  ││ 64KB  ││         │
│  │└───────┘│  │└───────┘│  │└───────┘│  │└───────┘│         │
│  └─────────┘  └─────────┘  └─────────┘  └─────────┘         │
│         total L2 = 4 × 64KB = 256KB per Tile                │
└─────────────────────────────────────────────────────────────┘
```

### 关键术语

| 术语 | 说明 |
|------|------|
| **Tile** | 处理单元，每芯片通常52个tile |
| **Core** | 每个tile内的计算核心，每tile 4个 |
| **L2** | 每个Core的本地缓存 (64KB/Core, 256KB/Tile) |
| **TCM** | Tightly Coupled Memory，Tile级共享 |
| **NOC** | 片上网络，用于tile间数据传输 |
| **Barrier** | 同步机制，分本地(local)和跨tile(inter)两种 |

### 数据流路径

```
外部内存 (DDR)
      ↓ (DMA)
    TCM (Tile级)
      ↓ (RDMA)
    L2 (Core级)  ←→  NOC  ←→  其他Tile的L2/TCM
      ↓ (计算)
   Core 计算单元
      ↓ (WDMA)
    L2 → TCM → DDR
```

---

## API 概览

### 分类速查表

| 类别 | API | 说明 |
|------|-----|------|
| **ID获取** | `get_tile_id`, `get_tile_num`, `get_core_id`, `get_core_num` | 获取 tile/core ID |
| **同步** | `synchronize(sb=, wb=, inter_sb=, inter_wb=)` | 本地和跨tile同步 |
| **Barrier** | `noc_barrier`, `set_barrier_semaphore` | 全局barrier和信号量配置 |
| **点对点** | `noc_write`, `noc_read` | 同步读写 |

### 已删除的操作

以下操作因需要多步实现，与手动控制模型冲突，已被删除：

| 操作 | 删除原因 |
|------|----------|
| `get_ring_neighbor` | Ring 计算可由用户自行实现 |
| `noc_write_async`, `noc_read_async`, `noc_wait` | 异步操作增加复杂度 |
| `noc_ring_send_recv` | Ring 模式用 noc_write/read 实现 |
| `noc_allreduce`, `noc_reduce_scatter`, `noc_allgather` | 内部需要多步实现 |
| `set_addr_mapping` | 高级地址映射，暂不需要 |

---

## Tile ID 操作

### GetTileId

获取当前 tile 的逻辑 ID。

```python
# IR 层
from nnrt_l.ir.noc import GetTileId

tid = GetTileId()
# tid.res: Value (IndexType), 范围 0 ~ tile_num-1
```

```python
# nnrt-l 语言层
tid = l.get_tile_id()
```

### GetTileNum

获取参与并行计算的 tile 总数。

```python
from nnrt_l.ir.noc import GetTileNum

num = GetTileNum()
# num.res: Value (IndexType), 通常为 52
```

```python
# nnrt-l 语言层
num = l.get_tile_num()
```

### GetCoreId

获取当前 core 的 ID。

```python
from nnrt_l.ir.noc import GetCoreId

cid = GetCoreId()
# cid.res: Value (IndexType), 范围 0 ~ 3
```

```python
# nnrt-l 语言层
cid = l.get_core_id()
```

### GetCoreNum

获取每个 tile 内的 core 总数。

```python
from nnrt_l.ir.noc import GetCoreNum

cnum = GetCoreNum()
# cnum.res: Value (IndexType), 通常为 4
```

```python
# nnrt-l 语言层
cnum = l.get_core_num()
```

---

## Barrier 同步

### Barrier 类型

| 类型 | API | 使用场景 |
|------|-----|----------|
| **本地 barrier** | `synchronize(sb=, wb=)` | 同一 tile 内 kernel 间同步 |
| **跨 tile barrier** | `synchronize(inter_sb=, inter_wb=)` | 不同 tile 间同步（三次握手） |
| **全局 barrier** | `noc_barrier(id)` | 所有 tile 全局同步点 |

### synchronize 扩展参数

```python
# nnrt-l 语言层
l.synchronize(tensor, sb=0, wb=0, inter_sb=None, inter_wb=None)

# 参数说明:
#   sb:       本地 send barrier (tile 内)
#   wb:       本地 wait barrier (tile 内)
#   inter_sb: 跨 tile send barrier (信号其他 tile)
#   inter_wb: 跨 tile wait barrier (等待其他 tile)
```

### 跨 Tile 同步示例

```python
# 信号其他 tile "数据准备好了"
l.synchronize(data, sb=1, inter_sb=2)

# 等待其他 tile 的信号
l.synchronize(None, inter_wb=2)

# 同时信号和等待
l.synchronize(data, sb=2, wb=1, inter_sb=3, inter_wb=2)
```

### NocBarrier

全局 tile 同步屏障，所有 tile 必须到达此点。

```python
from nnrt_l.ir.noc import NocBarrier

NocBarrier(barrier_id=5)  # 所有 tile 必须到达此点
```

```python
# nnrt-l 语言层
l.noc_barrier(5)
```

### SetBarrierSemaphore

设置 barrier 的信号量数量，控制 barrier 需要收到多少个信号才触发。

```python
from nnrt_l.ir.noc import SetBarrierSemaphore

# 设置 barrier 1 需要收到 51 个信号才触发（52 个 tile 的场景）
SetBarrierSemaphore(barrier_id=1, count=51)
```

```python
# nnrt-l 语言层
tile_num = l.get_tile_num()
l.set_barrier_semaphore(1, tile_num - 1)  # 配置信号量

# 使用：每个 tile 发送信号，等待所有 tile 完成
l.synchronize(data, inter_sb=1)   # 每个 tile 发送信号
l.synchronize(None, inter_wb=1)   # 等待所有信号到达
```

### 三次握手模式

NOC 通信需要三次握手来保证数据完整性：

```
写操作握手:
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
  synchronize(inter_wb=2) ←───────────────┤  确认写完成
       │                                  │
```

---

## 点对点通信

### NocWrite

将本地 L2 数据写入远程 tile。

```python
from nnrt_l.ir.noc import NocWrite, TileAddress

# 写入指定 tile
NocWrite(src=local_tensor, dst_addr=0x10000, dst_tile=5)

# 广播到所有 tile
NocWrite(src=local_tensor, dst_addr=0x10000, dst_tile=TileAddress.BROADCAST)

# 写入 ring 的下一个 tile
NocWrite(src=local_tensor, dst_addr=0x10000, dst_tile=TileAddress.RING_NEXT)
```

```python
# nnrt-l 语言层
l.noc_write(local_data, dst_addr=0x10000, dst_tile=5)
l.noc_write(local_data, dst_addr=0x10000, dst_tile="broadcast")
l.noc_write(local_data, dst_addr=0x10000, dst_tile="ring_next")
```

### TileAddress 常量

| 常量 | 说明 |
|------|------|
| `TileAddress.BROADCAST` | 广播到所有 tile |
| `TileAddress.RING_NEXT` | Ring 拓扑的下一个 tile |
| `TileAddress.RING_PREV` | Ring 拓扑的上一个 tile |
| `TileAddress.HUB` | Hub tile (tile 0) |

### NocRead

从远程 tile 读取数据到本地 L2。

```python
from nnrt_l.ir.noc import NocRead

result = NocRead(
    l2_addr=0x20000,      # 本地 L2 目标地址
    src_addr=0x10000,     # 远程源地址
    src_tile=3,           # 源 tile ID
    src_loc="l2",         # 源位置 ("l2" 或 "tcm")
    res_type=tensor_type
)
# result.res: 接收到的数据
```

```python
# nnrt-l 语言层
recv_data = l.noc_read(l2_addr=0x20000, src_addr=0x10000, src_tile=3)
```

---

## 使用示例

### 示例1: Tile 0 广播数据

```python
from AGOPS import nnrt_l as l

class BroadcastTask:
    @l.function
    def compute(self, TA: l.SHTensor, TB: l.SHTensor):
        """Tile 0 加载数据并广播到所有 tile"""
        L2_DATA = 0x0
        L2_RECV = 0x10000

        with l.parallel([TA, TB], axis=[0, 0]) as t:
            tid = l.get_tile_id()

            with l.core_parallel([t[0], t[1]], axis=[0, 0]) as c:
                if tid == 0:
                    # Tile 0: 加载并广播
                    l_data = l.load(L2_DATA, c[0])
                    l.synchronize(l_data, sb=1, wb=-1)

                    l.noc_write(l_data, dst_addr=L2_RECV, dst_tile="broadcast")
                    l.synchronize(l_data, inter_sb=2)  # 信号广播完成

                # 所有 tile 等待广播完成
                l.synchronize(None, inter_wb=2)

                # 存储结果
                l_recv = l.load(L2_RECV, c[0])
                res = l.store(l_recv, L2_RECV, c[1])
                l.synchronize(res, sb=15, wb=-1)
```

### 示例2: Pipeline 数据传递

```python
from AGOPS import nnrt_l as l

class PipelineTask:
    @l.function
    def compute(self, TA: l.SHTensor, TB: l.SHTensor):
        """数据沿 ring 传递: Tile 0 -> Tile 1 -> ... -> Tile N-1"""
        L2_INPUT = 0x0
        L2_RECV = 0x10000
        L2_OUTPUT = 0x20000

        with l.parallel([TA, TB], axis=[0, 0]) as t:
            tid = l.get_tile_id()

            with l.core_parallel([t[0], t[1]], axis=[0, 0]) as c:
                # 加载本地数据
                l_data = l.load(L2_INPUT, c[0])
                l.synchronize(l_data, sb=1, wb=-1)

                # 等待前一个 tile 的数据（非 tile 0）
                l.synchronize(None, inter_wb=1)

                # 处理数据
                l_processed = l.add(L2_OUTPUT, l_data, l_data)
                l.synchronize(l_processed, sb=2, wb=1)

                # 发送到下一个 tile（非最后一个 tile）
                l.noc_write(l_processed, dst_addr=L2_RECV, dst_tile="ring_next")
                l.synchronize(l_processed, inter_sb=2)

                # 存储结果
                res = l.store(l_processed, L2_OUTPUT, c[1])
                l.synchronize(res, sb=15, wb=2)
```

### 示例3: Gather-Reduce-Broadcast 模式

这是实现全局规约的基本模式（手动实现 AllReduce 的一种方式）：

```python
from AGOPS import nnrt_l as l

class GatherReduceBroadcastTask:
    @l.function
    def compute(self, TA: l.SHTensor, TB: l.SHTensor):
        """
        手动实现 AllReduce:
        1. 所有 tile 发送数据到 tile 0 (Gather)
        2. Tile 0 执行 reduce
        3. Tile 0 广播结果 (Broadcast)
        """
        L2_LOCAL = 0x0
        L2_GATHER = 0x10000
        L2_RESULT = 0x20000

        with l.parallel([TA, TB], axis=[0, 0]) as t:
            tid = l.get_tile_id()

            with l.core_parallel([t[0], t[1]], axis=[0, 0]) as c:
                # 加载本地数据
                l_data = l.load(L2_LOCAL, c[0])
                l.synchronize(l_data, sb=1, wb=-1)

                if tid == 0:
                    # Tile 0: 等待其他 tile 发送数据
                    l.noc_barrier(1)

                    # 执行 reduce（这里简化为加载 gather 的数据）
                    l_gathered = l.load(L2_GATHER, c[0])
                    l.synchronize(l_gathered, sb=2, wb=1)

                    # 广播结果
                    l.noc_write(l_gathered, dst_addr=L2_RESULT, dst_tile="broadcast")
                    l.synchronize(l_gathered, inter_sb=3)
                else:
                    # 其他 tile: 发送数据到 tile 0
                    l.noc_write(l_data, dst_addr=L2_GATHER, dst_tile="hub")
                    l.noc_barrier(1)

                # 所有 tile 等待广播完成
                l.synchronize(None, inter_wb=3)

                # 存储结果
                l_result = l.load(L2_RESULT, c[0])
                res = l.store(l_result, L2_RESULT, c[1])
                l.synchronize(res, sb=15, wb=-1)
```

---

## 底层实现映射

### IR Operation → Kernel 映射

| IR Operation | 底层 Kernel | BufferType |
|--------------|-------------|------------|
| `NocWrite` | `KlWDMA` | `NOC_L2` / `NOC_TCM` |
| `NocRead` | `KlRDMA` | `NOC_L2` / `NOC_TCM` |

### TileAddress → addr_id 映射

| TileAddress | addr_id | 物理含义 |
|-------------|---------|----------|
| `BROADCAST` | 6 | 0x7f (所有 tile) |
| `RING_NEXT` | 0 | ring_map[(lid+1) % N] |
| `RING_PREV` | 15 | ring_map[(lid-1+N) % N] |
| `HUB` | 5 | ring_map[0] |

### Barrier 映射

| synchronize 参数 | Kernel 参数 |
|-----------------|-------------|
| `sb=id` | `set_sbarrier([id])` |
| `wb=id` | `set_wbarrier([id])` |
| `inter_sb=id` | `set_inter_sbarrier([id])` |
| `inter_wb=id` | `set_inter_wbarrier([id])` |

---

## 注意事项

1. **L2 地址管理**: 开发者需手动规划 L2 地址，避免冲突
2. **Barrier 范围**: barrier_id 范围为 0-15，需合理分配
3. **死锁避免**: 确保 `inter_wb` 总在对应 `inter_sb` 之后执行
4. **三次握手**: NOC 写操作需要接收方先 ready，发送方再写入，最后确认完成
5. **手动组合**: AllReduce 等复杂操作需要用基础原语手动实现
