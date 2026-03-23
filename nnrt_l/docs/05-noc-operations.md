# NOC 操作参考

本章详细介绍 NNRT-L 中的 NOC（Network-on-Chip）操作，用于 Tile 间通信。

---

## 1. NOC 概述

### 1.1 设计原则

由于 NNRT-L 的编程模型需要用户**手动指定地址和同步关系**，只提供基础的 NOC 原语操作。复杂的多步操作（如 AllReduce）需要用户使用这些原语手动组合实现。

### 1.2 API 分类

| 类别 | API | 说明 |
|------|-----|------|
| **ID 获取** | `get_tile_id`, `get_tile_num`, `get_core_id`, `get_core_num` | 获取 Tile/Core ID |
| **同步** | `synchronize(inter_sb=, inter_wb=)` | 跨 Tile 同步 |
| **Barrier** | `noc_barrier`, `set_barrier_semaphore` | 全局 barrier |
| **点对点** | `noc_write`, `noc_read` | 同步读写 |
| **集合** | `noc_gather`, `noc_broadcast` | 收集/广播 |

---

## 2. ID 操作

### 2.1 get_tile_id

```python
tid = l.get_tile_id()
```

获取当前 Tile 的逻辑 ID。

**返回值**：`int`，范围 0 ~ 51

**示例**：
```python
with l.parallel([TA], axis=[0]) as t:
    tid = l.get_tile_id()
    if tid == 0:
        # Tile 0 执行特殊逻辑
        pass
```

### 2.2 get_tile_num

```python
tnum = l.get_tile_num()
```

获取参与并行计算的 Tile 总数。

**返回值**：`int`，通常为 52

### 2.3 get_core_id

```python
cid = l.get_core_id()
```

获取当前 Core 的 ID。

**返回值**：`int`，范围 0 ~ 3

### 2.4 get_core_num

```python
cnum = l.get_core_num()
```

获取每个 Tile 内的 Core 总数。

**返回值**：`int`，通常为 4

---

## 3. 同步操作

### 3.1 Barrier 类型对比

| 类型 | 参数 | 使用场景 |
|------|-----|----------|
| 本地 barrier | `sb`, `wb` | 同一 Tile 内 kernel 间同步 |
| 跨 Tile barrier | `inter_sb`, `inter_wb` | 不同 Tile 间同步 |
| 全局 barrier | `noc_barrier(id)` | 所有 Tile 全局同步点 |

### 3.2 synchronize 跨 Tile 同步

```python
l.synchronize(tensor, sb=0, wb=0, inter_sb=None, inter_wb=None)
```

**参数说明**：

| 参数 | 类型 | 说明 |
|------|------|------|
| `tensor` | `Tensor/None` | 要同步的张量 |
| `inter_sb` | `int` | 跨 Tile send barrier（信号其他 Tile） |
| `inter_wb` | `int` | 跨 Tile wait barrier（等待其他 Tile） |

**示例**：
```python
# 信号其他 Tile "数据准备好了"
l.synchronize(data, sb=1, inter_sb=2)

# 等待其他 Tile 的信号
l.synchronize(None, inter_wb=2)

# 同时信号和等待
l.synchronize(data, sb=2, wb=1, inter_sb=3, inter_wb=2)
```

### 3.3 set_barrier_semaphore

```python
l.set_barrier_semaphore(barrier_id, count)
```

配置 barrier 的信号量数量。

| 参数 | 类型 | 说明 |
|------|------|------|
| `barrier_id` | `int` | Barrier 编号 (0-15) |
| `count` | `int` | 信号计数 |

**示例**：
```python
# 配置 barrier 1 需要 51 个信号（52 个 Tile）
if tid == 0:
    l.set_barrier_semaphore(1, 51)

# 每个 Tile 发送信号
l.synchronize(data, inter_sb=1)

# 每个 Tile 等待所有信号
l.synchronize(None, inter_wb=1)
```

### 3.4 三次握手模式

NOC 通信需要三次握手来保证数据完整性：

```mermaid
sequenceDiagram
    participant R as 接收方 Tile
    participant S as 发送方 Tile

    Note over R,S: 三次握手协议

    R->>S: 1. synchronize(inter_sb=1)<br/>"Buffer 准备好了"
    Note over S: 等待 inter_wb=1

    S->>R: 2. noc_write(data)<br/>写入数据
    S->>S: synchronize(inter_sb=2)<br/>"写完成"

    Note over R: 等待 inter_wb=2
    R->>R: 确认数据已到达

    Note over R,S: 数据传输完成，可安全使用
```

**文字版本**（备用）：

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

## 4. 点对点通信

### 4.1 noc_write

```python
l.noc_write(src_tensor, dst_addr, dst_tile, dst_loc="l2")
```

将本地 L2 数据写入远程 Tile。

| 参数 | 类型 | 说明 |
|------|------|------|
| `src_tensor` | `Tensor` | 源张量（本地 L2） |
| `dst_addr` | `int` | 目标地址 |
| `dst_tile` | `int/str` | 目标 Tile ID 或预定义地址 |
| `dst_loc` | `str` | 目标内存类型 ("l2" 或 "tcm") |

**dst_tile 预定义值**：

| 值 | 说明 |
|---|------|
| 整数 | 具体的 Tile ID (0-51) |
| `"broadcast"` | 广播到所有 Tile |
| `"ring_next"` | Ring 拓扑的下一个 Tile |
| `"ring_prev"` | Ring 拓扑的上一个 Tile |
| `"hub"` | Hub Tile (Tile 0) |

**示例**：
```python
# 写入指定 Tile
l.noc_write(local_data, dst_addr=0x10000, dst_tile=5)

# 广播到所有 Tile
l.noc_write(local_data, dst_addr=0x10000, dst_tile="broadcast")

# 写入 ring 的下一个 Tile
l.noc_write(local_data, dst_addr=0x10000, dst_tile="ring_next")

# 写入 Hub Tile
l.noc_write(local_data, dst_addr=0x10000, dst_tile="hub")
```

---

## 5. 集合操作

### 5.1 noc_gather

```python
result = l.noc_gather(l2_addr, tensor, base_id)
```

将本 Tile 的数据发送到 base_id Tile（Gather 操作）。

| 参数 | 类型 | 说明 |
|------|------|------|
| `l2_addr` | `int` | L2 内存地址 |
| `tensor` | `Tensor` | 要发送的张量 |
| `base_id` | `int` | 目标 Tile ID（通常为 0） |

**语义**：
- 每个非 base Tile 将数据发送到 base Tile
- 数据按 Tile ID 顺序排列在 base Tile 的 L2 中
- 通常在非 base Tile 上调用

**示例**：
```python
if tid != 0:
    # 非 Tile 0：发送数据到 Tile 0
    l.noc_gather(addr, l_partial, base_id=0)
    l.synchronize(None, inter_sb=6)  # 通知 Tile 0
else:
    # Tile 0：等待所有数据到达
    l.synchronize(None, inter_wb=6)
    # 数据已在本地 L2，用 make_tensor_view 访问
    l_gathered = l.make_tensor_view(addr=addr, shape=[52, 32, 1])
```

### 5.2 noc_broadcast

```python
result = l.noc_broadcast(l2_addr, tensor, base_id)
```

从 base_id Tile 广播数据到所有 Tile。

| 参数 | 类型 | 说明 |
|------|------|------|
| `l2_addr` | `int` | L2 内存地址 |
| `tensor` | `Tensor` | 要广播的张量 |
| `base_id` | `int` | 源 Tile ID |

**语义**：
- base Tile 将数据发送到所有其他 Tile
- 所有 Tile 在相同地址接收数据
- 通常在 base Tile 上调用

**示例**：
```python
if tid == 0:
    # Tile 0：广播结果
    l.noc_broadcast(addr, l_reduced, base_id=0)
    l.synchronize(None, inter_sb=7)  # 通知所有 Tile
else:
    # 其他 Tile：等待广播完成
    l.synchronize(None, inter_wb=7)
    # 数据已到达本地 L2
```

---

## 6. 完整示例

### 6.1 示例1：Tile 0 广播数据

```python
from AGOPS import nnrt_l as l

class BroadcastTask:
    @l.function
    def compute(self, TA: l.SHTensor, TB: l.SHTensor):
        """Tile 0 加载数据并广播到所有 Tile"""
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

                # 所有 Tile 等待广播完成
                l.synchronize(None, inter_wb=2)

                # 使用接收到的数据
                l_recv = l.make_tensor_view(addr=L2_RECV, shape=c[0].shape)
                res = l.store(l_recv, L2_RECV, c[1])
                l.synchronize(res, sb=15, wb=-1)
```

### 6.2 示例2：Pipeline 数据传递

```python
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

                # 等待前一个 Tile 的数据（非 Tile 0）
                if tid != 0:
                    l.synchronize(None, inter_wb=1)

                # 处理数据
                l_processed = l.add(L2_OUTPUT, l_data, l_data)
                l.synchronize(l_processed, sb=2, wb=1)

                # 发送到下一个 Tile（非最后一个 Tile）
                if tid != 51:
                    l.noc_write(l_processed, dst_addr=L2_RECV, dst_tile="ring_next")
                    l.synchronize(l_processed, inter_sb=1)

                # 存储结果
                res = l.store(l_processed, L2_OUTPUT, c[1])
                l.synchronize(res, sb=15, wb=2)
```

### 6.3 示例3：Gather-Reduce-Broadcast

```python
class GatherReduceBroadcastTask:
    @l.function
    def compute(self, TA: l.SHTensor, TB: l.SHTensor):
        """
        手动实现 AllReduce:
        1. 所有 Tile 发送数据到 Tile 0 (Gather)
        2. Tile 0 执行 reduce
        3. Tile 0 广播结果 (Broadcast)
        """
        L2_LOCAL = 0x0
        L2_GATHER = 0x10000
        L2_RESULT = 0x20000

        with l.parallel([TA, TB], axis=[0, 0]) as t:
            tid = l.get_tile_id()

            with l.core_parallel([t[0], t[1]], axis=[0, 0]) as c:
                # 配置 semaphore
                if tid == 0:
                    l.set_barrier_semaphore(6, 51)

                # 加载本地数据
                l_data = l.load(L2_LOCAL, c[0])
                l.synchronize(l_data, sb=1, wb=-1)

                # 创建接收结果的视图
                l_global = l.make_tensor_view(addr=L2_RESULT, shape=[1, 16, 1])

                if tid != 0:
                    # 其他 Tile: 发送数据到 Tile 0
                    l.noc_gather(L2_GATHER, l_data, base_id=0)
                    l.synchronize(None, sb=2, wb=1, inter_sb=6)

                    # 等待广播
                    l.synchronize(None, inter_wb=7)
                else:
                    # Tile 0: 等待所有 Tile 数据到达
                    l.synchronize(None, sb=2, wb=1, inter_wb=6)

                    # 访问 gather 的数据
                    l_gathered = l.make_tensor_view(
                        addr=L2_GATHER,
                        shape=[52, 16, 1]
                    )

                    # 执行 reduce
                    l_reduced = l.reduce(L2_RESULT, l_gathered, axis=[0])
                    l.synchronize(l_reduced, sb=3, wb=2)

                    # 广播结果
                    l.noc_broadcast(L2_RESULT, l_reduced, base_id=0)
                    l.synchronize(None, inter_sb=7)

                # 所有 Tile 使用全局结果
                l_result = l.mul(L2_LOCAL, l_data, l_global)
                res = l.store(l_result, L2_LOCAL, c[1])
                l.synchronize(res, sb=15, wb=3)
```

---

## 7. 底层映射

### 7.1 IR Operation → Kernel 映射

| IR Operation | 底层 Kernel | BufferType |
|--------------|-------------|------------|
| `NocWrite` | `KlWDMA` | `NOC_L2` / `NOC_TCM` |
| `NocRead` | `KlRDMA` | `NOC_L2` / `NOC_TCM` |

### 7.2 TileAddress → addr_id 映射

| TileAddress | addr_id | 物理含义 |
|-------------|---------|----------|
| `BROADCAST` | 6 | 0x7f (所有 Tile) |
| `RING_NEXT` | 0 | ring_map[(lid+1) % N] |
| `RING_PREV` | 15 | ring_map[(lid-1+N) % N] |
| `HUB` | 5 | ring_map[0] |

### 7.3 Barrier 映射

| synchronize 参数 | Kernel 参数 |
|-----------------|-------------|
| `sb=id` | `set_sbarrier([id])` |
| `wb=id` | `set_wbarrier([id])` |
| `inter_sb=id` | `set_inter_sbarrier([id])` |
| `inter_wb=id` | `set_inter_wbarrier([id])` |

---

## 8. 注意事项

1. **L2 地址管理**：开发者需手动规划 L2 地址，避免冲突
2. **Barrier 范围**：barrier_id 范围为 0-15，需合理分配
3. **死锁避免**：确保 `inter_wb` 总在对应 `inter_sb` 之后执行
4. **三次握手**：NOC 写操作需要接收方先 ready，发送方再写入，最后确认完成
5. **手动组合**：AllReduce 等复杂操作需要用基础原语手动实现

---

## 下一步

了解 NOC 操作后，继续阅读：
- [IR 与编译](06-ir-compilation.md) - 了解编译流程
