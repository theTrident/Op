# IR 节点速查表

本文档列出 NNRT-L 中所有 IR 节点类型及其属性。

---

## 1. 控制流节点

### Parallel

Tile 或 Core 级并行区域。

```mlir
nnrt.parallel([%t0, %t1]) level = "tile", num = 52, axis = [0, 0] {
  ^entry(%arg0: tensor<...>, %arg1: tensor<...>):
    // 并行体
}
```

| 属性 | 类型 | 说明 |
|------|------|------|
| `level` | `str` | `"tile"` 或 `"core"` |
| `num` | `int` | 并行数量 |
| `axis` | `list[int]` | 各张量的切分轴 |

---

### For

循环结构。

```mlir
nnrt.for %iv = 0 to %ub step 1 {
  ^entry(%iv: index):
    // 循环体
}
```

| 属性 | 类型 | 说明 |
|------|------|------|
| `lb` | `int/Value` | 下界 |
| `ub` | `int/Value` | 上界 |
| `step` | `int` | 步长 |

---

### If

条件分支。

```mlir
nnrt.if %cond {
  ^then:
    // then 分支
} else {
  ^else:
    // else 分支
}
```

| 属性 | 类型 | 说明 |
|------|------|------|
| `condition` | `Value` | 条件值 |

---

### Yield

区域返回值。

```mlir
nnrt.yield %result
```

---

## 2. 张量操作节点

### Reshape

```mlir
%0 = nnrt.reshape(%tensor) new_shape = [4, 16, 16]
```

| 属性 | 类型 | 说明 |
|------|------|------|
| `new_shape` | `list[int]` | 新形状 |

---

### Transpose

```mlir
%0 = nnrt.transpose(%tensor) perm = [1, 0, 2]
```

| 属性 | 类型 | 说明 |
|------|------|------|
| `perm` | `list[int]` | 维度排列 |

---

### Subview

```mlir
%0 = nnrt.subview(%tensor) offsets = [0, 0], sizes = [4, 16]
```

| 属性 | 类型 | 说明 |
|------|------|------|
| `offsets` | `list[int]` | 起始偏移 |
| `sizes` | `list[int]` | 子视图大小 |

---

### Split

```mlir
%0 = nnrt.split(%tensor) axis = 0, factor = 4
```

| 属性 | 类型 | 说明 |
|------|------|------|
| `axis` | `int` | 切分轴 |
| `factor` | `int` | 切分因子 |

---

### Collapse

```mlir
%0 = nnrt.collapse(%tensor) start = 0, end = 2
```

| 属性 | 类型 | 说明 |
|------|------|------|
| `start` | `int` | 起始维度 |
| `end` | `int` | 结束维度 |

---

### Pad

```mlir
%0 = nnrt.pad(%tensor) axis = 1, dst_len = 64, value = 0
```

| 属性 | 类型 | 说明 |
|------|------|------|
| `axis` | `int` | 填充轴 |
| `dst_len` | `int` | 目标长度 |
| `value` | `number` | 填充值 |

---

### Depad

```mlir
%0 = nnrt.depad(%tensor) axis = 1, dst_len = 16
```

| 属性 | 类型 | 说明 |
|------|------|------|
| `axis` | `int` | 去填充轴 |
| `dst_len` | `int` | 目标长度 |

---

## 3. 内存操作节点

### Load

```mlir
%0 = nnrt.load(%tensor) l2_addr = 0x10000
```

| 属性 | 类型 | 说明 |
|------|------|------|
| `l2_addr` | `int` | L2 目标地址 |
| `memory_space` | `str` | 源内存空间 |

---

### Store

```mlir
nnrt.store(%src, %dst) from_l2_addr = 0x10000
```

| 属性 | 类型 | 说明 |
|------|------|------|
| `from_l2_addr` | `int` | L2 源地址 |

---

### MakeTensorView

```mlir
%0 = nnrt.make_tensor_view() addr = 0x20000, shape = [52, 32, 1]
```

| 属性 | 类型 | 说明 |
|------|------|------|
| `addr` | `int` | L2 地址 |
| `shape` | `list[int]` | 逻辑形状 |

---

## 4. 计算操作节点

### Add

```mlir
%0 = nnrt.add(%a, %b) l2_addr = 0x20000
```

| 属性 | 类型 | 说明 |
|------|------|------|
| `l2_addr` | `int` | 结果 L2 地址 |

---

### Reduce

```mlir
%0 = nnrt.reduce(%tensor) l2_addr = 0x20000, axis = [0], keep_axis = true
```

| 属性 | 类型 | 说明 |
|------|------|------|
| `l2_addr` | `int` | 结果 L2 地址 |
| `axis` | `list[int]` | 归约轴 |
| `keep_axis` | `bool` | 保留维度 |

---

### PowReduce

```mlir
%0 = nnrt.pow_reduce(%tensor) l2_addr = 0x20000, axis = [2], keep_axis = true
```

| 属性 | 类型 | 说明 |
|------|------|------|
| `l2_addr` | `int` | 结果 L2 地址 |
| `axis` | `list[int]` | 归约轴 |
| `keep_axis` | `bool` | 保留维度 |

---

### MulsAddsRsqrt

```mlir
%0 = nnrt.muls_adds_rsqrt(%tensor) l2_addr = 0x20000, eps = 1e-5, mean = 1024
```

| 属性 | 类型 | 说明 |
|------|------|------|
| `l2_addr` | `int` | 结果 L2 地址 |
| `eps` | `float` | epsilon |
| `mean` | `int` | 除数 |

---

### MulMulOp

```mlir
%0 = nnrt.mul_mul_op(%a, %b, %c) l2_addr = 0x20000
```

| 属性 | 类型 | 说明 |
|------|------|------|
| `l2_addr` | `int` | 结果 L2 地址 |

---

## 5. 通信操作节点

### CoreMerge

```mlir
%0 = nnrt.core_merge(%tensor) l2_addr = 0x20000, axis = 0
```

| 属性 | 类型 | 说明 |
|------|------|------|
| `l2_addr` | `int` | 结果 L2 地址 |
| `axis` | `int` | 合并轴 |

---

### CoreBroadcast

```mlir
%0 = nnrt.core_broadcast(%tensor) l2_addr = 0x20000, src_core = 0
```

| 属性 | 类型 | 说明 |
|------|------|------|
| `l2_addr` | `int` | 结果 L2 地址 |
| `src_core` | `int` | 源 Core ID |

---

### NocGather

```mlir
%0 = nnrt.noc_gather(%tensor) l2_addr = 0x20000, base_id = 0
```

| 属性 | 类型 | 说明 |
|------|------|------|
| `l2_addr` | `int` | L2 地址 |
| `base_id` | `int` | 目标 Tile ID |

---

### NocBroadcast

```mlir
%0 = nnrt.noc_broadcast(%tensor) l2_addr = 0x20000, base_id = 0
```

| 属性 | 类型 | 说明 |
|------|------|------|
| `l2_addr` | `int` | L2 地址 |
| `base_id` | `int` | 源 Tile ID |

---

### NocWrite

```mlir
nnrt.noc_write(%tensor) dst_addr = 0x10000, dst_tile = 5
```

| 属性 | 类型 | 说明 |
|------|------|------|
| `dst_addr` | `int` | 目标地址 |
| `dst_tile` | `int/str` | 目标 Tile |
| `dst_loc` | `str` | 目标内存类型 |

---

### NocRead

```mlir
%0 = nnrt.noc_read() l2_addr = 0x20000, src_addr = 0x10000, src_tile = 3
```

| 属性 | 类型 | 说明 |
|------|------|------|
| `l2_addr` | `int` | 本地 L2 地址 |
| `src_addr` | `int` | 远程源地址 |
| `src_tile` | `int/str` | 源 Tile |

---

## 6. 同步节点

### Synchronize

```mlir
nnrt.synchronize(%tensor) sb = 1, wb = 0, inter_sb = 2, inter_wb = 1
```

| 属性 | 类型 | 说明 |
|------|------|------|
| `sb` | `int` | 本地 send barrier |
| `wb` | `int/list` | 本地 wait barrier |
| `inter_sb` | `int` | Tile 间 send barrier |
| `inter_wb` | `int` | Tile 间 wait barrier |

---

### SetBarrierSemaphore

```mlir
nnrt.set_barrier_semaphore() barrier_id = 6, count = 51
```

| 属性 | 类型 | 说明 |
|------|------|------|
| `barrier_id` | `int` | Barrier ID |
| `count` | `int` | 信号计数 |

---

## 7. ID 操作节点

### GetTileId

```mlir
%tid = nnrt.get_tile_id()
```

返回当前 Tile ID (0-51)。

---

### GetTileNum

```mlir
%num = nnrt.get_tile_num()
```

返回 Tile 总数 (52)。

---

### GetCoreId

```mlir
%cid = nnrt.get_core_id()
```

返回当前 Core ID (0-3)。

---

### GetCoreNum

```mlir
%num = nnrt.get_core_num()
```

返回 Core 总数 (4)。

---

## 8. KL 方言节点

### KlRDMA

```mlir
%0 = kl.rdma(%src @ tcm:addr -> @ l2:addr) {
    strides = [[len0, len1, ...], [str0, str1, ...]],
    sb = [1], wb = [-1]
}
```

---

### KlWDMA

```mlir
%0 = kl.wdma(%src @ l2:addr -> @ tcm:addr) {
    strides = [[...], [...]],
    sb = [2], wb = [1]
}
```

---

### KlTDMA

```mlir
%0 = kl.tdma(%src @ l2:addr -> @ l2:addr) {
    src_core = 1, dst_core = 0,
    src_strides = [[...], [...]],
    dst_strides = [[...], [...]]
}
```

---

### KlVector

```mlir
%0 = kl.vector(%a, %b @ l2:addr) {
    op = "add",
    core_map = {axis = 0, tile_num = 4}
}
```
