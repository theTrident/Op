# Kernel CodeGen 需求文档

本文档记录各个 Kernel 在 CodeGen 时的输入格式要求和注意事项。

## ReduceSumKernel

### 输入格式
- **Shape**: `(1, reduce_dim, non_reduce_dim)` 或 `(batch, reduce_dim, non_reduce_dim)`
- **axis**: `-2` (reduce 中间维度)
- **core_map**: 必须保留，axis 指向 `reduce_dim` 所在的维度

### Flatten 逻辑
对于输入 tensor `(4, 2, 16, 1)` with `core_map.axis=0` 和 `reduce_axes=[1]`:

1. 去掉尾部的 1: `(4, 2, 16)`
2. Core 维度 (axis=0, 值为 4) 合并到 reduce 维度
3. reduce_size = 4 * 2 = 8
4. non_reduce_size = 16
5. 输出 shape: `(1, 8, 16)`
6. core_map.axis = 1 (指向 8 那根轴)

### 关键点
- Kernel 接收表示**所有 core 数据**的 tensor
- Kernel 内部根据 `core_map` 进行 core 分割
- 不能清除 `core_map`，否则 kernel 无法正确分割数据

### 参考实现
- AGOPS: `operator_compiler/task/vector/rms_norm.py` line 296-297
- AGOPS: `operator_compiler/kernel/vector/reduce_kernel.py`

---

## RMSPowReduceKernel

### 输入格式
- **Shape**: `(1, m, n)` 格式，2D tensor
- **axis**: 默认 reduce 最后一个维度

### Flatten 逻辑
对于多维 tensor，需要将非 reduce 维度合并:
- 输入 `(2, 16, 16)` with `axis=[2]`
- 输出 `(1, 32, 16)` - 合并前两个维度

### 参考实现
- `_flatten_for_pow_reduce` 方法

---

## KlRDMA / KlWDMA

### 输入格式
- 需要正确设置 `strides` 用于 DMA 传输
- `core_map` 用于多核并行传输

### Strides 格式
```
[[len0, len1, len2, len3], [str0, str1, str2, str3]]
```
- len0: bytes_per_transfer / 128
- len1: core_num 或 iteration_count
- str1: L2_SIZE_PER_CORE / 128 (用于跨 core 寻址)

---

## KlTDMA

### 用途
Core 间数据传输 (L2 <-> L2 跨 core)

### 关键属性
- `src_core`: 源 core ID
- `dst_core`: 目标 core ID
- `core_axis`: 进行 core 操作的轴
- `src_strides`: 源端 strides（用于 core_merge）
- `dst_strides`: 目标端 strides（用于 core_broadcast）
- `src_addr_offset`: 源地址偏移（用于 core_merge）

### CoreMerge (多 core 汇聚到单 core)

#### 功能
将 core 1, 2, 3 的数据汇聚到 core 0

#### IR 表示
```mlir
%kl_15 = kl.tdma(%kl_8: kl.tensor<4x1x64x1> @ l2:0x10000 -> kl.tensor<4x1x64x1> @ l2:0x10000)
    {src_core = 1, dst_core = 0, core_axis = 0,
     src_strides = [[1, 3, 1, 1], [1, 2048, 0, 0]],
     src_addr_offset = 0x40000, sb = [6], wb = [5]}
```

#### CodeGen 规则

**重要**: IR 中显示的是原始 tensor（4 个 core），但 codegen 需要转换为单 core 视图：

1. **Shape 调整**: core 维度设为 1（单 core 视图），跨 core 读取通过 strides 实现
   ```
   IR shape:     (4, 1, 64, 1)  # 显示完整 tensor
   CodeGen shape: (1, 1, 64, 1)  # 单 core 视图
   ```
   参考: AGOPS `schedule.py` 第 363 行: `_src_shape[core_axis] = 1`

2. **core_map 设置**: 单个 src_core
   ```python
   # core_map 只包含 src_core，跨 core 读取由 strides 控制
   core_map = ParallelDataMap(axis=0, tile_num=1, tile_id=[src_core])  # e.g., [1]
   ```

3. **地址偏移**: 源地址需要加上 `src_addr_offset`
   ```python
   # src_addr_offset = 0x40000 (L2_SIZE)
   # 因为从 core 1 开始读取，地址需要偏移一个 L2 大小
   src_tensor.addr = src_tensor.addr + node.src_addr_offset
   ```

4. **strides**: 通过 src_strides 控制跨 core 读取
   ```python
   src_tensor.strides = node.src_strides
   ```

#### src_strides 格式
```
[[data_size_128b_units, num_src_cores, 1, 1], [1, L2_STRIDE_UNIT, 0, 0]]
```
- `data_size_128b_units`: 每个 core 的数据量（以 128B 为单位）
- `num_src_cores`: 参与的源 core 数量（3 = cores 1,2,3）
- `L2_STRIDE_UNIT`: 2048 (= 256KB / 128)

#### 完整 CodeGen 示例
```python
if hasattr(node, 'src_addr_offset') and node.src_addr_offset is not None:
    # 1. 应用地址偏移
    src_tensor.addr = src_tensor.addr + node.src_addr_offset

    # 2. core 维度设为 1（单 core 视图）
    shape = list(src_tensor.shape)
    shape[node.core_axis] = 1
    src_tensor.shape = tuple(shape)

# 3. 设置 core_map（单个 src_core）
src_tensor.core_map = ParallelDataMap(node.core_axis, 1, [node.src_core])

# 4. 设置 strides
src_tensor.strides = node.src_strides
```

### CoreBroadcast (单 core 广播到多 core)

#### 功能
将 core 0 的数据广播到 core 1, 2, 3

#### 关键原理：广播读取 + 分发写入
core_broadcast 通过两个 strides 配置实现广播：
- **src_strides**: stride2=0 表示**对同一份数据重复读取**（广播读取）
- **dst_strides**: stride2=L2_STRIDE_UNIT 表示**写入不同 core**（分发写入）

#### IR 表示
```mlir
%kl_16 = kl.tdma(%kl_10: kl.tensor<1x3x32> @ l2:0x10000 -> kl.tensor<1x3x32> @ l2:0x10000)
    {src_core = 0, dst_core = 1, core_axis = 0,
     src_strides = [[1, 3, 1, 1], [1, 0, 0, 0]],
     dst_strides = [[1, 3, 1, 1], [1, 2048, 0, 0]], sb = [8], wb = [7]}
```

#### 参考实现
AGOPS: `operator_compiler/task/vector/rms_norm.py` line 785-788:
```python
# 创建 src tensor，关键是 strides 设置
t_mv_c = t_global_sum_all.clone(
    shape=(1, 3, 32),
    addr=self.temp_space[2],
    strides=[[32 * 4 // 128, 3, 1, 1], [1, 0, 0, 0]]  # src_strides: stride2=0 表示重复读取
)

# dst_strides 用于跨 core 写入
_dst_stride = [[32 * 4 // 128, 3, 1, 1], [1, L2.L2_SIZE // 128, 0, 0]]
k_move_global0 = sch.core_move(t_mv_c, self.temp_space[2], 0, 1, 0, dst_strides=_dst_stride)
```

#### Shape 表示
- src shape: (1, 3, 32) - 逻辑上表示读取 3 份数据
- 实际物理上是同一份数据（因为 stride2=0）
- 这种 shape + strides 的组合实现了"读一份，写三份"的广播效果

#### src_strides 格式（关键）
```
[[data_size_128b_units, num_reads, 1, 1], [1, 0, 0, 0]]
```
- `data_size_128b_units`: 每次传输的数据量（以 128B 为单位）
- `num_reads`: 读取次数（= num_dst_cores = 3）
- `stride2 = 0`: **关键！** 0 表示从同一地址重复读取（广播语义）

#### dst_strides 格式
```
[[data_size_128b_units, num_dst_cores, 1, 1], [1, L2_STRIDE_UNIT, 0, 0]]
```
- `num_dst_cores`: 目标 core 数量（3 = cores 1,2,3）
- `L2_STRIDE_UNIT = 2048`: 跨 core L2 寻址（= 256KB / 128）

#### CodeGen 规则

**重要**: core_broadcast 不需要调整 shape，保持原样即可。

1. **Shape 保持不变**:
   ```
   src shape: (1, 3, 32)  # 保持原样，不插入维度
   dst shape: (1, 3, 32)  # 保持原样，不插入维度
   ```

2. **src_strides 设置**（关键）:
   ```python
   src_tensor.strides = node.src_strides  # [[1, 3, 1, 1], [1, 0, 0, 0]]
   ```

3. **dst_strides 设置**:
   ```python
   dst_tensor.strides = node.dst_strides  # [[1, 3, 1, 1], [1, 2048, 0, 0]]
   ```

4. **core_map 设置**:
   ```python
   src_tensor.core_map = ParallelDataMap(axis=0, tile_num=1, tile_id=[src_core])  # [0]
   dst_tensor.core_map = ParallelDataMap(axis=0, tile_num=1, tile_id=[dst_core])  # [1]
   ```

#### 完整 CodeGen 示例
```python
# 处理 core_broadcast - 不调整 shape，只设置 strides
if hasattr(node, 'src_strides') and node.src_strides is not None:
    # 设置 src_strides (关键：stride2=0 实现广播读取)
    src_tensor.strides = node.src_strides

if hasattr(node, 'dst_strides') and node.dst_strides is not None:
    # 设置 dst_strides (stride2=2048 实现跨 core 写入)
    dst_tensor.strides = node.dst_strides

# 设置 core_map
src_tensor.core_map = ParallelDataMap(node.core_axis, 1, [node.src_core])
dst_tensor.core_map = ParallelDataMap(node.core_axis, 1, [node.dst_core])
```

---

## NOC Operations (NocGather / NocBroadcast)

### NocGather

#### 功能
收集各 tile 的数据到 hub tile (通常是 tile 0)

#### 地址计算
每个 tile 将数据写入 hub tile 的不同位置:
```
dst_addr = base_addr + tile_id * per_core_data_size
```

**重要**: 在 `core_parallel` 环境下，noc_gather 是由**每个 core 独立执行**的。
因此 `tile_offset_size` 应该是**每个 core 发送的数据大小**，而不是整个 tensor（包含 core 维度）的大小。

#### Core 维度处理规则

当 tensor 有 `core_dim_axis` 属性时（来自 `core_parallel`），计算 `tile_offset_size` 时必须**排除 core 维度**：

```
# 错误: 包含 core 维度
tensor shape: [4, 1, 64, 1]  # 4 是 core 维度
tile_offset_size = 4 * 1 * 64 * 1 * 2 = 512 bytes  ❌

# 正确: 排除 core 维度
per_core shape: [1, 64, 1]  # 每个 core 实际发送的数据
tile_offset_size = 1 * 64 * 1 * 2 = 128 bytes  ✓
```

#### IR 表示
```mlir
%kl_19 = kl.wdma(%21: kl.tensor<4x1x64x1> @ l2:0x0 ->
    kl.tensor<4x1x64x1> @ noc_l2:(0x20000 + %lid * 128), inter_addr_id=5)
```

其中:
- `base_addr = 0x20000`
- `tile_offset = %lid * 128` (per_core_data_size = 1 * 64 * 1 * 2 bytes = 128)
- `inter_addr_id = 5` 表示 noc_gather 寻址模式
- tensor shape `<4x1x64x1>` 第一维 4 是 core 维度，每个 core 只发送 `<1x64x1>` 的数据

#### per_core_data_size 计算
```python
def _compute_per_core_tensor_bytes(src_value, kl_tensor):
    shape = list(kl_tensor.shape)

    # 检查是否有 core 维度 (core_dim_axis >= 0)
    cda = getattr(src_value.type, 'core_dim_axis', None)
    if isinstance(cda, int) and cda >= 0:
        # 排除 core 维度
        shape = shape[:cda] + shape[cda + 1:]

    # 计算字节数
    num_elements = prod(shape)
    return num_elements * element_bytes
```

#### dst_strides 配置（跨 core 写入）

noc_gather 写入 hub tile 时，数据会写到 4 个 core 的 L2 区域。需要配置 `dst_strides` 来处理跨 core 寻址：

```python
L2_SIZE = 256 * 1024  # 0x40000
L2_STRIDE_UNIT = L2_SIZE // 128  # 2048

# dst_strides 格式: [[lens], [strides]]
# - lens[0] = per_core_data_128b_units (数据量，以 128B 为单位)
# - lens[1] = num_cores (4)
# - strides[0] = 1 (连续写入)
# - strides[1] = L2_STRIDE_UNIT (跨 core)
per_core_data_128b_units = per_core_data_size // 128  # 64*2/128 = 1
dst_strides = [[per_core_data_128b_units, num_cores, 1, 1],
               [1, L2_STRIDE_UNIT, 0, 0]]
```

完整 IR 示例：
```mlir
%kl_19 = kl.wdma(%21: kl.tensor<4x1x64x1> @ l2:0x0 ->
    kl.tensor<4x1x64x1> @ noc_l2:(0x20000 + %lid * 128), inter_addr_id=5)
    {src_strides = [[1, 4, 1, 1], [1, 2048, 0, 0]],
     dst_strides = [[1, 4, 1, 1], [1, 2048, 0, 0]], ...}
```

其中 `dst_strides = [[1, 4, 1, 1], [1, 2048, 0, 0]]` 表示：
- 1 = 64*2/128（每个 core 的数据量，以 128B 为单位）
- 4 = num_cores
- strides[0] = 1（数据连续写入）
- strides[1] = 2048（跨 core L2 寻址，= 256KB / 128）

#### 参考实现
AGOPS: `operator_compiler/task/vector/rms_norm.py` line 746:
```python
_noc_addr = self.temp_space[0] + lid * 32 * min(4, core_axis) * 4
```

### NocBroadcast

#### 功能
将 hub tile 的数据广播到所有 tile

#### 地址
- 源地址固定 (hub tile 的 L2 地址)
- 目标地址固定 (所有 tile 使用相同地址)
- `inter_addr_id = 6` 表示 noc_broadcast 寻址模式

---

## AddKernel / SubKernel / MulKernel / DivKernel

### 输入格式
- 支持任意 shape，kernel 使用最后两个维度 `(m, n)`
- 需要正确设置 `core_map` 用于多核并行

---

## RMSMulMul

### 输入格式
三元操作: `a * b * c`
- a: 主输入 tensor
- b: 中间结果 (如 RMS 值)
- c: 权重 tensor

---

## 通用注意事项

### Barrier 处理

#### 本地 Barrier (sb/wb)
- `set_sbarrier(sb)`: 设置本地 set barrier
- `set_wbarrier(wb)`: 设置本地 wait barrier
- 用于 tile 内部的同步

#### Inter-tile Barrier (inter_sb/inter_wb)
- `set_inter_sbarrier(inter_sb)`: 设置跨 tile set barrier
- `set_inter_wbarrier(inter_wb)`: 设置跨 tile wait barrier
- 用于 NOC 操作 (noc_gather, noc_broadcast) 的跨 tile 同步
- **所有 kernel 都需要检查并设置 inter_barrier**

#### 典型使用场景
```python
# noc_gather: 其他 tile 向 tile 0 发送数据
k_wdma.set_inter_sbarrier([6])  # 通知 tile 0 数据已发送
k_wdma.set_inter_wbarrier([8])  # 等待 semaphore reset

# tile 0: 接收并处理
k_reduce.set_inter_wbarrier([6])  # 等待所有 tile 的数据

# noc_broadcast: tile 0 向所有 tile 广播
k_wdma.set_inter_sbarrier([7])  # 通知所有 tile 数据已广播
```

### core_map 处理
1. 大多数 kernel 期望接收**全局视图**的 tensor (包含所有 core 数据)
2. Kernel 内部通过 `split_core_axis` 根据 `core_map` 分割数据
3. CodeGen 时不要随意清除 `core_map`

### constexpr 处理
- IR 中的 axis 等属性可能是 `constexpr` 类型
- 使用 `axis.value if hasattr(axis, 'value') else axis` 提取 int 值

### Shape 转换原则
- 保持 **IR 打印的 shape** 与 **backend 实际处理的 shape** 一致
- 所有转换逻辑在 printer 和 backend 中使用相同逻辑
