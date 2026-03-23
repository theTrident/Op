# Pass 参考

本章介绍 NNRT-L 编译 Pipeline 中各 Pass 对 IR 数据的变换。

---

## 1. Pipeline 概览

```
Python DSL
    ↓ translator
High-IR (tensor 类型，无内存信息)
    ↓ CoreDimMaterializePass
High-IR (带 core_dim_axis 属性)
    ↓ TensorTypeLoweringPass
KL-IR (KlTensorType，带内存位置、地址、CoreMapping)
    ↓ LoadStoreLoweringPass
KL-IR (KlRDMA/KlWDMA，带 src_type/dst_type)
    ↓ DMAStrideComputePass
KL-IR (DMA 操作带 src_strides/dst_strides)
    ↓ ...
```

---

## 2. CoreDimMaterializePass

**作用**：消除 core_parallel，恢复切分前的 Core 维度并标识 core_dim_axis。

### 背景

在 core_parallel 块内，tensor 的形状是切分后的局部视图（每个 Core 看到的部分）。但目前 kernel 实现的视角是 4 个 Core 整体，因此需要此 Pass 通过 CoreSplit 操作恢复完整的带 Core 维度的形状，使后续 Pass 能够正确处理跨 Core 的数据布局。

### 数据变化

| 属性 | Before | After |
|------|--------|-------|
| 操作 | core_parallel 块 | CoreSplit + 内联操作 |
| 形状 | tensor<16x256>（切分后的局部视图）| tensor<4x16x256>（恢复 Core 维度）|
| core_dim_axis | 无 | 0（标记 Core 维度位置）|

### IR 示例

**Before:**
```mlir
// %t: tensor<8x64x256>（原始 Tile 视图）
nnrt.parallel([%t]) level = "core", num = 4, axis = [1] {
  ^entry(%c: tensor<8x16x256>):  // 切分后：每 Core 8x16x256
    %0 = nnrt.load(%c) l2_addr = 0
}
```

**After:**
```mlir
// CoreSplit 恢复 Core 维度：在 axis=1 插入 core_num=4
%c_split = nnrt.core_split(%t) axis = 1, num = 4
// %c_split: tensor<8x4x16x256>，core_dim_axis = 1
//              ↑ Core 维度（4 个 Core，每个处理 8x16x256）
%0 = nnrt.load(%c_split) l2_addr = 0
```

### 新增信息
- **core_dim_axis**：标记 Core 维度在哪个 axis
  - `>= 0`：Core 维度在指定 axis（后续 Pass 据此计算 L2 stride）
  - `None`：已 merge（CoreMerge 后，数据汇聚到单个 Core）
  - `-1`：未处理

---

## 3. TensorTypeLoweringPass

**作用**：将 High-IR 的 Tensor 类型转换为 KlTensorType，确定内存位置和地址。

### 背景

此 Pass 将类型向 AGOPS 中 Kernel 的 tensor type 对齐，KlTensorType 携带了后端代码生成所需的完整信息（内存位置、地址、Core 映射等）。

### 数据变化

| 属性 | Before | After |
|------|--------|-------|
| 类型 | tensor<4x16x256> | kl.tensor<4x16x256> |
| loc | 无 | TCM / L2 |
| addr | 无 | 具体地址（如 0x10000）|
| core_map | core_dim_axis=0 | CoreMapping(axis=0, core_num=4) |

### IR 示例

**Before:**
```mlir
%0: tensor<4x16x256> {core_dim_axis = 0}
```

**After:**
```mlir
%0: kl.tensor<4x16x256> @ l2:0x10000, core_map={axis=0, num=4}
```

### 新增信息
- **loc**：内存位置（TCM 或 L2）
  - 函数参数 → TCM
  - Load 结果 → L2
  - 计算结果 → L2
- **addr**：具体内存地址
- **core_map**：显式的 Core 分布信息

---

## 4. LoadStoreLoweringPass

**作用**：将 Load/Store 转换为 DMA 操作（KlRDMA/KlWDMA）。

### 背景

Load/Store 是高层的抽象操作，表示"从某处读取数据"或"向某处写入数据"。但在硬件层面，数据搬运由 DMA（Direct Memory Access）引擎完成。此 Pass 将高层的 Load/Store 语义映射到具体的 DMA 操作，同时确定数据搬运的源和目标内存信息。

### 数据变化

| 属性 | Before | After |
|------|--------|-------|
| 操作 | nnrt.load | kl.rdma |
| 操作 | nnrt.store | kl.wdma |
| src_type | 无 | KlTensorType（源内存信息）|
| dst_type | 无 | KlTensorType（目标内存信息）|

### IR 示例

**Before:**
```mlir
%0 = nnrt.load(%tensor) l2_addr = 0x10000
```

**After:**
```mlir
%0 = kl.rdma(%tensor: kl.tensor @ tcm:0x0 -> kl.tensor @ l2:0x10000)
```

### 新增信息
- **src_type**：源张量的完整类型信息（loc, addr, core_map）
- **dst_type**：目标张量的完整类型信息
- **addr_gen**（可选）：动态地址生成器（用于 For 循环内的访问）

### 数据流向
| 操作 | 源 | 目标 |
|------|-----|-----|
| KlRDMA (Read) | TCM | L2 |
| KlWDMA (Write) | L2 | TCM |

---

## 5. DMAStrideComputePass

**作用**：计算 DMA 操作的 src_strides 和 dst_strides。

### 数据变化

| 属性 | Before | After |
|------|--------|-------|
| src_strides | None | 根据 element_stride 生成 |
| dst_strides | None | 添加跨 Core 的 stride |

### src_strides 计算

src_strides 根据 tensor 的 element_stride 生成，用于处理非连续内存访问。

> **element_stride 来源**：由前端提供的 layout 变换 API（如 transpose、reshape 等）维护，记录了逻辑视图到物理内存的映射关系。

**Transpose 示例**：

原始 `tensor<4x8x256>`，element_stride = `[2048, 256, 1]`（连续）

Transpose(1,0,2) 后 `tensor<8x4x256>`，element_stride = `[256, 2048, 1]`：

**连续性检测规则**：

从最内轴向外逐层检测，判断 `element_stride[i]` 是否等于内层所有维度的乘积：
- 最内轴：`element_stride[n-1] == 1` 则连续
- 其他轴：`element_stride[i] == shape[i+1] × element_stride[i+1]` 则连续
- 一旦检测到非连续，该轴及更外层都需要生成 stride

本例检测：
```
axis=2: element_stride[2] = 1                         → 连续 ✓
axis=1: element_stride[1] = 2048 ≠ shape[2] × 1 = 256 → 非连续 ✗
axis=0: 外层，需要生成 stride
```

在 axis=1 处检测到非连续，生成 src_strides：
```
[[len0, len1, len2, len3], [str0, str1, str2, str3]]
```

**通用规则**：
- `length[]` = 目标 shape 经过 unit 变换（× elem_bytes / 128）
- `stride[]` = element_stride 经过 unit 变换（× elem_bytes / 128）

**本例计算**（tensor<8x4x256>，element_stride = [256, 2048, 1]）：
| 维度 | shape | element_stride | len (shape × 2 / 128) | str (elem_stride × 2 / 128) |
|------|-------|----------------|----------------------|----------------------------|
| 0    | 8     | 256            | 8                    | 4                          |
| 1    | 4     | 2048           | 4                    | 32                         |
| 2    | 256   | 1              | 4                    | 1                          |

生成结果：
```
src_strides = [[4, 4, 8, 1], [1, 32, 4, 0]]
```

> **DMA 搬运后的 layout 变化**：经过 DMA 实际搬运后，目标侧的数据变为连续存放。例如 load 的结果会被视为一个连续的 tensor，element_stride 重置为行优先的连续布局。

### dst_strides 计算

dst_strides 在 L2 侧添加跨 Core 的 stride（当存在 core_dim_axis 时）：
- 跨 Core 步长 = L2_SIZE / 128 = 2048

### IR 示例

**Before:**
```mlir
%0 = kl.rdma(%tensor: @ tcm -> @ l2:0x10000)
```

**After:**
```mlir
%0 = kl.rdma(%tensor: @ tcm -> @ l2:0x10000) {
    src_strides = [[32, 4, 1, 1], [1, 4, 0, 0]],
    dst_strides = [[32, 4, 1, 1], [1, 2048, 0, 0]]
}
```

---

## 6. VectorOpLoweringPass

**作用**：将计算操作转换为 KL 计算操作。

### 背景

此 Pass 将高层的计算操作向 AGOPS kernel 对齐，生成后端可直接处理的 KL 计算操作。转换后的操作携带了 kernel 执行所需的完整信息（操作类型、输入输出、归约轴等）。

### 转换映射

| High-IR | KL-IR |
|---------|-------|
| Add/Sub/Mul/Div | KlBinaryOp |
| MulMul | KlTernaryOp |
| Reduce/PowReduce/MaxReduce/MinReduce | KlReduce |
| MulsAddsRsqrt | KlFusedOp |

### 数据变化

| 属性 | Before | After |
|------|--------|-------|
| 操作类型 | nnrt.add 等 | kl.binary_op 等 |
| op_kind | 无 | 具体操作类型（如 "add", "mul"）|
| dst | 无 | 输出 tensor 类型信息 |
| reduce_axis | 无（Reduce 操作）| 归约轴索引 |

### IR 示例

**Before:**
```mlir
%c = nnrt.add(%a, %b) : tensor<4x16x256>
```

**After:**
```mlir
%c = kl.binary_op(%a, %b) {
    op_kind = "add",
    dst = kl.tensor<4x16x256> @ l2:0x20000
} : kl.tensor<4x16x256>
```

**Reduce 示例:**

**Before:**
```mlir
%sum = nnrt.reduce(%a) axis = 2 : tensor<4x16x256> -> tensor<4x16>
```

**After:**
```mlir
%sum = kl.reduce(%a) {
    op_kind = "sum",
    reduce_axis = 2,
    dst = kl.tensor<4x16> @ l2:0x30000
} : kl.tensor<4x16>
```

---

## 7. NocCommLoweringPass

**作用**：将 NOC 和 Core 通信操作转换为 DMA 操作。

### 背景

硬件提供两层通信能力：
- **NOC（Network on Chip）**：Tile 间通信，通过片上网络在不同 Tile 之间传输数据
- **Core 通信**：同一 Tile 内的 4 个 Core 之间共享 L2，通过 TDMA 进行数据交换

此 Pass 将高层的通信语义映射到具体的 DMA 操作。

### 转换映射

| High-IR | KL-IR | 说明 |
|---------|-------|------|
| NocGather | KlWDMA | Tile 间数据汇聚 |
| NocBroadcast | KlWDMA | Tile 间数据广播 |
| CoreMerge | KlTDMA | Core 间数据汇聚 |
| CoreBroadcast | KlTDMA | Core 间数据广播 |

### 数据变化

| 属性 | Before | After |
|------|--------|-------|
| 操作类型 | nnrt.core_merge 等 | kl.tdma 等 |
| core_dim_axis | 有值（如 0） | None（CoreMerge 后）|
| core_map | 多 Core 分布 | 单 Core（CoreMerge 后）|

### core_dim_axis 变化

CoreMerge 和 CoreBroadcast 会改变 tensor 的 Core 分布状态：

| 操作 | core_dim_axis 变化 | 说明 |
|------|-------------------|------|
| CoreMerge | 有值 → None | 数据从多 Core 汇聚到单 Core |
| CoreBroadcast | None → 有值 | 数据从单 Core 广播到多 Core |

### IR 示例

**CoreMerge:**
```mlir
// Before: 4 个 Core 各持有 tensor<4x16x256> 的一部分
%merged = nnrt.core_merge(%split_data) axis = 0
// %split_data: core_dim_axis = 0

// After:
%merged = kl.tdma(%split_data) {
    mode = "merge",
    src_core_map = {axis=0, num=4},
    dst_core_map = None  // 汇聚后无 Core 分布
}
// %merged: core_dim_axis = None
```

**CoreBroadcast:**
```mlir
// Before: 单 Core 持有完整 tensor<64x256>
%broadcast = nnrt.core_broadcast(%data) axis = 0, num = 4

// After:
%broadcast = kl.tdma(%data) {
    mode = "broadcast",
    src_core_map = None,
    dst_core_map = {axis=0, num=4}
}
// %broadcast: core_dim_axis = 0，形状变为 tensor<4x64x256>
```

---

## 8. SynchronizeLoweringPass

**作用**：将 Synchronize 操作转换为 KL 同步指令。

### Barrier 处理逻辑

根据 Synchronize 的 target 属性决定处理方式：

| target | 处理方式 |
|--------|----------|
| 有 target | barrier 附加到目标操作（如 DMA、计算 kernel）的 sb/wb 属性上 |
| 无 target (None) | 生成独立的 KlScalarSet/KlScalarWait 指令 |

**附加到 kernel 示例**：
```mlir
// barrier 附加到 DMA 操作
%0 = kl.rdma(...) {sb = [1], wb = [2]}
```

**生成独立指令示例**：
```mlir
// 无 target 时生成独立的同步指令
kl.scalar_wait(barriers = [2])
kl.scalar_set(barriers = [1])
```

### 转换规则（无 target 时）

| 条件 | 生成操作 |
|------|----------|
| wb 非空 | KlScalarWait（等待 barrier）|
| inter_wb 非空 | KlScalarWaitInter（等待 Tile 间 barrier）|
| sb 非空 | KlScalarSet（设置 barrier）|
| inter_sb 非空 | KlScalarSetInterBarrier（设置 Tile 间 barrier）|

---

## 9. 完整示例：数据变化全流程

以简单的 add 操作为例，输入 tensor 形状为 `8x64x256`，在 axis=1 进行 4 Core 并行：

```mlir
# 初始 (translator 输出)
# Python DSL: ta = Tensor([8, 64, 256])
# core_parallel(ta, axis=1, num=4)
%ta: tensor<8x64x256>

# core_parallel 块内（切分后的局部视图）
nnrt.parallel([%ta]) level = "core", num = 4, axis = [1] {
  ^entry(%c: tensor<8x16x256>):  // 每 Core 看到 8x16x256
    %loaded = nnrt.load(%c) l2_addr = 0
}

# ========================================
# After CoreDimMaterializePass
# ========================================
# CoreSplit 恢复 Core 维度：在 axis=1 插入 core_num=4
%ta_split = nnrt.core_split(%ta) axis = 1, num = 4
// %ta_split: tensor<8x4x16x256>
//               ↑ Core 维度
// core_dim_axis = 1

%loaded = nnrt.load(%ta_split) l2_addr = 0

# ========================================
# After TensorTypeLoweringPass
# ========================================
%ta_split: kl.tensor<8x4x16x256> @ tcm:0x0, core_map = None
// 函数参数在 TCM

%loaded: kl.tensor<8x4x16x256> @ l2:0x0, core_map = {axis=1, num=4}
// Load 结果在 L2，带 Core 映射
  = nnrt.load(%ta_split) l2_addr = 0

# ========================================
# After LoadStoreLoweringPass
# ========================================
%loaded = kl.rdma(
    src = %ta_split: kl.tensor<8x4x16x256> @ tcm:0x0,
    dst = kl.tensor<8x4x16x256> @ l2:0x0, core_map = {axis=1, num=4}
)

# ========================================
# After DMAStrideComputePass
# ========================================
%loaded = kl.rdma(
    src = %ta_split: kl.tensor<8x4x16x256> @ tcm:0x0,
    dst = kl.tensor<8x4x16x256> @ l2:0x0, core_map = {axis=1, num=4}
) {
    src_strides = None,  // TCM 侧连续，无需 stride
    dst_strides = [[32, 4, 8, 1], [1, 2048, 1, 0]]
    // L2 侧：在 Core 维度（axis=1）跨 Core 步长 = 2048（L2_SIZE/128）
}

# Stride 计算说明（shape = [8, 4, 16, 256], bf16）:
# - len = [8, 4, 16, 256×2/128] = [8, 4, 16, 4] → 按 DMA 格式重排为 [32, 4, 8, 1]
# - dst 在 axis=1 (Core 维度) 的 stride = L2_SIZE / 128 = 262144 / 128 = 2048
```

---

## 10. 调试：查看各阶段 IR

```python
result = task.generate(backend='ir')
result.run_passes(capture_ir=True)

result.dump_ir('01_after_core.mlir', after_pass='CoreDimMaterialize')
result.dump_ir('02_after_type.mlir', after_pass='TensorTypeLowering')
result.dump_ir('03_after_load.mlir', after_pass='LoadStoreLowering')
result.dump_ir('04_after_stride.mlir', after_pass='DMAStrideCompute')
```

---

## 下一步

了解 Pass 数据变换后，继续阅读：
- [代码生成](08-code-generation.md) - 后端代码生成详解
- [调试指南](09-debugging-guide.md) - IR 调试方法
