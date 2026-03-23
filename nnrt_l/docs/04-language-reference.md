# 语言参考

本章提供 NNRT-L 的完整语言参考，包括函数定义、类型系统和所有操作的详细说明。

---

## 1. 函数定义

### 1.1 @l.function 装饰器

使用 `@l.function` 装饰器标记需要编译为 IR 的函数：

```python
from AGOPS import nnrt_l as l
from AGOPS.utility import SHTensor, SHType, BufferType

class MyTask:
    @l.function
    def compute(self,
                input: SHTensor,              # 输入张量
                output: SHTensor,             # 输出张量
                M: l.Var,                     # 动态维度
                N: l.Var,
                BLOCK: l.constexpr = 128):    # 编译期常量
        # 函数体
        pass
```

### 1.2 参数类型

| 参数类型 | 说明 | 示例 |
|----------|------|------|
| `SHTensor` | 张量参数 | `input: SHTensor` |
| `Var` | 动态维度变量 | `M: l.Var` |
| `constexpr` | 编译期常量 | `BLOCK: l.constexpr = 64` |
| `static_range` | 编译期循环展开 | `for k in l.static_range(n)` |

### 1.3 调用与生成

```python
def generate(self):
    # 创建输入张量
    shape = (52, 4, 16, 256)
    ta = SHTensor(SHType.fp16, 0, BufferType.TCM, shape, None, name='ta')
    tb = SHTensor(SHType.fp16, 0, BufferType.TCM, shape, None, name='tb')

    # 调用计算函数，生成 IR
    result = self.compute(ta, tb)

    # 导出 IR
    result.dump_ir('output.mlir')

    # 或指定后端
    result = self.compute(ta, tb, _backend='numpy')
```

---

## 2. 类型系统

### 2.1 Tensor 类型

```python
Tensor[(shape), dtype]
```

| 属性 | 说明 | 示例 |
|------|------|------|
| `shape` | 张量形状 | `(M, 128)`, `(52, 4, N, 16)` |
| `dtype` | 数据类型 | `"fp16"`, `"bf16"`, `"fp32"` |

### 2.2 支持的数据类型

| 类型 | 说明 | 字节数 |
|------|------|--------|
| `fp16` | 16位浮点数 | 2 |
| `bf16` | BFloat16 | 2 |
| `fp32` | 32位浮点数 | 4 |

### 2.3 Var - 动态维度

```python
from AGOPS import nnrt_l as l

# 创建动态维度变量
m = l.Var("m")
n = l.Var("n")

# 使用动态维度
ta = SHTensor(SHType.fp16, 0, BufferType.TCM, [52, 4, m, 16], None, name='ta')
```

### 2.4 constexpr - 编译期常量

```python
@l.function
def compute(self, TA, TB,
            BLOCK_SIZE: l.constexpr = 128,    # 编译时已知
            NUM_CORES: l.constexpr = 4):
    # BLOCK_SIZE 和 NUM_CORES 在编译时是常量
    for i in range(BLOCK_SIZE):
        pass
```

### 2.5 static_range - 编译期循环展开

`static_range` 用于在**翻译期**（Python → IR）展开循环。与 `range` 不同，`static_range` 不生成 `scf.for` IR 节点，而是将循环体复制 N 次，每次迭代的循环变量为 `constexpr(i)`。

**使用场景**：当循环内需要根据迭代次数在编译期选择不同的地址、分支或参数时（例如 ping-pong 缓冲区），必须使用 `static_range`。

```python
for k in l.static_range(tile_k_num):
    if k == 0:                        # 编译期求值，不生成 scf.if
        acc = l.gemm(self.L2_ACC_0, ...)
    else:
        res = l.gemm(self.L2_GEMM_TMP, ...)
        addr = self.L2_ACC_0 if k % 2 == 1 else self.L2_ACC_1  # 编译期求值
        acc = l.add(addr, ...)
```

**`range` vs `static_range` 对比**：

| 特性 | `range` | `static_range` |
|------|---------|----------------|
| IR 输出 | 生成 `scf.for` 节点 | 不生成循环节点，循环体展开为独立 IR |
| 循环变量类型 | IR Value（运行时归纳变量） | `constexpr(int)`（编译期常量） |
| 条件分支 | `if k == 0` 生成 `scf.if` | `if k == 0` 在编译期求值，只保留一个分支 |
| 三元表达式 | 不支持编译期求值 | `a if k % 2 == 1 else b` 编译期求值 |
| 迭代间变量传递 | 需要 `iter_args`（尚未支持） | 自然传递（Python 作用域） |
| 适用场景 | 迭代次数为动态值或运行时循环 | ping-pong 缓冲区、K-tiling 等需要编译期地址选择 |

**支持的参数形式**：

```python
l.static_range(stop)              # 等价于 range(0, stop, 1)
l.static_range(start, stop)       # 等价于 range(start, stop, 1)
l.static_range(start, stop, step) # 等价于 range(start, stop, step)
```

**编译期条件求值**：

在 `static_range` 循环中，由于循环变量 `k` 是 `constexpr`：

- `if k == 0:` → `k == 0` 返回 `constexpr(True/False)`，`visit_If` 识别为静态条件，不生成 `scf.if`，只保留对应分支的 IR
- `a if k % 2 == 1 else b` → 三元表达式（`visit_IfExp`）编译期求值，直接返回对应的值

**展开效果示例**：

当 `tile_k_num = 3` 时，以下代码：

```python
for k in l.static_range(tile_k_num):
    if k == 0:
        acc = l.gemm(self.L2_ACC_0, f_all_k, weight[k])
    else:
        res = l.gemm(self.L2_GEMM_TMP, f_all_k, weight[k])
        prev_addr = self.L2_ACC_0 if k % 2 == 1 else self.L2_ACC_1
        curr_addr = self.L2_ACC_1 if k % 2 == 1 else self.L2_ACC_0
        prev_acc = l.make_tensor_view(prev_addr, acc.shape, acc.dtype)
        acc = l.add(curr_addr, prev_acc, res)
```

翻译器展开为 3 段独立 IR（无 `scf.for`、无 `scf.if`）：

- k=0: `gemm → ACC_0`
- k=1: `gemm → TMP`, `add(ACC_0, TMP) → ACC_1`
- k=2: `gemm → TMP`, `add(ACC_1, TMP) → ACC_0`

每段 IR 中的地址在编译期已确定，无需运行时分支。

---

## 3. 并行操作

### 3.1 parallel - Tile 级并行

```python
with l.parallel(tensors, axis) as tile_views:
    ...
```

**参数**：

| 参数 | 类型 | 说明 |
|------|------|------|
| `tensors` | `list[Tensor]` | 要并行处理的张量列表 |
| `axis` | `list[int]` | 每个张量的切分轴 |

**返回**：`tile_views` - 切分后的 Tile 视图列表

**边界条件**：

| 条件 | 要求 |
|------|------|
| `axis` 范围 | 0 ≤ axis < tensor.ndim |
| 切分轴大小 | tensor.shape[axis] 必须等于 52（Tile 数） |
| `tensors` 和 `axis` 长度 | 必须相等 |

**性能提示**：
- 选择最外层维度作为切分轴，通常能获得最好的内存访问模式
- 如果数据布局是 `[batch, ...]`，通常 `axis=0` 是最佳选择

**示例**：
```python
# 输入: TA [52, 4, 16, 256], TB [52, 4, 16, 256]
# axis=0 表示沿第一维切分
with l.parallel([TA, TB], axis=[0, 0]) as t:
    # t[0]: [4, 16, 256] - 每个 Tile 看到的 TA
    # t[1]: [4, 16, 256] - 每个 Tile 看到的 TB
    pass
```

### 3.2 core_parallel - Core 级并行

```python
with l.core_parallel(tensors, axis) as core_views:
    ...
```

**参数**：

| 参数 | 类型 | 说明 |
|------|------|------|
| `tensors` | `list[Tensor]` | 要并行处理的张量列表（通常是 tile_view） |
| `axis` | `list[int]` | 每个张量的切分轴 |

**返回**：`core_views` - 切分后的 Core 视图列表

**边界条件**：

| 条件 | 要求 |
|------|------|
| 使用位置 | 必须在 `l.parallel` 内部 |
| `axis` 范围 | 0 ≤ axis < tensor.ndim |
| 切分轴大小 | tensor.shape[axis] 必须能被 4 整除 |

**常见错误**：

```python
# ❌ 错误：不在 parallel 内部
with l.core_parallel([TA], axis=[0]) as c:  # 失败！
    pass

# ✅ 正确：在 parallel 内部
with l.parallel([TA], axis=[0]) as t:
    with l.core_parallel([t[0]], axis=[0]) as c:
        pass

# ❌ 错误：切分轴大小不能被 4 整除
# t[0].shape = [3, 16, 256]  # 3 不能被 4 整除
with l.core_parallel([t[0]], axis=[0]) as c:  # 失败！
    pass

# ✅ 正确：切分轴大小能被 4 整除
# t[0].shape = [4, 16, 256]  # 4 可以被 4 整除
with l.core_parallel([t[0]], axis=[0]) as c:
    # c[0].shape = [1, 16, 256]
    pass
```

**性能提示**：
- Core 并行的切分轴应该选择能均匀分配的维度
- 如果数据不能均匀分到 4 个 Core，考虑先用 `l.pad` 填充

**示例**：
```python
# tile_view: [4, 16, 256]
# axis=0 表示沿第一维切分到 4 个 Core
with l.core_parallel([t[0], t[1]], axis=[0, 0]) as c:
    # c[0]: [1, 16, 256] - 每个 Core 看到的数据
    pass
```

**注意**：`core_parallel` 保留 size=1 的 core 维度。

---

## 4. 形状变换操作

### 4.1 reshape

```python
result = l.reshape(tensor, new_shape)
```

改变张量的逻辑形状（不改变数据）。

| 参数 | 类型 | 说明 |
|------|------|------|
| `tensor` | `Tensor` | 输入张量 |
| `new_shape` | `list[int]` | 新形状 |

**边界条件**：

| 条件 | 要求 |
|------|------|
| 元素总数 | `prod(new_shape)` 必须等于 `prod(tensor.shape)` |
| 连续性 | 输入张量必须是内存连续的 |

**常见错误**：

```python
# ❌ 错误：元素总数不匹配
# 原形状 [4, 16, 16] = 1024 元素
# 新形状 [4, 16, 32] = 2048 元素
t_bad = l.reshape(t, [4, 16, 32])  # 失败！

# ✅ 正确：元素总数匹配
# [4, 16, 16] = 1024 -> [4, 256] = 1024
t_good = l.reshape(t, [4, 256])
```

**性能提示**：
- reshape 是零拷贝操作，不产生数据移动
- 频繁 reshape 不影响性能

**示例**：
```python
# [4, 256, 256] -> [4, 16, 16, 256]
t_reshaped = l.reshape(t[0], [4, 16, 16, 256])
```

### 4.2 transpose

```python
result = l.transpose(tensor, perm)
```

转置张量维度。

| 参数 | 类型 | 说明 |
|------|------|------|
| `tensor` | `Tensor` | 输入张量 |
| `perm` | `tuple[int]` | 维度排列顺序 |

**示例**：
```python
# [4, m//16, 16, 16] -> [m//16, 4, 16, 16]
t_transposed = l.transpose(t, (1, 0, 2, 3))
```

### 4.3 subview

```python
result = l.subview(tensor, offsets, sizes)
```

提取张量的子视图。

| 参数 | 类型 | 说明 |
|------|------|------|
| `tensor` | `Tensor` | 输入张量 |
| `offsets` | `list[int]` | 各维度起始偏移 |
| `sizes` | `list[int]` | 各维度大小 |

**边界条件**：

| 条件 | 要求 |
|------|------|
| `offsets` 长度 | 必须等于 tensor.ndim |
| `sizes` 长度 | 必须等于 tensor.ndim |
| 范围检查 | `offsets[i] + sizes[i] ≤ tensor.shape[i]` |
| 非负 | `offsets[i] ≥ 0` 且 `sizes[i] > 0` |

**常见错误**：

```python
# tensor.shape = [1, 65536]

# ❌ 错误：超出范围
tile = l.subview(tensor, [0, 60000], [1, 10000])  # 60000 + 10000 > 65536

# ✅ 正确：在范围内
tile = l.subview(tensor, [0, 32768], [1, 32768])  # 32768 + 32768 = 65536

# ❌ 错误：维度数不匹配
tile = l.subview(tensor, [0], [32768])  # tensor 是 2 维，但只给了 1 个偏移

# ✅ 正确：维度数匹配
tile = l.subview(tensor, [0, 0], [1, 32768])
```

**性能提示**：
- subview 是零拷贝操作
- 适合循环分块处理大数据

**示例**：
```python
# 从 [1, 65536] 提取 [1, 32768]
tile = l.subview(c[0], [0, i * 32768], [1, 32768])
```

### 4.4 split

```python
result = l.split(tensor, axis, factor)
```

沿指定轴切分张量。

| 参数 | 类型 | 说明 |
|------|------|------|
| `tensor` | `Tensor` | 输入张量 |
| `axis` | `int` | 切分轴 |
| `factor` | `int` | 切分因子 |

**示例**：
```python
# [256] -> [16, 16]
t_split = l.split(t, axis=0, factor=16)
```

### 4.5 collapse

```python
result = l.collapse(tensor, start, end)
```

合并连续维度。

| 参数 | 类型 | 说明 |
|------|------|------|
| `tensor` | `Tensor` | 输入张量 |
| `start` | `int` | 起始维度 |
| `end` | `int` | 结束维度（不包含） |

**示例**：
```python
# [4, 16, 16] -> [64, 16]
t_collapsed = l.collapse(t, 0, 2)
```

---

## 5. 内存操作

### 5.1 load

```python
result = l.load(l2_addr, tensor, memory_space="tcm")
```

将数据从 TCM 加载到 L2。

| 参数 | 类型 | 说明 |
|------|------|------|
| `l2_addr` | `int` | L2 目标地址 |
| `tensor` | `Tensor` | 源张量（TCM 中） |
| `memory_space` | `str` | 源内存空间，默认 "tcm" |

**Core 并行行为**：在 `core_parallel` 内部调用时，会自动将数据加载到 4 个 Core 的 L2 上，每个 Core 加载其对应的数据分片。

**边界条件**：

| 条件 | 要求 |
|------|------|
| `l2_addr` 范围 | 0 ≤ l2_addr < 0x40000 (256KB) |
| 数据大小 | 数据 + l2_addr 不能超过 L2 容量 |
| 对齐 | 建议 128 字节对齐以获得最佳性能 |

**性能提示**：
- 128 字节对齐的地址能获得最佳 DMA 性能
- 尽量一次加载连续数据，避免多次小块传输

**示例**：
```python
l_data = l.load(0x0, c[0])      # 加载到 L2 地址 0
l_data = l.load(0x10000, c[1])  # 加载到 L2 地址 0x10000
```

### 5.2 store

```python
result = l.store(src_tensor, from_l2_addr, dst_tensor)
```

将数据从 L2 存回 TCM。

| 参数 | 类型 | 说明 |
|------|------|------|
| `src_tensor` | `Tensor` | 源张量（L2 中） |
| `from_l2_addr` | `int` | L2 源地址 |
| `dst_tensor` | `Tensor` | 目标张量（TCM 中） |

**Core 并行行为**：在 `core_parallel` 内部调用时，会自动从 4 个 Core 的 L2 存回数据，每个 Core 存回其对应的数据分片。

**示例**：
```python
res = l.store(l_result, 0x20000, c[2])
```

---

## 6. 计算操作

### 6.1 add

```python
result = l.add(l2_addr, a, b)
```

逐元素加法。

| 参数 | 类型 | 说明 |
|------|------|------|
| `l2_addr` | `int` | 结果存储的 L2 地址 |
| `a` | `Tensor` | 第一个操作数 |
| `b` | `Tensor` | 第二个操作数 |

**示例**：
```python
l_c = l.add(0x20000, l_a, l_b)  # l_c = l_a + l_b
```

### 6.2 reduce

```python
result = l.reduce(l2_addr, tensor, axis, keep_axis=False)
```

沿指定轴归约求和。

| 参数 | 类型 | 说明 |
|------|------|------|
| `l2_addr` | `int` | 结果存储的 L2 地址 |
| `tensor` | `Tensor` | 输入张量 |
| `axis` | `list[int]` | 归约轴 |
| `keep_axis` | `bool` | 是否保留归约维度 |

**边界条件**：

| 条件 | 要求 |
|------|------|
| `axis` 范围 | 所有 axis 值必须在 [0, tensor.ndim) 内 |
| `l2_addr` | 必须是有效的 L2 地址，且结果不能与输入重叠 |

**常见错误**：

```python
# tensor.shape = [4, 16, 16]

# ❌ 错误：axis 超出范围
l_sum = l.reduce(addr, tensor, axis=[3])  # tensor 只有 3 维

# ✅ 正确：axis 在范围内
l_sum = l.reduce(addr, tensor, axis=[0])

# ❌ 错误：输入输出地址重叠可能导致问题
l_data = l.load(0x0, c[0])
l_sum = l.reduce(0x0, l_data, axis=[0])  # 可能覆盖输入

# ✅ 正确：使用不同的地址
l_data = l.load(0x0, c[0])
l_sum = l.reduce(0x10000, l_data, axis=[0])
```

**性能提示**：
- 归约操作通常需要较多计算，考虑先在 Core 级归约再做跨 Core 合并
- `keep_axis=True` 便于后续广播操作

**示例**：
```python
# [4, 16, 16] reduce axis=[0] -> [16, 16] 或 [1, 16, 16] (keep_axis=True)
l_sum = l.reduce(addr, l_input, axis=[0], keep_axis=True)
```

### 6.3 pow_reduce

```python
result = l.pow_reduce(l2_addr, tensor, axis, keep_axis=False)
```

平方后归约求和（用于 RMS 计算）。

| 参数 | 类型 | 说明 |
|------|------|------|
| `l2_addr` | `int` | 结果存储的 L2 地址 |
| `tensor` | `Tensor` | 输入张量 |
| `axis` | `list[int]` | 归约轴 |
| `keep_axis` | `bool` | 是否保留归约维度 |

**示例**：
```python
# 计算 sum(x^2)
l_sq_sum = l.pow_reduce(addr, l_input, axis=[2], keep_axis=True)
```

### 6.4 muls_adds_rsqrt

```python
result = l.muls_adds_rsqrt(l2_addr, tensor, eps, mean)
```

融合操作：`rsqrt(tensor / mean + eps)`。

| 参数 | 类型 | 说明 |
|------|------|------|
| `l2_addr` | `int` | 结果存储的 L2 地址 |
| `tensor` | `Tensor` | 输入张量 |
| `eps` | `float` | epsilon 值 |
| `mean` | `int` | 除数（元素总数） |

**示例**：
```python
# 计算 1/sqrt(sum/n + eps)
l_rms = l.muls_adds_rsqrt(addr, l_sum, eps=1e-5, mean=1024)
```

### 6.5 mul_mul_op

```python
result = l.mul_mul_op(l2_addr, a, b, c)
```

三元乘法：`a * b * c`。

| 参数 | 类型 | 说明 |
|------|------|------|
| `l2_addr` | `int` | 结果存储的 L2 地址 |
| `a` | `Tensor` | 第一个操作数 |
| `b` | `Tensor` | 第二个操作数 |
| `c` | `Tensor` | 第三个操作数 |

**示例**：
```python
# result = input * rms * weight
l_result = l.mul_mul_op(addr, l_input, l_rms, l_weight)
```

---

## 7. Padding 操作

### 7.1 pad

```python
result = l.pad(tensor, axis, dst_len, value=0)
```

沿指定轴填充到目标长度。

| 参数 | 类型 | 说明 |
|------|------|------|
| `tensor` | `Tensor` | 输入张量 |
| `axis` | `int` | 填充轴 |
| `dst_len` | `int` | 目标长度 |
| `value` | `number` | 填充值，默认 0 |

**示例**：
```python
# [1, 16, 1] -> [1, 64, 1] (axis=1 填充到 64)
l_padded = l.pad(l_partial, axis=1, dst_len=64)
```

### 7.2 depad

```python
result = l.depad(tensor, axis, dst_len)
```

去除填充，截取到原始长度。

| 参数 | 类型 | 说明 |
|------|------|------|
| `tensor` | `Tensor` | 输入张量 |
| `axis` | `int` | 去填充轴 |
| `dst_len` | `int` | 目标长度 |

**示例**：
```python
# [1, 1, 64] -> [1, 1, 16] (axis=2 截取到 16)
l_weight_16 = l.depad(l_weight, axis=2, dst_len=16)
```

---

## 8. Core 级通信

### 8.1 core_merge

```python
result = l.core_merge(l2_addr, tensor, axis=0)
```

合并所有 Core 的数据到一个 Core。

| 参数 | 类型 | 说明 |
|------|------|------|
| `l2_addr` | `int` | 结果存储的 L2 地址 |
| `tensor` | `Tensor` | 输入张量 |
| `axis` | `int` | 合并轴 |

**示例**：
```python
# 每个 Core 有 [1, 64, 1]
# 合并后 Core 0 有 [4, 64, 1]
l_merged = l.core_merge(addr, l_data, axis=0)
```

**语义**：
- Core 1, 2, 3 的数据传输到 Core 0
- 结果张量的 core 维度变为 4（所有 Core 的数据）

### 8.2 core_broadcast

```python
result = l.core_broadcast(l2_addr, tensor, src_core=0)
```

从一个 Core 广播数据到所有 Core。

| 参数 | 类型 | 说明 |
|------|------|------|
| `l2_addr` | `int` | 结果存储的 L2 地址 |
| `tensor` | `Tensor` | 输入张量 |
| `src_core` | `int` | 源 Core ID |

**示例**：
```python
# Core 0 有 [1, 64, 1]
# 广播后所有 Core 都有相同数据
l_bcast = l.core_broadcast(addr, l_reduced, src_core=0)
```

---

## 9. ID 与配置操作

### 9.1 get_tile_id

```python
tid = l.get_tile_id()
```

返回当前 Tile ID (0 ~ 51)。

### 9.2 get_tile_num

```python
tnum = l.get_tile_num()
```

返回 Tile 总数 (52)。

### 9.3 get_core_id

```python
cid = l.get_core_id()
```

返回当前 Core ID (0 ~ 3)。

### 9.4 get_core_num

```python
cnum = l.get_core_num()
```

返回 Core 总数 (4)。

---

## 10. 张量视图创建

### 10.1 make_tensor_view

```python
view = l.make_tensor_view(addr, shape, dtype=None)
```

创建本地 L2 内存的张量视图。

| 参数 | 类型 | 说明 |
|------|------|------|
| `addr` | `int` | L2 内存地址 |
| `shape` | `list[int]` | 数据的逻辑形状 |
| `dtype` | `str` | 数据类型，默认 fp16 |

> **重要**：`make_tensor_view` 创建的张量对应**调用时所在的 View 层级**。在 `parallel` 下调用生成 Tile View，在 `core_parallel` 下调用生成 Core View。

**示例**：
```python
with l.parallel([TA], axis=[0]) as t:
    # 在 parallel 下调用 → 生成 Tile 级视图
    l_tile_view = l.make_tensor_view(addr=0x10000, shape=[52, 32, 1])

    with l.core_parallel([t[0]], axis=[0]) as c:
        # 在 core_parallel 下调用 → 生成 Core 级视图
        l_core_view = l.make_tensor_view(addr=0x20000, shape=[1, 16, 1])
```

---

## 11. 同步操作

### 11.1 synchronize

```python
l.synchronize(tensor, sb=0, wb=0, inter_sb=None, inter_wb=None)
```

设置同步屏障。

| 参数 | 类型 | 说明 |
|------|------|------|
| `tensor` | `Tensor/None` | 要同步的张量 |
| `sb` | `int` | 本地 send barrier (0=无, -1=不设置) |
| `wb` | `int/list` | 本地 wait barrier (-1=无) |
| `inter_sb` | `int` | Tile 间 send barrier |
| `inter_wb` | `int` | Tile 间 wait barrier |

**示例**：
```python
# 等待 barrier 1，设置 barrier 2
l.synchronize(l_data, sb=2, wb=1)

# 跨 Tile 信号
l.synchronize(l_data, inter_sb=6)

# 跨 Tile 等待
l.synchronize(None, inter_wb=6)

# 组合使用
l.synchronize(l_data, sb=2, wb=1, inter_sb=6, inter_wb=5)

# 等待多个 barrier
l.synchronize(l_data, sb=10, wb=[14, 5])
```

### 11.2 set_barrier_semaphore

```python
l.set_barrier_semaphore(barrier_id, count)
```

配置 barrier 的信号量计数。

| 参数 | 类型 | 说明 |
|------|------|------|
| `barrier_id` | `int` | Barrier 编号 (0-15) |
| `count` | `int` | 信号计数 |

**示例**：
```python
# Tile 0 配置 barrier 6 需要 51 个信号
if tid == 0:
    l.set_barrier_semaphore(6, 51)
```

---

## 12. 操作速查表

### 并行操作

| 操作 | 签名 | 说明 |
|------|------|------|
| `parallel` | `parallel(tensors, axis)` | Tile 级并行 |
| `core_parallel` | `core_parallel(tensors, axis)` | Core 级并行 |

### 形状变换

| 操作 | 签名 | 说明 |
|------|------|------|
| `reshape` | `reshape(tensor, shape)` | 重塑形状 |
| `transpose` | `transpose(tensor, perm)` | 转置 |
| `subview` | `subview(tensor, offsets, sizes)` | 子视图 |
| `split` | `split(tensor, axis, factor)` | 切分 |
| `collapse` | `collapse(tensor, start, end)` | 合并维度 |
| `reinterpret_cast` | `reinterpret_cast(tensor, dtype)` | 类型重解释 |

### 内存操作

| 操作 | 签名 | 说明 |
|------|------|------|
| `load` | `load(l2_addr, tensor)` | TCM → L2 |
| `store` | `store(src, addr, dst)` | L2 → TCM |

### 计算操作

| 操作 | 签名 | 说明 |
|------|------|------|
| `add` | `add(addr, a, b)` | 加法 |
| `reduce` | `reduce(addr, tensor, axis)` | 归约求和 |
| `pow_reduce` | `pow_reduce(addr, tensor, axis)` | 平方归约 |
| `muls_adds_rsqrt` | `muls_adds_rsqrt(addr, t, eps, mean)` | 融合 rsqrt |
| `mul_mul_op` | `mul_mul_op(addr, a, b, c)` | 三元乘法 |

### Padding

| 操作 | 签名 | 说明 |
|------|------|------|
| `pad` | `pad(tensor, axis, dst_len)` | 填充 |
| `depad` | `depad(tensor, axis, dst_len)` | 去填充 |

### Core 通信

| 操作 | 签名 | 说明 |
|------|------|------|
| `core_merge` | `core_merge(addr, tensor, axis)` | Core 合并 |
| `core_broadcast` | `core_broadcast(addr, tensor, src_core)` | Core 广播 |

### 循环控制

| 操作 | 签名 | 说明 |
|------|------|------|
| `range` | `for i in range(n)` | 运行时循环，生成 `scf.for` |
| `static_range` | `for i in l.static_range(n)` | 编译期展开，循环变量为 `constexpr` |

---

## 下一步

掌握语言参考后，继续阅读：
- [NOC 操作](05-noc-operations.md) - NOC 通信详解
