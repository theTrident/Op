# 术语表

本文档定义 NNRT-L 相关的术语和缩写。

---

## 硬件术语

| 术语 | 英文 | 说明 |
|------|------|------|
| **Tile** | Tile | DB500 的计算单元，单芯片共 52 个 |
| **Core** | Core | Tile 内的计算核心，每个 Tile 有 4 个 |
| **L2** | L2 Cache | Core 级私有缓存，64KB/Core |
| **TCM** | Tightly Coupled Memory | Tile 级共享内存 |
| **DDR** | Double Data Rate | 外部主存储器 |
| **NOC** | Network-on-Chip | 片上网络，Tile 间通信 |
| **DMA** | Direct Memory Access | 直接内存访问 |
| **RDMA** | Read DMA | 读取 DMA（TCM → L2） |
| **WDMA** | Write DMA | 写入 DMA（L2 → TCM） |
| **TDMA** | Transfer DMA | 传输 DMA（Core 间 L2 传输） |

---

## 编程术语

| 术语 | 说明 |
|------|------|
| **View** | 张量的逻辑视图，不复制数据 |
| **Global View** | 整个张量的全局视图 |
| **Tile View** | 单个 Tile 看到的张量切片 |
| **Core View** | 单个 Core 看到的张量切片 |
| **Barrier** | 同步屏障 |
| **Send Barrier (sb)** | 发送同步信号 |
| **Wait Barrier (wb)** | 等待同步信号 |
| **Inter Barrier** | Tile 间同步屏障 |

---

## 编译术语

| 术语 | 说明 |
|------|------|
| **IR** | Intermediate Representation，中间表示 |
| **MLIR** | Multi-Level IR，多层次中间表示 |
| **KL** | Kernel Language，底层内核语言方言 |
| **Pass** | 编译器变换阶段 |
| **Lowering** | 将高级表示转换为低级表示 |
| **Pattern Rewriting** | 基于模式的 IR 重写 |
| **core_dim_axis** | Core 维度所在的轴索引 |
| **constexpr** | 编译期常量，在翻译期已知其值 |
| **static_range** | 编译期循环展开，循环变量为 constexpr，不生成 scf.for |

---

## 操作术语

| 术语 | 说明 |
|------|------|
| **Parallel** | Tile 级并行操作 |
| **Core Parallel** | Core 级并行操作 |
| **Load** | 从 TCM 加载数据到 L2 |
| **Store** | 从 L2 存储数据到 TCM |
| **Reduce** | 归约操作（如求和） |
| **Gather** | 收集多个 Tile 的数据到一个 Tile |
| **Broadcast** | 将一个 Tile 的数据广播到所有 Tile |
| **Core Merge** | 合并多个 Core 的数据 |
| **Core Broadcast** | 在 Core 间广播数据 |

---

## 缩写表

| 缩写 | 全称 | 说明 |
|------|------|------|
| DSL | Domain-Specific Language | 领域特定语言 |
| NPU | Neural Processing Unit | 神经网络处理器 |
| API | Application Programming Interface | 应用编程接口 |
| AST | Abstract Syntax Tree | 抽象语法树 |
| fp16 | 16-bit Floating Point | 16位浮点数 |
| bf16 | BFloat16 | Brain Float 16位浮点 |
| fp32 | 32-bit Floating Point | 32位浮点数 |

---

## 数值常量

| 常量 | 值 | 说明 |
|------|-----|------|
| TILE_NUM | 52 | Tile 总数 |
| CORE_NUM | 4 | 每 Tile 的 Core 数 |
| L2_SIZE | 64KB (0x10000) | 每 Core 的 L2 大小 |
| TILE_L2_SIZE | 256KB (0x40000) | 每 Tile 的 L2 总量 |
| L2_STRIDE_UNIT | 2048 | L2 跨 Core 寻址单位 (256KB/128) |
| BARRIER_MAX | 15 | 最大 Barrier ID |
