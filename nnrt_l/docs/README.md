# NNRT-L 用户文档

欢迎使用 NNRT-L！这是一个用于 DB500 NPU 编程的 Python DSL 框架。

---

## 什么是 NNRT-L

NNRT-L 是一个 **Python DSL（领域特定语言）** 到 **NNRT IR** 再到 **AGOPS Kernel代码** 的编译框架，专为 DB500 NPU 设计。

```
Python DSL  →  NNRT IR  →  硬件代码 (test.c)
                    ↓
              NumPy 参考代码（验证用）[TODO: 尚未实现]
```

NNRT-L 主要聚焦于**高层级的调度工作**，帮助算子开发者快速实现性能可预期、细粒度的算子调度。通过抽象屏蔽部分硬件细节和固定模式，使开发者更专注于高层调度规划，而非底层实现细节。

在AGOPS中，NNRT-L用来完成Task的编写，生成SHJob交给CoreGen，整体runtime，CoreGen都依赖AGOPS框架。

### 为什么需要 NNRT-L

NNRT-L 的设计是为了解决 AGOPS 传统编程方式中的以下问题：

| 传统方式的问题 | NNRT-L 的解决方案 |
|---------------|------------------|
| **编译流程耦合** - 编译流程耦合在 DSL 中，难以维护、测试和扩展 | **分层设计** - DSL → IR → 后端代码，各层职责清晰，可独立演进 |
| **控制流分离** - cfg 编译和控制流描述分离，缺乏统一视图，容易出现不一致 | **统一 IR 表示** - 控制流（if/for/parallel）和计算操作在同一 IR 中表达 |
| **隐式 Layout 变换** - 数据 layout 变换没有显式表达，依赖人为经验，难以理解和调试 | **显式 Layout 操作** - `reshape`, `transpose`, `split`, `subview` 等操作显式表达每一次 layout 变换 |
| **隐式并行** - 没有显式的并行表达，地址及 shape 推导变得困难，容易出错 | **显式并行原语** - `parallel`, `core_parallel` 明确表达并行层次，shape 自动推导 |
| **手写 Engine** - 每个算子需要手写执行引擎，重复劳动且容易出错 | **自动代码生成** - 从 IR 自动生成 AGOPS 后端代码（test.c）和 NumPy 参考代码 |

### 设计目标

- **简化 DB500 NPU 编程**：使用熟悉的 Python 语法，降低学习门槛
- **显式并行表达**：Tile 级（52 个）+ Core 级（4 个）两级并行，shape 自动推导
- **显式 Layout 控制**：所有形状变换通过 IR 操作显式表达
- **编译时确定**：调度和地址规划在编译时完成，生成确定性代码
- **自动 DMA 生成**：从高层操作自动推导 DMA 参数
- **可调试性**：IR 一致性保证、NumPy 后端验证 [TODO: NumPy 后端待实现]

### 核心优势

| 特性 | 说明 |
|------|------|
| **零性能损失** | 生成代码可达到与手写算子相同的性能，无额外性能开销 |
| **性能可预估** | 通过 IR 生成理论性能模型（Cost Model），便于性能调优 |
| **Python 语法** | 无需学习新语言，使用 Python 装饰器和上下文管理器 |
| **显式控制** | 手动管理内存地址和同步，提供最大灵活性 |
| **IR 可视化** | 生成可读的 MLIR 格式 IR，便于调试 |
| **多后端支持** | 同时支持 AGOPS 硬件后端和 NumPy 参考实现 |

### AI 辅助编程友好

NNRT-L 的设计特性使其非常适合与 AI 编程助手（如 Claude、Copilot）配合使用：

| 特性 | 对 AI 编程的帮助 |
|------|------------------|
| **结构化 DSL** | 固定的语法模式（`parallel` → `core_parallel` → `load` → `compute` → `store`），AI 容易学习和复用 |
| **显式语义** | 每个操作的含义明确，无隐藏副作用，AI 可准确理解代码意图 |
| **IR 可验证** | 生成的 MLIR IR 可供 AI 检查，验证生成代码的正确性 |
| **编译时反馈** | shape 不匹配、axis 错误等在编译时报错，AI 可快速迭代修正 |
| **性能可预估** | 通过 Cost Model 获取理论性能，AI 可据此指导调优方向 |
| **完整文档** | API 文档和示例代码为 AI 提供上下文参考 |

**为什么传统方式对 AI 不友好？**

```
传统 AGOPS 编程：
- 手写 Engine：逻辑分散在多处，AI 难以理解完整流程
- 隐式 Layout：数据变换依赖经验，AI 无法推断
- 运行时调度：行为不确定，AI 无法预测结果
- cfg 与控制流分离：缺乏统一视图，AI 容易生成不一致代码

NNRT-L 编程：
- 声明式 DSL：完整逻辑在一个函数中，AI 可理解全貌
- 显式 Layout：reshape/transpose/split 明确表达，AI 可追踪变换
- 编译时确定：行为可预测，AI 可验证正确性
- 统一 IR：控制流和计算统一表达，AI 生成的代码天然一致
```

**AI 编程工作流示例**：

```
1. 用户描述需求："实现一个 RMS Norm，输入 shape 是 [52, 4, 16, 256]"

2. AI 生成 NNRT-L 代码：
   - 遵循标准模式：parallel → core_parallel → load → compute → store
   - 使用显式操作：pow_reduce, reduce, muls_adds_rsqrt, mul_mul_op
   - 添加正确的同步：synchronize(sb=N, wb=M)

3. 用户运行 dump_ir() 验证：
   - AI 检查 IR 输出，确认 shape 变换正确
   - 发现问题时，AI 可根据 IR 反馈修正代码

4. 迭代优化：
   - AI 根据编译错误信息快速定位问题
   - 调整 axis、地址、同步参数
```

这种"声明式 DSL + 可验证 IR"的设计，**显著降低了 AI 的认知负荷**：

- **规则明确**：固定的语法模式和显式语义，AI 无需推测隐含逻辑
- **上下文集中**：完整算子逻辑在单一函数中，无需跨文件追踪
- **反馈即时**：编译错误和 IR 输出提供清晰的验证信号

使 AI 能够：
- **准确生成**：遵循明确的语法规则
- **自我验证**：通过 IR 检查生成代码的正确性
- **快速迭代**：根据编译反馈修正错误

---

## 文档导航

### 快速入门

| 文档 | 说明 |
|------|------|
| [01-getting-started.md](01-getting-started.md) | 环境搭建、5分钟上手、示例导览 |

### 核心概念

| 文档 | 说明 |
|------|------|
| [02-hardware-architecture.md](02-hardware-architecture.md) | DB500 硬件架构：Tile/Core、内存层次、NOC |
| [03-programming-model.md](03-programming-model.md) | 两级并行、View 系统、数据流、同步 |

### 语言参考

| 文档 | 说明 |
|------|------|
| [04-language-reference.md](04-language-reference.md) | 函数定义、类型系统、操作符完整参考 |
| [05-noc-operations.md](05-noc-operations.md) | NOC 通信操作详解 |

### 编译与代码生成

| 文档 | 说明 |
|------|------|
| [06-ir-structure.md](06-ir-structure.md) | IR 结构、类型系统、KL 方言 |
| [07-pass-reference.md](07-pass-reference.md) | Pass 基础设施、编译 Pipeline、变换 Pass 详解 |
| [08-code-generation.md](08-code-generation.md) | AGOPS/NumPy 后端、Stride 计算 |

### 开发指南

| 文档 | 说明 |
|------|------|
| [09-debugging-guide.md](09-debugging-guide.md) | 本地调试模式、IR 调试、错误排查 |
| [10-best-practices.md](10-best-practices.md) | 性能优化、编程模式、代码组织 |

### 高级功能

| 文档 | 说明 |
|------|------|
| [11-cost-model.md](11-cost-model.md) | Cost Model 设计：性能分析与瓶颈识别（规划中） |

### 附录

| 文档 | 说明 |
|------|------|
| [appendix/glossary.md](appendix/glossary.md) | 术语表 |
| [appendix/ir-nodes.md](appendix/ir-nodes.md) | IR 节点速查表 |
| [appendix/changelog.md](appendix/changelog.md) | 版本更新日志 |

---

## 快速链接

- **代码仓库**: http://10.10.224.50/agic_algorithm/DB500_OPS
- **示例代码**: `AGOPS/nnrt_l/examples/`
- **编程模型**: [03-programming-model.md](03-programming-model.md)
- **语言参考**: [04-language-reference.md](04-language-reference.md)
- **问题反馈**: 请联系开发团队
