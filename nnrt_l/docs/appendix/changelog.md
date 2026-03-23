# 版本更新日志

记录 NNRT-L 的版本更新历史。

---

## 文档版本

### v1.0.0 (2026-02)

**初始版本**

- 创建完整用户文档
- 包含快速入门、硬件架构、编程模型等 10 个章节
- 添加术语表、IR 节点速查表

---

## NNRT-L 版本

### v1.4 (2026-02-09)

**新增功能**

- 添加 `static_range` 编译期循环展开语义
- 添加三元表达式（`visit_IfExp`）编译期求值支持
- 支持 ping-pong 缓冲区等需要编译期地址选择的场景
- 将 SEMANTICS.md 内容整合进 docs 目录

### v1.3 (2026-01-05)

**API 变更**

- 删除 `make_global_view` API
- 明确 `if tid==0` 的时序语义
- 统一使用 `make_tensor_view` 引用本地 L2 数据

### v1.2 (2026-01-05)

**文档更新**

- 添加硬件架构介绍
- 添加编程模型概述

### v1.1 (2026-01-05)

**API 变更**

- 标准化 NOC 操作语义
- 删除复杂的集合操作（AllReduce 等）
- 保留基础 NOC 原语

### v1.0 (2026-01-05)

**初始版本**

- 添加 View 系统语义
- 添加 `make_tensor_view` / `make_global_view` 语义

---

## 代码库更新

### 2026-02-09

- feat(translator): add `static_range` for compile-time loop unrolling
- feat(translator): add `visit_IfExp` for compile-time ternary expression evaluation
- feat(types): add `static_range` class to type system

### 2026-02-02

- fix(codegen): unwrap ConstantValue in frontend for scalar inputs
- fix(codegen): move core_merge dst addr offset to backend
- fix(codegen): set DMA addr to 0 when using AddrGenerator
- fix(codegen): preserve dynamic expressions in For loop and AddrGenerator
- docs: update KERNEL_CODEGEN documentation and cleanup

---

## 计划更新

### 下一版本

- 添加更多示例代码
- 完善错误处理文档
- 添加性能调优指南
