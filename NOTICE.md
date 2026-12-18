# 许可与使用范围

AD107 Research Lab 是围绕一块 MSI GeForce RTX 4060 8 GB（AD107）展开的 Tensor Core 吞吐研究记录，面向复核与继续实验公开。

## 文档、测量数据与脚本按 CC BY 4.0 授权

本仓库的 `README.md`、`docs/`、`experiments/`、`baselines/`、`tools/`、`tests/`、`AGENTS.md` 及本文件按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 授权，许可证全文见 [`LICENSE`](LICENSE)。

你可以复制、翻译、改编、再分发，包括商业用途。条件是按 CC BY 4.0 署名：

    © 2026 J.D. Choi，CC BY 4.0

`tools/` 与 `experiments/` 下的辅助脚本、基准和测量数据同按 CC BY 4.0 提供。它们用于测量、审计和复现，不是 NVIDIA 驱动或 gpu-unlock 的产品实现。

## 不随本许可授权的部分

- 「MSI」「GeForce」「RTX」「NVIDIA」「AD107」等名称与标识：商标保留，未经权利人许可不得用于衍生作品，也不得暗示官方认可或符合性认证
- 引用的 NVIDIA 固件、驱动、CUDA、PyTorch 与 gpu-unlock 项目：其著作权与许可归各自权利人所有
- 第三方社区报告与链接：按各自项目、帖子或作者的许可与引用规则使用

## 测量范围与符合性

本仓库记录的是特定板卡、特定驱动和特定软件栈下的测量，不构成对任何其他 AD107 板卡、驱动版本或工作负载的性能保证。原厂与解锁后数据、cuBLAS 与 PyTorch 口径的差异见各文档说明。gpu-unlock 是独立第三方项目，本仓库与 NVIDIA 没有关联，也不代表 NVIDIA 认可。

## 贡献

提交 Pull Request 即表示你确认有权提交该内容，并同意其按 CC BY 4.0 发布。
