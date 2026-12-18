# AD107 Research Lab

**MSI GeForce RTX 4060 8 GB · AD107 · Tensor Core 吞吐研究**

![GPU](https://img.shields.io/badge/GPU-MSI%20RTX%204060%208GB-76b900?logo=nvidia&logoColor=white)
![PCI](https://img.shields.io/badge/PCI-10de%3A2882-lightgrey)
![Subsystem](https://img.shields.io/badge/Subsystem-1462%3A5165-lightgrey)
![VBIOS](https://img.shields.io/badge/VBIOS-95.07.36.00.E3-lightgrey)
![Status](https://img.shields.io/badge/status-preliminary-yellow)

本仓库记录一块 MSI GeForce RTX 4060 8 GB（AD107）在 Windows 11 与 Ubuntu 下的 Tensor Core 吞吐、公开案例对照，以及一次 gpu-unlock 冷启动初步验证。

> **脱敏说明**：仓库不包含凭据、私钥、内网地址、设备序列号或私有数据；个人设备名与本地路径已替换为通用称谓或占位符，原始运行目录保留在实验机。

## 研究状态

- **原厂 Linux 测量**：[已归档](experiments/linux/README.md)，全部为原厂状态。
- **gpu-unlock 初步验证**：[已记录](experiments/linux/unlock-verification.md)，独立于原厂测量；样本量与口径有限，尚未做配对统计。
- **研究计划与验收**：[研究工作计划](docs/research-plan.md)、[验收标准](docs/acceptance.md)。
- **研究任务**：确定 MSI 1462:5165 这张 AD107 在不同累加精度、软件栈和平台下的 Tensor Core 吞吐特征，并比较公开案例的可外推范围。

## 快速入口

| 内容 | 文件 |
|---|---|
| 硬件档案 | [docs/hardware.md](docs/hardware.md) |
| 原厂历史基线 | [baselines/stock.json](baselines/stock.json) |
| 证据台账 | [docs/evidence-ledger.md](docs/evidence-ledger.md) |
| Linux 原厂测量 | [experiments/linux/README.md](experiments/linux/README.md) |
| gpu-unlock 初步验证 | [experiments/linux/unlock-verification.md](experiments/linux/unlock-verification.md) |
| 累加精度与时间线分析 | [docs/precision-analysis.md](docs/precision-analysis.md) |
| 社区案例比较 | [docs/platforms.md](docs/platforms.md) |
| Windows 11 原厂实验步骤 | [docs/windows-run.md](docs/windows-run.md) |
| Agent 执行规范 | [AGENTS.md](AGENTS.md) |

## 历史 Windows 基线实验入口

在 Windows 的现有 PyTorch CUDA 环境中，GPU 空闲时运行：

```powershell
.\tools\inventory.ps1
python tools/benchmark.py --output results/stock-gemm.json
```

所有原始运行目录留在实验机，按次新建。禁止把其他实验目录中的同名 benchmark.py 替换成这里的 GEMM 脚本。
