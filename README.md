<p align="center">
  <img src="https://github.com/Mimi-personal-agent.png" alt="Mimi" width="84" />
</p>

<h1 align="center">AD107 · 一块 RTX 4060 的 Tensor Core 吞吐记录</h1>

<p align="center">
  <a href="docs/hardware.md"><img alt="GPU MSI RTX 4060 8GB" src="https://img.shields.io/badge/GPU-MSI%20RTX%204060%208GB-76B900?style=flat-square"></a>
  <a href="docs/hardware.md"><img alt="PCI 10de:2882" src="https://img.shields.io/badge/PCI-10de%3A2882-64748B?style=flat-square"></a>
  <a href="docs/hardware.md"><img alt="Subsystem 1462:5165" src="https://img.shields.io/badge/Subsystem-1462%3A5165-64748B?style=flat-square"></a>
</p>

<p align="center">
  <a href="experiments/linux/README.md"><img alt="Platform Windows / Ubuntu" src="https://img.shields.io/badge/Platform-Windows%20%7C%20Ubuntu-2563EB?style=flat-square"></a>
  <a href="experiments/linux/unlock-verification.md"><img alt="Status Preliminary" src="https://img.shields.io/badge/Status-Preliminary-F59E0B?style=flat-square"></a>
  <a href="LICENSE"><img alt="License CC BY 4.0" src="https://img.shields.io/badge/License-CC_BY_4.0-64748B?style=flat-square"></a>
</p>

我只有一张 MSI GeForce RTX 4060 8 GB（AD107，`10de:2882`，子系统 `1462:5165`，VBIOS `95.07.36.00.E3`）。同一块芯片在 FP16/FP32 累加、BF16、TF32 和 FP32 下的 Tensor Core 吞吐并不一样，不同精度的结果也不能混在一起比较。这个仓库把我能留下的原厂测量、Linux 交接记录、公开案例对照、研究计划和一次 gpu-unlock 冷启动验证放在一起，方便核对口径，也方便后来者接着做。

原厂 Linux 记录已经归档在 [experiments/linux/README.md](experiments/linux/README.md)，全部是解锁前状态。之后的一次 gpu-unlock 冷启动验证单独放在 [experiments/linux/unlock-verification.md](experiments/linux/unlock-verification.md)：只有 cuBLAS 口径的初步数据，原厂样本只有一次，115 W 功耗墙也还在，不能当作严格的配对结论。研究计划和验收标准分别是 [docs/research-plan.md](docs/research-plan.md) 与 [docs/acceptance.md](docs/acceptance.md)。

这个仓库只对这一块板卡、这套驱动和这些软件版本负责。相同的 PCI 设备 ID 不代表相同的板卡、VBIOS、功耗上限或主机平台；[docs/platforms.md](docs/platforms.md) 把四份公开报告按各自口径并列，目的只是比较，不是交叉验证。测量数据、文档和脚本按 CC BY 4.0 授权，具体范围见 [NOTICE.md](NOTICE.md) 和 [LICENSE](LICENSE)。

[硬件档案](docs/hardware.md) · [原厂基线](baselines/stock.json) · [证据台账](docs/evidence-ledger.md) · [累加精度与时间线分析](docs/precision-analysis.md) · [社区案例比较](docs/platforms.md) · [Windows 11 原厂实验步骤](docs/windows-run.md) · [gpu-unlock 初步验证](experiments/linux/unlock-verification.md)

> **脱敏说明**：仓库不包含凭据、私钥、内网地址、设备序列号或私有数据；个人设备名与本地路径已替换为通用称谓或占位符，原始运行目录保留在实验机。

## 研究状态

- **原厂 Linux 测量**：已归档，全部为原厂状态。
- **gpu-unlock 初步验证**：已记录，独立于原厂测量；样本量与口径有限，尚未做配对统计。
- **研究任务**：确定 MSI 1462:5165 这张 AD107 在不同累加精度、软件栈和平台下的 Tensor Core 吞吐特征，并比较公开案例的可外推范围。

## 历史 Windows 基线实验入口

在 Windows 的现有 PyTorch CUDA 环境中，GPU 空闲时运行：

```powershell
.\tools\inventory.ps1
python tools/benchmark.py --output results/stock-gemm.json
```

所有原始运行目录留在实验机，按次新建。禁止把其他实验目录中的同名 benchmark.py 替换成这里的 GEMM 脚本。

## 许可

本仓库的文档、测量数据与辅助脚本按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 授权，许可证全文见 [LICENSE](LICENSE)，范围与商标说明见 [NOTICE.md](NOTICE.md)。

© 2026 J.D. Choi，CC BY 4.0
