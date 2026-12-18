# MSI RTX 4060 · gpu-unlock 初步验证

2026-12-18。本页记录在 1462:5165 这块 MSI AD107 上的一次 gpu-unlock 冷启动试验。它独立于 [Linux 原厂测量](README.md)；下表仅为 cuBLAS 口径的初步结果，未做 [验收协议](../../docs/acceptance.md) 要求的配对统计。

## 环境与对象

Ubuntu 24.04.5 LTS，内核 6.8.0-139-generic，NVIDIA 595.112.07 open kernel module，CUDA 12.8（nvcc 12.8.93），gpu-unlock 2.0.0（上游 Zagitta/gpu-unlock，commit `7eb51bc`）。设备 10DE:2882，子系统 1462:5165，VBIOS 95.07.36.00.E3，默认功耗上限 115 W，最大 121 W。

## 操作与直接观测

- 通过 DKMS 安装 gpu_unlock 2.0.0，固件由固定的 NVIDIA 610.43.03 输入生成；内核命令行加入 `gpu_unlock.targets=0000:05:00.0`；模块与固件放入 initramfs。
- 执行完整断电后的冷启动。journal 记录 `stage=claim`、`layout`、`dma`、`gfw`、`fwsec`、`publish`，四次写入 readback 均 `ret=0`；`stage=host` 读到 ss0=`0x88888888`、ss1=`0x8`；`stage=flr` 后 ss0/ss1 保持，post_wpr2=`0x1ffffe00:0x0`；`stage=handoff ret=0`；最终 `gpu_unlock: unlocked`。
- 之后未修改的 595.112.07 驱动绑定设备；本次启动及基准期间未见 Xid。
- 测试后已移除临时 sudo 配置。gpu_unlock 保持启用；功耗上限 121 W 仅为本次运行时的 nvidia-smi 设置，未验证跨重启保留。

```text
stage=host ss0=0x88888888 ss1=0x8
stage=flr post_wpr2=0x1ffffe00:0x0 ss0=0x88888888 ss1=0x8
stage=handoff ret=0 state=4 retained=0 pages=0/20606 cleanup=0
gpu_unlock: unlocked
```

## cuBLAS GEMM 口径

使用 [gemm_bench.cu](gemm_bench.cu)：N=8192，每种模式预热 3 次后连续 8 次，CUDA Event 计时，吞吐按 2N³ / 耗时换算；输入为固定填充值，未做数值正确性核对。模式分别为 fp16/fp16 累加（CUBLAS_COMPUTE_16F）、bf16/fp32 累加、fp16/fp32 累加、tf32 和 fp32。该口径不同于本仓库 tools/benchmark.py 的 PyTorch 测量。

原厂为解锁前、同一 115 W 上限下的一次运行。解锁后先在同一 115 W 上限下测两轮，再用 `nvidia-smi -pl 121` 将上限设置到卡允许的 121 W 后测三轮。原厂样本只有一次，解锁后各轮之间也存在波动；下表给均值与最小–最大，不是稳定性能或统计显著性结论。

| 模式（8192³，TFLOPS） | 原厂 115 W（1 次） | 解锁 115 W（2 次） | 解锁 121 W（3 次） |
|---|---:|---:|---:|
| fp16 / fp16 累加 | 49.96 | 47.63（45.72–49.54） | 54.03（52.48–55.42） |
| bf16 / fp32 累加 | 31.99 | 44.06（42.25–45.86） | 45.52（43.44–47.50） |
| fp16 / fp32 累加 | 31.67 | 45.61（45.19–46.02） | 44.83（42.11–46.42） |
| tf32 / fp32 累加 | 16.52 | 25.92（25.06–26.78） | 27.42（27.20–27.56） |
| fp32 / fp32 累加 | 8.61 | 8.47（8.36–8.57） | 8.98（8.95–9.00） |

解锁后 nvidia-smi 的 SW Power Capping 计数在跑分期间继续增加，功率上限为 115 W（最大 121 W）。大 GEMM 受该功耗限制，增益低于项目文档中寄存器驻留 mma 发射率的约 2×；fp16 低精度累加与 fp32 对照在此口径下没有方向一致的变化。

## 限制与未解决问题

- 原厂样本 n=1，未做交错配对；两种功率状态之间没有逐轮重启。
- 未记录每个内核的实际功耗、时钟时间线和 cuBLAS 内核选择；121 W 设置未做跨重启验证。
- 零售 SKU 仍未确认，见 [hardware.md](../../docs/hardware.md)。
- 本页仅作初步证据，不替代 docs/acceptance.md 的配对协议；未验证任何模型端到端吞吐。
