# 为什么这张 RTX 4060 的两种 FP16 跑速不同

> 本文基于解锁试验前的原厂测量；解锁后的初步验证见 [unlock-verification.md](../experiments/linux/unlock-verification.md)。

2026-12-18。沿用 [Linux 原始测量](../experiments/linux/README.md)，未更改 GPU，未追加跑分。这里检验频率能解释多少差距。硬件内部实现、厂商决策和变更后的实机上限没有直接观测。

## 先看时间线

2019 年 1 月的 [Titan RTX 与 RTX 2080 Ti 实测](https://www.tomshardware.com/reviews/nvidia-titan-rtx-deep-learning-gaming-tensor%2C5971-3.html) 已记录 GeForce 的混合精度半速现象。2021 年 [NVIDIA 的 LHR 公告转载](https://www.cdrinfo.com/D7/content/nvidia-announces-further-step-getting-geforce-cards-hands-gamers) 针对以太坊哈希率。[以太坊在 2022 年 9 月转向权益证明](https://ethereum.org/roadmap/merge/)。这套时间顺序排除了“混合精度半速是 2021 年 LHR 引入”的解释。它不揭示 NVIDIA 内部的商业动机。

## 规格提供的参照

[NVIDIA Ada 白皮书](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf#page=30) 第 29–30 页列出 RTX 4090 的 128 个 SM、2.520 GHz 和稠密矩阵峰值。按 FP16 输入，FP32 累加 165.2 TFLOPS，FP16 累加 330.3 TFLOPS。用吞吐除以 SM 数和标称频率，约为每 SM 每周期 512 和 1024 FLOP。下文将它们作为同代架构的两个候选档位，不能把 4090 的规格直接当作 AD107 的保证值。

按同一白皮书第 30、37、40 页的表，取稠密 BF16 Tensor 峰值除以普通 FP32 峰值，RTX 4090 为 165.2/82.6≈2，L40 为 181/90.5≈2，L4 为 121/30.3≈4。不同表的产品、芯片和标注细节不同。单凭产品线名称无法预测这个比值，更不能据此证明所有数据中心型号都有同样的累加能力。

## 这张 MSI 卡的六组对照

样本为同一块板卡、8192 方阵、六种执行顺序。每个模式预热 8 次后连续 32 次。FP16 两个模式使用同一对输入。B 是 BF16，F 是 FP16 高精度累加，L 是 FP16 允许全低精度累加。按[桌面 4060 的 24 个 SM](https://hothardware.com/reviews/msi-geforce-rtx-4060-gaming-x-review) 计算。每块用 CUDA Event 总时间复算 TFLOPS，再以组末 SM 频率近似归一化。公式为 TFLOPS × 10⁶ ÷ (24 × MHz)，每次乘加计两次运算。

| 模式 | TFLOPS 中位数 | 每 SM 每周期 FLOP 估计中位数 | 估计最低至最高 |
|---|---:|---:|---:|
| B | 33.062 | 503 | 491–506 |
| F | 32.808 | 495 | 485–501 |
| L | 47.637 | 963 | 846–1033 |

六轮中 L 都比 F 快，且组末时钟都更低。逐轮 L/F 吞吐比中位数 1.453，按组末时钟归一后的比值中位数 1.957。B/F 吞吐比介于 1.005 和 1.012。两档模型与观测相符。组末频率不代表区间平均值，单组估计甚至超过 1024，说明无法由它精确测出指令吞吐。不同内核、调度和功率状态仍可能影响结果。低精度累加的抽样相对误差增加约 22.8 倍。

2026-12-17 23:46 UTC 通过 nvidia-smi 只读查询，595.112.07 驱动报告 clocks.max.sm 和 clocks.max.graphics 均为 3180 MHz，功率上限 115 W。这是驱动报告值，不代表持续频率。即使所有 SM 都以该频率达到 512 FLOP/周期，理论上也只有 39.076 TFLOPS。要以同一档位达到[另一块 4060 报告的 54.2 TFLOPS](https://github.com/Zagitta/gpu-unlock/discussions/238#discussioncomment-20327603)，理想频率需 4411 MHz。若该报告和运算计数可比，原档位下的常规频率变化不足以解释它。未据此预测本机在其他条件下能达到多少。

## 复算

在仓库根目录运行下列命令。只读本地留存的测量文件。脚本核对原始文件 SHA-256 与执行顺序，输出中的三元数组依次为最小值、中位数、最大值。不同组的比值先逐轮计算再取中位数。

```sh
python3 experiments/linux/precision.py <实验目录>/results/compare-20261217T232035Z/comparisons.json
```
