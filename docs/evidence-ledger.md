# AD107 证据台账 · 2026-12-18

原始 [硬件表](hardware.md) 和 [历史数字](../baselines/stock.json) 保持原样。查看原帖、原始日志和本次复跑是不同来源的证据。Linux 原厂测量见 [experiments/linux/README.md](../experiments/linux/README.md)，解锁后的初步验证见 [unlock-verification.md](../experiments/linux/unlock-verification.md)。

## P0 · MSI 基线

| 记录 | 来源与范围 | 核对结果 |
|---|---|---|
| 设备档案 | 2026-12-18 采集记录，Windows 11 Pro 原生，MSI AD107 8 GiB，10de:2882 / 1462:5165，95.07.36.00.E3，115 W，单卡显示，B550M AORUS PRO-P FC，Ryzen 5 3600 | 待重采。实际负载下 PCIe、ReBAR、显存厂商、PCB 修订和零售 SKU 不能从这些 ID 推定 |
| GEMM | 历史记录，591.86，PyTorch 2.8.0 / CUDA 12.8，每项 7 次的中位数 | 缺七个原始时间、脚本散列、输入及功耗时间线。245.88 GB/s 缺读写计数约定 |

| 方阵 | FP32 | TF32 | FP16 高精度累加 | BF16 | FP16 低精度累加 | 低/高 |
|---|---:|---:|---:|---:|---:|---:|
| 4096 | 8.06 | 16.06 | 31.95 | 32.31 | 52.12 | 1.631× |
| 8192 | 7.87 | 16.19 | 33.31 | 33.57 | 49.17 | 1.476× |

表中吞吐量单位为 TFLOPS。两种规模下比值不同，只有中位数，不能判断稳定性和因果，也不能把换累加精度视作等精度加速。
