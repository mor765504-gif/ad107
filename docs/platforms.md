# P1 · 桌面 AD107 社区证据对照

2026-12-18 核查。四份均为作者报告，每份按一个设备案例计。没有取得可审计的全量逐次日志，也未在 MSI 上独立复现。箭头表示该作者报告的原厂与实验条件，同一行内按其口径比较。矩阵数值为 TFLOPS，缺项不补猜。

| 原始报告 | 硬件、系统和软件 | 工作负载与测量 | 原厂 → 实验，限制与反例 |
|---|---|---|---|
| [技嘉，10-28 固定版本](https://github.com/RedMatterGG/Windows-Gpu-Unlock-4060-Experiment/tree/20a105fcd8d43de8389786cfabcf4f897614f6bb) | 2882，1458:410b，95.07.31.00.C2，B450、5700X3D，单独显，Windows 621.01 | FP16/BF16 输入与 FP32 累加、TF32 指令发射率。缺同口径 PyTorch 版本、矩阵规模和重复次数 | 报告约两倍，控制项接近。发射率不能换算成训练吞吐 |
| [耕升，Yclpaiva，12-11](https://github.com/Zagitta/gpu-unlock/discussions/238) | 2882，10b0:f315，95.07.36.00.4D，单卡 X11，Mint 22.1，580.173.02，Torch 2.14.1+cu130，115 W | 8192³ 稠密 GEMM，FP32 累加，预热 5 次，每种精度计时循环 6 秒，仅一轮。未锁频，无功耗或频率日志 | BF16 33.1→54.2，FP16 28.7→52.3，TF32 15.3→24.4。FP16 SDPA 31.8→48.5。faster-whisper large-v3 单段 62.5 s，4.6→4.8 s，无加速证据 |
| [Windows 10，#124，11-02](https://github.com/physicsdolphin/nv-uefi-unlocker/issues/124) | 2882，95.07.31.00.5F，单卡，MSI B760M 是主板，显卡子系统 7377:2100。Win10 22H2，610.74，Torch 2.14.1+cu130，115 W | 两种状态各测两轮，3×30 调用取中位数。4096 / 8192，FP32 累加。两状态 SM 时钟中位数 2535 / 2250 MHz | BF16 27.11→44.21 / 26.31→40.56，FP16 26.98→42.44 / 26.01→40.08。8192 的低精度 FP16 43.11→43.48，FP32 6.98→7.01 |
| [X99，#250，11-15](https://github.com/physicsdolphin/nv-uefi-unlocker/discussions/250) | 2882，Xeon E5-2696 v4，621.24。子系统、VBIOS、系统构建、显示拓扑和框架版本未确认 | FP16 8192²×50，未说明累加、输出类型、独立重复和统计方式 | 29.95→43.71，FP32 7.89→7.85。作者报告大模型推理无收益，显存容量或带宽解释未经独立剖析 |

### 跨平台测量链路

```mermaid
flowchart TD
    A[冻结模型、输入、精度和计时边界] --> B[PyTorch / CUDA / cuBLAS]
    B --> W[Windows 原生 NVIDIA 驱动]
    B --> L[Linux NVIDIA 内核模块]
    W --> W1[PowerShell CIM / Windows 事件日志 / 显示驱动模型]
    L --> L1[PCI 设备信息 / 内核日志 / X11 占用]
    W --> C[CUDA Events 与 PyTorch Profiler]
    L --> C
    W1 --> D[按时间对齐 NVML 遥测与实验日志]
    L1 --> D
    C --> D
```

记录 Windows 实际 driver_model.current，Linux 此字段不适用。比较时保留驱动版本、显示占用、功耗上限、时钟、温度、PCIe 负载状态和限频原因，缺测保留 N/A。用 [NVIDIA SMI](https://docs.nvidia.com/deploy/nvidia-smi/index.html) 的采样观察运行区间，不能把一次传感器读数指定给某个毫秒级内核。CUDA Event 测设备流间隔，训练 wall 还含主机工作与同步。

### 精度与外推

按 [PyTorch 2.8 CUDA 语义](https://docs.pytorch.org/docs/2.8/notes/cuda.html) 对齐请求。输入 / 计算策略 / 输出分别记录。纯 FP32 禁用 TF32，TF32 使用 FP32 存储输入和输出并允许内部 TF32。FP16 和 BF16 使用同类型输入输出，高精度路径关闭降精度归约，FP16 额外关闭全低精度累加。低精度 FP16 仅打开累加许可。开关记录表示许可，实际指令路径还需核对内核。FP64 参考使用已量化输入，避免混入初次量化误差。社区未列输出精度处一律未知。

- 耕升的 **54.2 TFLOPS** 与 #124 的 **54.2%** 分属不同量纲。MSI 的历史 **33.57 TFLOPS** 不能和任何外卡配成 A/B。四张卡同属 10de:2882，但未核到完全相同的 1462:5165 和 VBIOS 组合。
- Whisper 的 0.2 秒差值没有足够重复支持显著退化。作者对累加路径的解释缺内核级验证，无法推断 BF16 训练收益。X99 同样说明推理需单独测量。
- 当前最有用的外推仅是实验设计。用 FP32、低精度 FP16 作对照，另测训练真实形状和端到端步时。现有案例同时改变板卡、系统、驱动、计时和功耗条件，不能分离 OS 效应。
