# Windows 11 原厂实验

## P2 · 先核实目标与空闲状态

从单独的 AD107 工作目录运行。使用已安装的解释器，不修改环境。先检查现有进程、库存与版本。遇到其他基准或占用时等待，保留原进程。

```powershell
$py = 'C:\path\to\python.exe'
& .\tools\inventory.ps1 | Format-List *
nvidia-smi
& $py -B -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())"
& $py -B .\tools\stock_run.py .\results\stock-01
```

stock_run.py 核对 Windows 构建、单卡型号、PCI、VBIOS，三次检查计算进程和利用率。10% 是保守的启动检查，不能保证运行中无竞争。原始 benchmark.py 依次测五个请求模式，默认 4096 和 8192，5 次预热，7 次独立 CUDA 事件间隔，报告中位数和首 8 行 FP64 对照。原脚本保留不变。若状态失败或不支持，保留目录，检查版本与原因。

paired.py 另起进程，每个形状固定同一对 FP16 张量，两个输出独立，交替 AB 与 BA，预热每模式 5 次，各测 14 次。保留逐对高精度耗时 / 低精度耗时、中位数和绝对中位差 (MAD)。只在计时后对最终输出整体查非有限值并取前 8 行对照 FP64。D2D 固定 256 MiB，分别报告单向载荷和读加写的十进制 GB/s。原始形状可用重复的 `--shape M K N` 参数替换，须来自目标机记录。不要把低精度开关用于精度要求高的验收。

conditions.json 记录脚本散列、开始和结束时间及退出码，telemetry.csv 以约 200 ms 周期采集设备状态。检查区间内的缺测、频率变化与限频位。短内核不独立分配功耗。保留异常输出和失败记录。脚本退出后其 PyTorch 开关不传播到其他进程。
