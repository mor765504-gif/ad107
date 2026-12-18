"""Stock CUDA GEMM benchmark; isolated process, no system modifications."""
import argparse
import json
import math
import statistics
from pathlib import Path
import torch


def run(n, mode, repeats, warmup, seed):
    dtype = {"fp32": torch.float32, "tf32": torch.float32,
             "bf16": torch.bfloat16, "fp16": torch.float16,
             "fp16_lowacc": torch.float16}[mode]
    mm = torch.backends.cuda.matmul
    mm.allow_tf32 = mode == "tf32"
    torch.set_float32_matmul_precision("high" if mode == "tf32" else "highest")
    if hasattr(mm, "allow_fp16_reduced_precision_reduction"):
        mm.allow_fp16_reduced_precision_reduction = False
    if hasattr(mm, "allow_bf16_reduced_precision_reduction"):
        mm.allow_bf16_reduced_precision_reduction = False
    if hasattr(mm, "allow_fp16_accumulation"):
        mm.allow_fp16_accumulation = mode == "fp16_lowacc"
    elif mode == "fp16_lowacc":
        return {"status": "unsupported", "reason": "FP16 accumulation toggle unavailable"}
    g = torch.Generator(device="cuda").manual_seed(seed)
    a = torch.randn((n,n), device="cuda", generator=g, dtype=torch.float32).to(dtype)
    b = torch.randn((n,n), device="cuda", generator=g, dtype=torch.float32).to(dtype)
    out = torch.empty((n,n), device="cuda", dtype=dtype)
    for _ in range(warmup):
        torch.mm(a,b,out=out)
    torch.cuda.synchronize()
    timings = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        torch.mm(a,b,out=out)
        end.record()
        end.synchronize()
        timings.append(start.elapsed_time(end))
    # Sample rows against FP64 reference using the exact quantized inputs.
    rows = min(8,n)
    ref = a[:rows].double() @ b.double()
    actual = out[:rows].double()
    err = actual - ref
    median = statistics.median(timings)
    return {"status":"measured", "timings_ms":timings, "median_ms":median,
            "tflops":2*n**3/(median*1e9), "sample_rows":rows,
            "max_abs_error":err.abs().max().item(),
            "relative_l2_error":(err.norm()/ref.norm().clamp_min(1e-30)).item(),
            "sample_nonfinite":int((~torch.isfinite(actual)).sum().item())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sizes", nargs="+", type=int, default=[4096,8192])
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path, default=Path("results/stock-gemm.json"))
    args = p.parse_args()
    if min(args.sizes) <= 0 or args.repeats < 1 or args.warmup < 1:
        p.error("sizes, repeats and warmup must be positive")
    if not torch.cuda.is_available():
        p.error("CUDA unavailable")
    result = {"gpu":torch.cuda.get_device_name(), "torch":torch.__version__,
              "cuda":torch.version.cuda, "seed":args.seed,
              "repeats":args.repeats, "warmup":args.warmup, "results":[]}
    for n in args.sizes:
        for mode in ("fp32","tf32","bf16","fp16","fp16_lowacc"):
            try:
                item = run(n,mode,args.repeats,args.warmup,args.seed)
            except (RuntimeError, AttributeError) as exc:
                item = {"status":"failed","error":str(exc)}
            for k,v in list(item.items()):
                if isinstance(v,float) and not math.isfinite(v):
                    item[k] = None
            result["results"].append({"n":n,"mode":mode,**item})
            torch.cuda.empty_cache()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
