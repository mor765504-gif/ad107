"""Supplement stock GEMM with alternating FP16 policies and D2D traffic."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import time


def order(i):
    modes = ("fp16", "fp16_lowacc")
    return modes if i % 2 == 0 else modes[::-1]


def stats(times):
    if not times or not all(math.isfinite(t) and t > 0 for t in times):
        raise ValueError("invalid elapsed time")
    mid = statistics.median(times)
    return dict(timings_ms=times, median_ms=mid,
                mad_ms=statistics.median(abs(t-mid) for t in times))


def elapsed(torch, op):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    op()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)


def pair(torch, shape, args):
    m, k, n = shape
    mm = torch.backends.cuda.matmul
    if not all(hasattr(mm, key) for key in
               ("allow_fp16_accumulation", "allow_fp16_reduced_precision_reduction")):
        return dict(status="unsupported", reason="missing FP16 policy flags")
    mm.allow_tf32 = False
    mm.allow_fp16_reduced_precision_reduction = False
    g = torch.Generator(device="cuda").manual_seed(args.seed)
    def operand(dims):
        return torch.randn(dims, device="cuda", generator=g, dtype=torch.float32).half()
    a, b = operand((m, k)), operand((k, n))
    outs = {mode: torch.empty((m, n), device="cuda", dtype=a.dtype) for mode in order(0)}
    timings = {mode: [] for mode in outs}
    for i in range(-args.warmup, args.repeats):
        for mode in order(i):
            low = mode == "fp16_lowacc"
            mm.allow_fp16_accumulation = low
            if mm.allow_fp16_accumulation != low or mm.allow_fp16_reduced_precision_reduction:
                return dict(status="unsupported", reason="policy readback mismatch")
            dt = elapsed(torch, lambda: torch.mm(a, b, out=outs[mode]))
            if i >= 0:
                timings[mode].append(dt)
    mm.allow_fp16_accumulation = False
    ref = a[:8].double() @ b.double()
    metrics = {}
    for mode, output in outs.items():
        s = stats(timings[mode])
        err = output[:8].double() - ref
        count = int((~torch.isfinite(output)).sum().item())
        s.update(tflops=2*m*k*n/(s["median_ms"]*1e9), nonfinite=count,
                 max_abs_error=None if count else err.abs().max().item(),
                 relative_l2_error=None if count else (err.norm()/ref.norm().clamp_min(1e-30)).item())
        metrics[mode] = s
    ratios = [x/y for x,y in zip(timings["fp16"], timings["fp16_lowacc"])]
    return dict(status="failed" if any(v["nonfinite"] for v in metrics.values()) else "measured",
                modes=metrics, sample_rows=len(ref), paired_ratios=ratios,
                median_ratio=statistics.median(ratios))


def bandwidth(torch, args):
    size = 256 * 2**20
    src = torch.full((size,), 71, dtype=torch.uint8, device="cuda")
    dst = torch.empty_like(src)
    for _ in range(args.warmup):
        dst.copy_(src)
    torch.cuda.synchronize()
    s = stats([elapsed(torch, lambda: dst.copy_(src)) for _ in range(args.repeats)])
    payload = size / (s["median_ms"] * 1e6)
    return dict(status="measured" if torch.equal(src, dst) else "failed",
                bytes=size, payload_GB_s=payload, read_write_GB_s=2*payload, **s)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--shape", nargs=3, type=int, action="append", metavar=("M","K","N"))
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--repeats", type=int, default=14)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    shapes = args.shape or [[4096]*3, [8192]*3]
    if args.warmup < 1 or args.repeats < 8 or args.repeats % 2 or min(map(min, shapes)) < 1:
        p.error("use positive dimensions and warmup, even repeats >= 8")
    import torch
    if not torch.cuda.is_available():
        p.error("CUDA unavailable")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = dict(script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                  warmup=args.warmup, seed=args.seed, repeats=args.repeats,
                  first_mode=[order(i)[0] for i in range(args.repeats)], results=[])
    with args.output.open("x", encoding="utf-8") as f:
        for shape in [*shapes, None]:
            item = dict(shape_mkn=shape, start_ns=time.time_ns())
            try:
                item.update(pair(torch, shape, args) if shape else bandwidth(torch, args))
            except (RuntimeError, AttributeError, ValueError) as exc:
                item.update(status="failed", error=str(exc))
            item["end_ns"] = time.time_ns()
            result["results"].append(item)
        json.dump(result, f, indent=2, allow_nan=False)
    if any(x["status"] != "measured" for x in result["results"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
