"""Summarize existing Linux measurements only. No CUDA calls, no third-party imports."""
import itertools
import json
import math
from pathlib import Path
import re
from statistics import median

ROOT = Path("results")


def require(condition, label):
    if not condition:
        raise ValueError(label)


def read(directory, file):
    return json.loads((ROOT / directory / file).read_bytes())


def series(values):
    return [round(x, 7) for x in (min(values), median(values), max(values))]


def duration(times, count):
    require(len(times) == count and all(math.isfinite(x) and x > 0 for x in times),
            "invalid sample count or duration")
    return median(times)


def rate(n, ms, count=1):
    return 2 * n**3 * count / ms / 1e9


def check_rate(row, value):
    require(math.isclose(value, row["tflops"], rel_tol=1e-8), "throughput mismatch")
    require(row.get("nonfinite", row.get("sample_nonfinite")) == 0, "nonfinite output")


def counter(directory, name):
    def value(file):
        s = (ROOT / directory / file).read_text()
        return int(re.search(r"^\s*" + re.escape(name) + r"\s*:\s*(\d+) us", s, re.M)[1])
    delta = value("after.txt") - value("before.txt")
    require(delta >= 0, "counter reset")
    return delta / 1e6


def main():
    short_runs = ["linux-20261217T230735Z", "linux-20261217T230817Z", "linux-20261217T230832Z"]
    stock, pairs, copies = {}, {}, []
    for d in short_runs:
        rows = read(d, "stock.json")["results"]
        modes = {"fp32", "tf32", "fp16", "bf16", "fp16_lowacc"}
        require(len(rows) == 10 and {(x["n"], x["mode"]) for x in rows}
                == set(itertools.product([4096, 8192], modes)), "missing mode")
        for r in rows:
            require(r["status"] == "measured", "incomplete stock run")
            check_rate(r, rate(r["n"], duration(r["timings_ms"], 7)))
            stock.setdefault(str(r["n"]) + "_" + r["mode"], []).append(r["tflops"])
        data = read(d, "paired.json")
        require(sorted(x["n"] for x in data["pairs"]) == [2048, 4096, 8192], "paired sizes")
        for p in data["pairs"]:
            require(p["order"] == [[0, 1], [1, 0]] * 4, "alternation")
            a, b = p["results"]
            require(a["mode"] == "fp16_fp32_acc" and b["mode"] == "fp16_fp16_acc", "policies")
            require(a["all_nonfinite"] == b["all_nonfinite"] == 0, "paired nonfinite")
            ratio = duration(a["ms"], 8) / duration(b["ms"], 8)
            require(math.isclose(ratio, p["ratio_of_medians"]), "pair ratio")
            pairs.setdefault(p["n"], []).append(ratio)
        c = data["copy"]
        require(c["matched"], "D2D mismatch")
        copies.append(2 * c["bytes_each"] / duration(c["ms"], 15) / 1e6)

    blocks = read("blocks-20261217T231008Z", "blocks.json")["blocks"]
    require(len(blocks) == 8, "block count")
    for r in blocks:
        check_rate(r, rate(8192, duration(r["times"], 32)))
    d = "compare-20261217T232035Z"
    runs = read(d, "comparisons.json")["runs"]
    labels = {"BF16": "B", "FP16+FP32": "F", "FP16+FP16": "L"}
    require(len(runs) == 18, "comparison count")
    orders = []
    for i in range(0, 18, 3):
        order = "".join(labels[r["mode"]] for r in runs[i:i+3])
        require(all(r["order"] == order for r in runs[i:i+3]), "order")
        orders.append(order)
    require(set(orders) == {"".join(p) for p in itertools.permutations("BFL")}, "permutations")
    for r in runs:
        duration(r["ms"], 32)
        require(math.isclose(sum(r["ms"]), r["total_ms"], rel_tol=1e-5), "total time")
        check_rate(r, rate(8192, r["total_ms"], 32))
    comparison = {}
    for mode in labels:
        group = [r for r in runs if r["mode"] == mode]
        comparison[mode] = {k: series([r[k] for r in group])
                            for k in ["tflops", "clock_mhz", "temp", "rel_l2", "max_abs"]}

    six_dir = "six-20261217T232251Z"
    six = read(six_dir, "six.json")
    require([(r["run"], r["mode"]) for r in six] ==
            list(itertools.product(range(1, 4), ["bf16", "fp16", "tf32"])), "six order")
    for r in six:
        ends = r["batch_ends_s"]
        require(r["iters"] == 10 * len(ends) and r["n"] == 8192 and r["warmup"] == 5
                and all(a < b for a, b in zip([0] + ends, ends))
                and ends[-1] == r["seconds"] >= 6, "six duration")
        check_rate(r, rate(8192, r["seconds"] * 1000, r["iters"]))
    counters = {folder: {k: counter(folder, k) for k in
                ["SW Power Capping", "SW Thermal Slowdown", "HW Thermal Slowdown"]}
                for folder in [d, six_dir]}
    print(json.dumps(dict(stock={k: series(v) for k, v in stock.items()},
                          paired={k: series(v) for k, v in pairs.items()},
                          d2d_read_write_gbs=series(copies), permutations=comparison,
                          six={m: series([r["tflops"] for r in six if r["mode"] == m])
                               for m in ["bf16", "fp16", "tf32"]},
                          six_temperatures=series([r["end_temp"] for r in six]),
                          power_cap_bit_samples=sum(bool(int(r["reasons"], 16) & 4) for r in runs),
                          counter_delta_seconds=counters), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
