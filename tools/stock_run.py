"""Run isolated stock measurements with time-aligned nvidia-smi samples."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
MONITOR = ("timestamp,pstate,temperature.gpu,power.draw,power.limit,clocks.current.sm,"
           "clocks.current.memory,utilization.gpu,memory.used,pcie.link.gen.current,"
           "pcie.link.width.current,clocks_throttle_reasons.active")


def query(fields):
    return subprocess.check_output(["nvidia-smi", "--query-gpu=" + fields,
                                    "--format=csv,noheader,nounits"], text=True).strip()


def preflight():
    if platform.system() != "Windows" or int(platform.version().split(".")[-1]) < 22000:
        raise RuntimeError("requires native Windows 11")
    board = query("name,pci.device_id,pci.sub_device_id,vbios_version,driver_version")
    if len(board.splitlines()) != 1 or not all(v in board.upper() for v in
            ("RTX 4060", "288210DE", "51651462", "95.07.36.00.E3")):
        raise RuntimeError("unexpected inventory: " + board)
    for _ in range(3):
        busy = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                                        "--format=csv,noheader,nounits"], text=True).strip()
        if busy or int(query("utilization.gpu")) > 10:
            raise RuntimeError("check existing GPU work before running")
        time.sleep(1)
    return board


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    board = preflight()
    directory = args.directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    meta = dict(board=board, os=platform.platform(), python=platform.python_version(), runs=[])
    with (directory/"telemetry.csv").open("x") as log:
        proc = subprocess.Popen(["nvidia-smi", "--query-gpu="+MONITOR, "--format=csv",
                                 "-lms", "200"], stdout=log, stderr=subprocess.STDOUT)
        try:
            time.sleep(1)
            for name in ("benchmark", "paired"):
                if proc.poll() is not None:
                    raise RuntimeError("telemetry stopped")
                script = HERE / (name + ".py")
                output = directory / (name + ".json")
                rec = dict(script=script.name, sha256=hashlib.sha256(script.read_bytes()).hexdigest(),
                           start_ns=time.time_ns())
                meta["runs"].append(rec)
                rc = subprocess.call([sys.executable, "-B", str(script), "--output", str(output)])
                rec.update(exit_code=rc, end_ns=time.time_ns())
                if rc or proc.poll() is not None:
                    raise RuntimeError("check child process and telemetry logs")
                results = json.loads(output.read_text())["results"]
                if any(row["status"] != "measured" or row.get("sample_nonfinite") or
                       ("tflops" in row and len(row["timings_ms"]) < 7) for row in results):
                    raise RuntimeError("incomplete measurements, see JSON")
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=10)
            (directory/"conditions.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if len((directory/"telemetry.csv").read_bytes().splitlines()) < 3:
        raise RuntimeError("missing telemetry")


if __name__ == "__main__":
    main()
