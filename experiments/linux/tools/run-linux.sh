#!/bin/bash
set -euo pipefail
cd "$HOME/ad107"
export PATH=/usr/local/cuda-12.8/bin:$PATH
run=results/linux-$(date -u +%Y%m%dT%H%M%SZ)
mkdir "$run"
echo "$run"
exec > >(tee "$run/run.log") 2>&1
date -u -Is
. .venv/bin/activate
nvidia-smi --query-gpu=name,driver_version,vbios_version,pci.device_id,pci.sub_device_id,memory.total,power.limit,temperature.gpu,utilization.gpu,memory.used,display_active,pcie.link.gen.current,pcie.link.width.current --format=csv >"$run/inventory.csv"
cat "$run/inventory.csv"
nvidia-smi -q -d PERFORMANCE,POWER,TEMPERATURE,CLOCK > "$run/before.txt"
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader > "$run/apps.txt"
test ! -s "$run/apps.txt" || { echo 'GPU already in use';exit 2; }
for try in {1..15}; do
    busy=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits)
    echo "precheck $busy%"
    if [ "$busy" -lt 5 ]; then break; fi
    sleep 2
done
test "$busy" -lt 5 || exit 3
uname -srvm
sha256sum tools/{benchmark,paired}.py
nvcc --version
python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name(),torch.cuda.get_device_capability()); x=torch.arange(64,device="cuda");assert x.square().sum().item()==85344'
nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,clocks.sm,clocks.mem,utilization.gpu,memory.used,pstate,clocks_event_reasons.active --format=csv -lms 100 >"$run/telemetry.csv" 2>"$run/telemetry.err" &
mon=$!
trap 'kill "$mon" 2>/dev/null || true' EXIT
sleep 0.5
if ! kill -0 "$mon" 2>/dev/null; then
   nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,clocks.sm,clocks.mem,utilization.gpu,memory.used,pstate --format=csv -lms 100 >"$run/telemetry.csv" &
   mon=$!
fi
python tools/benchmark.py --output "$run/stock.json"
python tools/paired.py "$run/paired.json"
nvidia-smi -q -d PERFORMANCE,POWER,TEMPERATURE,CLOCK > "$run/after.txt"
python - "$run" <<'PY'
from pathlib import Path
import sys,json,statistics as st,math,csv
d=Path(sys.argv[1]); a=json.loads((d/'stock.json').read_text()); b=json.loads((d/'paired.json').read_text())
assert len(a['results'])==10
for r in a['results']:
    print(r['n'],r['mode'],r['status'],r.get('tflops'),r.get('relative_l2_error'),r.get('sample_nonfinite'),r.get('error',''))
    if r['status']=='measured':
        assert len(r['timings_ms'])==7 and all(t>0 for t in r['timings_ms']) and r['sample_nonfinite']==0
        assert math.isclose(r['tflops'],2*r['n']**3/(st.median(r['timings_ms'])*1e9))
for p in b['pairs']:
    assert len(p['paired_ratios'])==8
    for r in p['results']:
        assert r['all_nonfinite']==0 and len(r['ms'])==8
assert b['copy']['matched'] and len(b['copy']['ms'])==15
print('Checks complete. Unmeasured modes:',[r['mode'] for r in a['results'] if r['status']!='measured'])
PY
echo TEST_FINISHED
