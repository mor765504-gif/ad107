"""Normalize the existing AD107 results using end-of-block clock samples."""
import hashlib
import itertools
import json
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
RECORD = 'results/compare-20261217T232035Z/comparisons.json'
SMS = 24
REPORTED_MAX_MHZ = 3180
MODES = {'BF16': 'B', 'FP16+FP32': 'F', 'FP16+FP16': 'L'}


def describe(values):
    return [round(x, 4) for x in (min(values), statistics.median(values), max(values))]


def measure(path):
    data = path.read_bytes()
    expected = next(line.split()[0] for line in (HERE / 'record.sha256').read_text().splitlines()
                    if line.split()[1] == RECORD)
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError('requires the original 8192 six-order record')
    doc = json.loads(data)
    groups = {}
    for row in doc['runs']:
        mode = MODES[row['mode']]
        group = groups.setdefault(row['round'], {})
        if mode in group or row['nonfinite'] or row['clock_mhz'] <= 0:
            raise ValueError('duplicate or invalid measurement')
        rate = 2 * doc['n']**3 * doc['iterations'] / row['total_ms'] / 1e9
        proxy = rate * 1e6 / (SMS * row['clock_mhz'])
        group[mode] = (rate, proxy, row["clock_mhz"])
    if sorted(tuple(g) for g in groups.values()) != sorted(itertools.permutations('BFL')):
        raise ValueError('need each ordering once')
    pairs = list(groups.values())
    return {
        "FLOP_per_SM_cycle_proxy": {
            k: describe([g[k][1] for g in pairs]) for k in 'BFL'
        },
        "L_over_F_TFLOPS": describe([g['L'][0] / g['F'][0] for g in pairs]),
        "L_over_F_proxy": describe([g['L'][1] / g['F'][1] for g in pairs]),
        "B_over_F_TFLOPS": describe([g['B'][0] / g['F'][0] for g in pairs]),
        "L_higher_rate_lower_end_clock_count": sum(
            g['L'][0] > g['F'][0] and g["L"][2] < g["F"][2]
            for g in pairs
        ),
        "hypothetical_512_ceiling_TFLOPS": SMS * REPORTED_MAX_MHZ * 512 / 1e6,
        "MHz_needed_at_512_for_54.2_TFLOPS": round(54.2 * 1e6 / (SMS * 512), 2),
    }


if __name__ == '__main__':
    print(json.dumps(measure(Path(sys.argv[1])), indent=2))
