"""AD107: compare paired half-precision GEMMs with identical operands."""
import json, statistics as st, sys, subprocess, time
from pathlib import Path
import torch
dest=Path(sys.argv[1])
def save(d):
    s=json.dumps(d,allow_nan=False,indent=2)
    dest.with_suffix('.partial').write_text(s+'\n')
    dest.with_suffix('.partial').replace(dest)
def timing(op):
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    a.record(); op(); b.record(); b.synchronize()
    return a.elapsed_time(b)
def sample():
    v=subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu,power.draw,clocks.sm,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(', ')
    if float(v[0])>=85: raise RuntimeError('thermal stop')
    return v
def metrics(ts,work):
    mid=st.median(ts)
    return dict(ms=ts,median_ms=mid,throughput=work/mid,cv_pct=st.stdev(ts)/st.mean(ts)*100)
@torch.inference_mode()
def paired(n):
    g=torch.Generator(device='cuda').manual_seed(42)
    a,b=[torch.randn((n,n),device='cuda',generator=g,dtype=torch.float32).half() for i in range(2)]
    out=[torch.empty_like(a),torch.empty_like(a)]
    ref=a[:8].double() @ b.double()
    def mm(j):
        ctrl.allow_fp16_accumulation=bool(j)
        assert ctrl.allow_fp16_accumulation==bool(j)
        torch.mm(a,b,out=out[j])
    for ix in range(10): mm(ix%2)
    torch.cuda.synchronize()
    ts=[[],[]]; order=[]; tele=[]
    for i in range(8):
        p=[0,1] if i%2==0 else [1,0]
        order.append(p)
        for j in p:
            ctrl.allow_fp16_accumulation=bool(j)
            ts[j].append(timing(lambda:torch.mm(a,b,out=out[j])))
        if i in (3,7): tele.append(sample())
    results=[]
    for j in range(2):
        x=out[j][:8].double()
        delta=x-ref
        results.append(dict(mode=['fp16_fp32_acc','fp16_fp16_acc'][j],**metrics(ts[j],2*n**3/1e9),sample_max_abs=delta.abs().max().item(),sample_rel_l2=(delta.norm()/ref.norm()).item(),sample_nonfinite=int((~x.isfinite()).sum()),all_nonfinite=int((~out[j].isfinite()).sum())))
    return dict(n=n,rows=8,order=order,telemetry=tele,results=results,ratio_of_medians=st.median(ts[0])/st.median(ts[1]),paired_ratios=[x/y for x,y in zip(*ts)])
def copy_test():
    x=torch.randn(128*1024**2,dtype=torch.float32,device='cuda')
    y=torch.empty_like(x)
    for i in range(6): y.copy_(x)
    torch.cuda.synchronize()
    times=[timing(lambda:y.copy_(x)) for i in range(15)]
    return dict(bytes_each=x.numel()*x.element_size(),unit='GB/s (read + write)',matched=torch.equal(x,y),**metrics(times,2*x.numel()*x.element_size()/1e6))
torch.manual_seed(42)
assert torch.cuda.device_count()==1 and '4060' in torch.cuda.get_device_name()
ctrl=torch.backends.cuda.matmul
ctrl.allow_tf32=False
ctrl.allow_fp16_reduced_precision_reduction=False
d=dict(torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),seed=42,telemetry_fields=['C','W','MHz','util_pct'],pairs=[])
if hasattr(ctrl,'allow_fp16_accumulation'):
    for n in (4096,8192,2048):
        d['pairs'].append(paired(n))
        save(d)
else: d['fp16_lowacc']='unsupported'
d['copy']=copy_test()
save(d)
print('paired complete',[(p['n'],round(p['ratio_of_medians'],3)) for p in d['pairs']], round(d['copy']['throughput'],2))
