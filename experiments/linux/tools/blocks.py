import torch,time,subprocess,statistics as st,json,sys
from pathlib import Path
n=8192
torch.manual_seed(42);mm=torch.backends.cuda.matmul
mm.allow_tf32=False;mm.allow_fp16_reduced_precision_reduction=False
g=torch.Generator(device='cuda').manual_seed(42)
a,b=[torch.randn((n,n),generator=g,device='cuda',dtype=torch.float32).half() for i in range(2)]
out=torch.empty_like(a)
ref=a[:8].double()@b.double()
def snap():
    t,clock,power,reason=subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu,clocks.sm,power.draw,clocks_event_reasons.active','--format=csv,noheader,nounits'],text=True).strip().split(', ')
    if int(t)>=85:raise RuntimeError('temperature limit')
    return dict(temp=int(t),clock=int(clock),power=power,reason=reason)
runs=[]
for idx,j in enumerate([0,1,1,0,1,0,0,1]):
    mm.allow_fp16_accumulation=bool(j)
    assert mm.allow_fp16_accumulation==bool(j)
    for _ in range(8):torch.mm(a,b,out=out)
    torch.cuda.synchronize()
    ev=[torch.cuda.Event(enable_timing=True) for _ in range(33)]
    ev[0].record()
    for e in ev[1:]:torch.mm(a,b,out=out);e.record()
    ev[-1].synchronize()
    status=snap()
    times=[x.elapsed_time(y) for x,y in zip(ev,ev[1:])]
    err=(out[:8].double()-ref).norm()/ref.norm()
    r=dict(block=idx,mode=['fp32_acc','fp16_acc'][j],times=times,tflops=2*n**3/(st.median(times)*1e9),aggregate_tflops=2*n**3*32/(ev[0].elapsed_time(ev[-1])*1e9),sample_relative_l2=err.item(),nonfinite=int((~out.isfinite()).sum()),**status)
    runs.append(r)
    print(idx,r['mode'],round(r['tflops'],3),round(r['aggregate_tflops'],3),r['temp'],r['clock'],r['reason'],r['nonfinite'],flush=True)
    Path(sys.argv[1]).write_text(json.dumps(dict(n=n,seed=42,warmup_per_block=8,iterations=32,blocks=runs),indent=2,allow_nan=False)+'\n')
