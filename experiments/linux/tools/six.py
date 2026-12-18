import json, time, sys, subprocess, torch
from pathlib import Path
d=Path(sys.argv[1])
n=8192
mm=torch.backends.cuda.matmul
mm.allow_fp16_reduced_precision_reduction=False
mm.allow_bf16_reduced_precision_reduction=False
mm.allow_fp16_accumulation=False
mm.allow_tf32=True
res=[]
for run in [1,2,3]:
 torch.manual_seed(42)
 for mode,dt in [('bf16',torch.bfloat16),('fp16',torch.float16),('tf32',torch.float32)]:
  a,b=[torch.randn((n,n),dtype=dt,device='cuda') for _ in range(2)]
  for i in range(5): _=a@b
  del _
  torch.cuda.synchronize()
  begin=time.perf_counter()
  ends=[]
  while time.perf_counter()-begin<6:
   for i in range(10): a@b
   torch.cuda.synchronize()
   ends.append(time.perf_counter()-begin)
  t=ends[-1]
  rate=2*n**3*len(ends)*10/t/1e12
  temp=int(subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu','--format=csv,noheader,nounits'],text=True))
  if temp>=85:raise RuntimeError('thermal stop')
  y=a@b
  ref=a[:8].double()@b.double()
  err=y[:8].double()-ref
  r=dict(run=run,mode=mode,seconds=t,n=n,seed=42,warmup=5,iters=len(ends)*10,batch_ends_s=ends,tflops=rate,nonfinite=int((~y.isfinite()).sum()),rel_l2=(err.norm()/ref.norm()).item(),max_abs=err.abs().max().item(),end_temp=temp)
  res.append(r);print(run,mode,len(ends)*10,round(t,3),round(rate,3),temp,r['nonfinite'],flush=True)
  (d/'six.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
  del a,b,y,err,ref
