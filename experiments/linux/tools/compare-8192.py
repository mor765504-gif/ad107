import json,statistics as st,subprocess,torch,sys
from pathlib import Path
d=Path(sys.argv[1])
mm=torch.backends.cuda.matmul
mm.allow_tf32=False
mm.allow_fp16_reduced_precision_reduction=False
mm.allow_bf16_reduced_precision_reduction=False
n=8192
g=torch.Generator(device='cuda').manual_seed(42)
src=[torch.randn((n,n),generator=g,device='cuda',dtype=torch.float32) for i in range(2)]
mats={};out={};ref={}
for dt in [torch.float16,torch.bfloat16]:
 a,b=[x.to(dt) for x in src];mats[dt]=(a,b);out[dt]=torch.empty_like(a);ref[dt]=a[:8].double()@b.double()
torch.cuda.synchronize()
D={'n':n,'seed':42,'torch':torch.__version__,'cuda':torch.version.cuda,'warmups':8,'iterations':32,'rows':8,'runs':[]}
for k,seq in enumerate(['BFL','FLB','LBF','BLF','LFB','FBL']):
 for mode in seq:
  dt=torch.bfloat16 if mode=='B' else torch.float16
  a,b=mats[dt];y=out[dt]
  mm.allow_fp16_accumulation=mode=='L'
  assert mm.allow_fp16_accumulation==(mode=='L')
  for j in range(8):torch.mm(a,b,out=y)
  torch.cuda.synchronize()
  es=[torch.cuda.Event(enable_timing=True) for _ in range(33)]
  es[0].record()
  for e in es[1:]:torch.mm(a,b,out=y);e.record()
  es[-1].synchronize()
  t,c,w,reason=subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu,clocks.sm,power.draw,clocks_event_reasons.active','--format=csv,noheader,nounits'],text=True).strip().split(', ')
  if int(t)>=85: raise SystemExit('temperature stop')
  err=y[:8].double()-ref[dt]
  row=dict(round=k+1,order=seq,mode={'B':'BF16','F':'FP16+FP32','L':'FP16+FP16'}[mode],ms=[x.elapsed_time(z) for x,z in zip(es,es[1:])],total_ms=es[0].elapsed_time(es[-1]),temp=int(t),clock_mhz=int(c),watts=w,reasons=reason,nonfinite=int((~y.isfinite()).sum()),rel_l2=(err.norm()/ref[dt].norm()).item(),max_abs=err.abs().max().item())
  row['tflops']=2*n**3*32/row['total_ms']/1e9
  print(k+1,mode,round(row['tflops'],3),t,c,row['nonfinite'],flush=True)
  D['runs'].append(row)
  (d/'comparisons.json').write_text(json.dumps(D,indent=2,allow_nan=False)+'\n')
for key in ['BF16','FP16+FP32','FP16+FP16']:
 rows=[r for r in D['runs'] if r['mode']==key]
 print(key,st.median(r['tflops'] for r in rows),rows[0]['rel_l2'])
