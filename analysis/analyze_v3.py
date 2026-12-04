import json,os,glob,collections,numpy as np,matplotlib
matplotlib.use('Agg');import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['Heiti TC','Arial Unicode MS'];plt.rcParams['axes.unicode_minus']=False
from argparse import ArgumentParser
from pathlib import Path

parser = ArgumentParser(description="Analyze archived training and evaluation outputs")
parser.add_argument("--data-dir", type=Path, default=os.getenv("ANALYSIS_DATA_DIR", "data"))
parser.add_argument("--eval-dir", type=Path, default=os.getenv("EVAL_DIR"))
parser.add_argument("--train-dir", type=Path, default=os.getenv("TRAIN_DIR"))
parser.add_argument("--output-dir", type=Path, default=os.getenv("ANALYSIS_OUT_DIR", "outputs/analysis"))
args = parser.parse_args()
B = str(args.eval_dir or args.data_dir / "aircraft-rl-course-batched/outputs") + os.sep
T = str(args.train_dir or args.data_dir / "aircraft-rl-course-v3b/outputs") + os.sep
args.output_dir.mkdir(parents=True, exist_ok=True)
O = str(args.output_dir) + os.sep
rd=lambda p:[json.loads(l) for l in open(p)]
M=[('base','基准 GRPO'),('turn','逐轮奖励'),('constraint','约束奖励'),('dapo','DAPO'),('drgrpo','Dr.GRPO')]
COL={'base':'#1f6feb','turn':'#d1242f','constraint':'#2da44e','dapo':'#8250df','drgrpo':'#bf8700'}
val={n:{c:json.load(open(B+f'eval-v3x6-{n}-ckpt{c}-val/summary.json'))['metrics']['reward'] for c in range(10,101,10)} for n,_ in M}
best={n:max(val[n],key=val[n].get) for n,_ in M}
def load(k):
  p=B+f'eval-{k}-test/episodes.jsonl'
  E={e['task_id']:e for e in rd(p)} if os.path.exists(p) else {}
  return E if len(E)==128 else None
ep={'untrained':load('base'),'initial':load('initial')}
for n,_ in M:
  ep[n]=load(f'v3x6-{n}-ckpt{best[n]}');ep[n+'@100']=load(f'v3x6-{n}-ckpt100')
ids=sorted(ep['untrained'])
def stats(E):
  return dict(reward=np.mean([E[i]['reward'] for i in ids]),feasible=np.mean([E[i]['final']['metrics']['feasible'] for i in ids]),
    invalid=sum(E[i]['invalid'] for i in ids)/sum(E[i]['turns'] for i in ids),
    ld_feasible=np.mean([E[i]['final']['metrics']['lift_to_drag'] for i in ids if E[i]['final']['metrics']['feasible']] or [np.nan]))
rng=np.random.default_rng(0)
def paired(a,b):
  d=np.array([ep[b][i]['reward']-ep[a][i]['reward'] for i in ids])
  bs=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(10000)]
  perm=np.array([(d*rng.choice([-1,1],len(d))).mean() for _ in range(20000)]);p=(np.sum(np.abs(perm)>=abs(d.mean()))+1)/(len(perm)+1)
  return dict(delta=float(d.mean()),ci=[float(x) for x in np.percentile(bs,[2.5,97.5])],p=float(p),better=int((d>1e-9).sum()),worse=int((d<-1e-9).sum()))
# design strategy: action scales, direction, violations
def strategy(E):
  sc=collections.defaultdict(list);err=collections.Counter();n=0
  for i in ids:
    for t in E[i]['trace']:
      n+=1;e=t['observation'].get('action_error')
      if e:err[e.split(':')[0][:40]]+=1;continue
      try:a=json.loads(t['action'])
      except Exception:err['parse']+=1;continue
      for k in ['span_scale','wing_area_scale','tail_area_scale']:
        if k in a:sc[k].append(float(a[k]))
  vio=collections.Counter(k for i in ids for k in E[i]['final']['metrics']['violations'])
  first=collections.Counter()
  out={}
  for k,v in sc.items():
    v=np.array(v);out[k]=dict(mean=float(v.mean()),up=float((v>1.0001).mean()),down=float((v<0.9999).mean()),keep=float((abs(v-1)<=1e-4).mean()),absdev=float(abs(v-1).mean()))
  # per-turn score gain
  gain=collections.defaultdict(list)
  for i in ids:
    prev=E[i]['initial_score']
    for j,t in enumerate(E[i]['trace']):
      s=t['observation'].get('metrics',{}).get('score')
      if s is None:continue
      gain[j+1].append(s-prev);prev=s
  dims=['span_m','wing_area_m2','tail_area_m2']
  fin={d:float(np.mean([E[i]['final']['design'][d] for i in ids])) for d in dims}
  return dict(scales=out,errors=dict(err),violations=dict(vio),turn_gain={k:float(np.mean(v)) for k,v in sorted(gain.items())},final_design=fin,
              ar=float(np.mean([E[i]['final']['metrics']['aspect_ratio'] for i in ids])),n_actions=n)
R={'best_ckpt':best,'val':val,'test':{},'test@100':{},'paired_vs_base':{},'paired_vs_untrained':{},'strategy':{}}
for k in ['untrained','initial']:R['test'][k]=stats(ep[k])
for n,_ in M:
  if ep[n] is None:continue
  R['test'][n]=stats(ep[n]);R['strategy'][n]=strategy(ep[n]);R['paired_vs_untrained'][n]=paired('untrained',n)
  if n!='base':R['paired_vs_base'][n]=paired('base',n)
  if ep[n+'@100'] is not None:R['test@100'][n]=stats(ep[n+'@100'])
R['strategy']['untrained']=strategy(ep['untrained'])
json.dump(R,open(O+'analysis_v3.json','w'),indent=1,ensure_ascii=False,default=float)
# Fig A: training reward (10-step MA) + val curves
fig,ax=plt.subplots(1,2,figsize=(11,4))
for n,lab in M:
  r=[x['reward'] for x in rd(T+f'v3x6-{n}/metrics.jsonl')];ax[0].plot(range(10,101),np.convolve(r,np.ones(10)/10,'valid'),color=COL[n],label=lab)
  ax[1].plot(list(val[n]),list(val[n].values()),'o-',color=COL[n],label=lab,ms=4)
ax[0].set_title('训练奖励（环境原始奖励，10 步滑动平均）');ax[1].set_title('验证集得分（64 题）');ax[1].axhline(json.load(open(B+'eval-base-val/summary.json'))['metrics']['reward'],ls=':',color='gray',label='未训练')
for a in ax:a.set_xlabel('训练步数');a.grid(alpha=.3);a.legend(fontsize=8)
plt.tight_layout();plt.savefig(O+'figA_curves.png',dpi=160)
# Fig B: test bars
ks=['untrained']+[n for n,_ in M if n in R['test']];lab=dict(M,untrained='未训练')
fig,ax=plt.subplots(figsize=(8,3.8));x=np.arange(len(ks))
ax.bar(x-.2,[R['test'][k]['reward'] for k in ks],.4,label='测试平均奖励',color='#1f6feb');ax.bar(x+.2,[R['test'][k]['feasible'] for k in ks],.4,label='可行率',color='#2da44e')
for i,k in enumerate(ks):
  ax.text(i-.2,R['test'][k]['reward']+.01,f"{R['test'][k]['reward']:.3f}",ha='center',fontsize=8);ax.text(i+.2,R['test'][k]['feasible']+.01,f"{R['test'][k]['feasible']:.0%}",ha='center',fontsize=8)
ax.set_xticks(x);ax.set_xticklabels([lab[k]+(f'\n(第{best[k]}步)' if k in best else '') for k in ks],fontsize=8);ax.set_ylim(0,.85);ax.legend(fontsize=8);ax.grid(axis='y',alpha=.3)
ax.set_title('测试集 128 题（验证集选检查点）');plt.tight_layout();plt.savefig(O+'figB_test_bars.png',dpi=160)
# Fig C: strategy – mean |scale-1| per knob and invalid/violation profile
ks2=['untrained']+[n for n,_ in M if n in R['strategy']]
fig,ax=plt.subplots(1,2,figsize=(11,3.8));x=np.arange(len(ks2));w=.26
for j,(k,nm) in enumerate([('span_scale','翼展'),('wing_area_scale','机翼面积'),('tail_area_scale','尾翼面积')]):
  ax[0].bar(x+(j-1)*w,[R['strategy'][m]['scales'].get(k,{}).get('mean',1)-1 for m in ks2],w,label=nm)
ax[0].axhline(0,color='k',lw=.8);ax[0].set_title('平均调整方向（缩放系数 − 1）');ax[0].set_xticks(x);ax[0].set_xticklabels([lab[k] for k in ks2],fontsize=8);ax[0].legend(fontsize=8);ax[0].grid(axis='y',alpha=.3)
allv=sorted({v for m in ks2 for v in R['strategy'][m]['violations']})
bot=np.zeros(len(ks2))
for v in allv:
  h=np.array([R['strategy'][m]['violations'].get(v,0) for m in ks2]);ax[1].bar(x,h,bottom=bot,label=v);bot+=h
ax[1].set_title('最终方案不可行的原因（题数，128 题）');ax[1].set_xticks(x);ax[1].set_xticklabels([lab[k] for k in ks2],fontsize=8);ax[1].legend(fontsize=7);ax[1].grid(axis='y',alpha=.3)
plt.tight_layout();plt.savefig(O+'figC_strategy.png',dpi=160)
print(json.dumps({k:R[k] for k in ['best_ckpt','test','test@100','paired_vs_base','paired_vs_untrained']},indent=1,ensure_ascii=False,default=float))
for m in ks2:print(m,json.dumps(R['strategy'][m],ensure_ascii=False,default=float))
