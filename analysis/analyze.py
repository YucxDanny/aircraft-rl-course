import json,glob,os,collections,numpy as np,matplotlib
matplotlib.use('Agg');import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['Heiti TC','Arial Unicode MS'];plt.rcParams['axes.unicode_minus']=False
from argparse import ArgumentParser
from pathlib import Path

parser = ArgumentParser(description="Analyze archived training and evaluation outputs")
parser.add_argument("--data-dir", type=Path, default=os.getenv("ANALYSIS_DATA_DIR", "data"))
parser.add_argument("--eval-dir", type=Path, default=os.getenv("EVAL_DIR"))
parser.add_argument("--train-dir", type=Path, default=os.getenv("TRAIN_DIR"))
parser.add_argument("--output-dir", type=Path, default=os.getenv("ANALYSIS_OUT_DIR", "outputs/analysis"))
parser.add_argument("--val-dir", type=Path, default=os.getenv("VAL_DIR"))
args = parser.parse_args()
B = str(args.eval_dir or args.data_dir / "aircraft-rl-course-batched/outputs") + os.sep
V = str(args.train_dir or args.data_dir / "aircraft-rl-course-verl/outputs") + os.sep
VAL = str(args.val_dir) + os.sep if args.val_dir else V
args.output_dir.mkdir(parents=True, exist_ok=True)
O = str(args.output_dir) + os.sep
rd=lambda p:[json.loads(l) for l in open(p)]
def ma(x,w):x=np.array(x);return np.convolve(x,np.ones(w)/w,'valid')
# ---- Fig1 training reward + val
m=rd(V+'grpo-2gpu-verl-lr5e5/metrics.jsonl');r=[x['reward'] for x in m];kl=[x['kl'] for x in m]
val={k:json.load(open(VAL+f'eval-verllr-ckpt{k}-val/summary.json'))['metrics']['reward'] for k in range(10,101,10)}
base=json.load(open(B+'eval-base-val/summary.json'))['metrics']['reward']
fig,ax=plt.subplots(1,2,figsize=(11,4))
ax[0].plot(range(1,101),r,color='#bbb',lw=.8,label='每步训练奖励');ax[0].plot(range(10,101),ma(r,10),color='#1f6feb',lw=2,label='10 步滑动平均')
ax[0].plot(list(val),list(val.values()),'o-',color='#d1242f',lw=1.8,label='验证集得分 (64 题)');ax[0].axhline(base,ls='--',color='k',lw=1,label=f'原始模型验证分 {base:.3f}')
ax[0].set_xlabel('训练步数');ax[0].set_ylabel('奖励');ax[0].set_title('训练奖励与验证分');ax[0].legend(fontsize=8);ax[0].grid(alpha=.3)
ax[1].plot(range(1,101),kl,color='#8250df');ax[1].set_xlabel('训练步数');ax[1].set_ylabel('KL（相对原始模型）');ax[1].set_title('策略偏离程度');ax[1].grid(alpha=.3)
plt.tight_layout();plt.savefig(O+'fig1_training_curve.png',dpi=160)
# ---- Fig2 test bars
names=[('random','随机策略'),('initial','初始方案'),('base','原始模型'),('v1-ckpt200','第一版 200 步'),('verllr-ckpt80','最终 (verl 80 步)')]
ep={k:{e['task_id']:e for e in rd(B+f'eval-{k}-test/episodes.jsonl')} for k,_ in names}
ids=sorted(ep['base'])
def stats(k):
  E=ep[k];return np.mean([E[i]['reward'] for i in ids]),np.mean([E[i]['final']['metrics']['feasible'] for i in ids]),sum(E[i]['invalid'] for i in ids)/sum(E[i]['turns'] for i in ids)
S={k:stats(k) for k,_ in names}
fig,ax=plt.subplots(figsize=(7,3.6));x=np.arange(len(names))
ax.bar(x-.2,[S[k][0] for k,_ in names],.4,label='平均奖励',color='#1f6feb');ax.bar(x+.2,[S[k][1] for k,_ in names],.4,label='可行率',color='#2da44e')
for i,(k,_) in enumerate(names):ax.text(i-.2,S[k][0]+.01,f'{S[k][0]:.3f}',ha='center',fontsize=8);ax.text(i+.2,S[k][1]+.01,f'{S[k][1]:.0%}',ha='center',fontsize=8)
ax.set_xticks(x);ax.set_xticklabels([n for _,n in names],fontsize=9);ax.set_ylim(0,.85);ax.set_title('测试集 (128 题) 结果');ax.legend(fontsize=8);ax.grid(axis='y',alpha=.3)
plt.tight_layout();plt.savefig(O+'fig2_test_bars.png',dpi=160)
# ---- paired stats
rng=np.random.default_rng(0);out={}
def paired(a,b):
  d=np.array([ep[b][i]['reward']-ep[a][i]['reward'] for i in ids]);bs=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(10000)]
  # sign-flip permutation test
  perm=np.array([(d*rng.choice([-1,1],len(d))).mean() for _ in range(20000)]);p=(np.sum(np.abs(perm)>=abs(d.mean()))+1)/(len(perm)+1)
  fa=[ep[a][i]['final']['metrics']['feasible'] for i in ids];fb=[ep[b][i]['final']['metrics']['feasible'] for i in ids]
  return dict(delta=d.mean(),ci=np.percentile(bs,[2.5,97.5]).tolist(),p=p,better=int((d>1e-9).sum()),worse=int((d<-1e-9).sum()),tie=int((abs(d)<=1e-9).sum()),
              feas_gain=sum(1 for x,y in zip(fa,fb) if y and not x),feas_loss=sum(1 for x,y in zip(fa,fb) if x and not y))
for a in ['base','initial','v1-ckpt200']:out[a]=paired(a,'verllr-ckpt80')
# ---- Fig3 per-task scatter
fig,ax=plt.subplots(figsize=(4.4,4.2));xb=[ep['base'][i]['reward'] for i in ids];yb=[ep['verllr-ckpt80'][i]['reward'] for i in ids]
ax.scatter(xb,yb,s=14,alpha=.6,color='#1f6feb');ax.plot([0,1],[0,1],'k--',lw=1);ax.set_xlabel('原始模型 每题奖励');ax.set_ylabel('最终模型 每题奖励')
ax.set_title(f'逐题对比：变好 {out["base"]["better"]} / 变差 {out["base"]["worse"]} / 持平 {out["base"]["tie"]}',fontsize=9);ax.grid(alpha=.3)
plt.tight_layout();plt.savefig(O+'fig3_paired_scatter.png',dpi=160)
# ---- failure analysis on final model
E=ep['verllr-ckpt80'];fails=[i for i in ids if not E[i]['final']['metrics']['feasible']]
vio=collections.Counter();
for i in fails:
  for k in E[i]['final']['metrics']['violations']:vio[k]+=1
tasks={t['id']:t for t in rd(B+'eval-verllr-ckpt80-test/tasks.jsonl')} if os.path.exists(B+'eval-verllr-ckpt80-test/tasks.jsonl') else None
def req(i):return E[i]['final']['requirements']
feat=lambda grp,key:np.mean([req(i)[key] for i in grp])
succ=[i for i in ids if i not in fails]
fa={k:(feat(succ,k),feat(fails,k)) for k in ['mass_kg','speed_mps','max_wing_loading','min_static_margin']}
# action behaviour
act=collections.Counter();errs=collections.Counter()
for i in ids:
  for t in E[i]['trace']:
    errs[t['observation'].get('action_error') or 'ok']+=1
# examples: worst fails
ex=[]
for i in fails[:3]:
  e=E[i];ex.append(dict(task=i,req=req(i),final=e['final']['design'],violations=e['final']['metrics']['violations'],actions=[t['action'] for t in e['trace']]))
both_fail=sum(1 for i in fails if not ep['base'][i]['final']['metrics']['feasible'])
res=dict(test_stats={k:S[k] for k,_ in names},paired=out,n_fail=len(fails),violations=dict(vio),feature_success_vs_fail=fa,action_errors=dict(errs),fails_also_failed_by_base=both_fail,examples=ex,
         val_curve=val,train_ma10=[round(float(x),3) for x in ma(r,10)[::10]])
json.dump(res,open(O+'analysis.json','w'),indent=1,ensure_ascii=False,default=float);print(json.dumps(res,indent=1,ensure_ascii=False,default=float)[:6000])
