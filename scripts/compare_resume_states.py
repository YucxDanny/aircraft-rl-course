"""Compare continuously trained and interrupted/resumed CPU fixture states."""
import argparse
from pathlib import Path
import torch
import json
from safetensors.torch import load_file

def equal(a,b,rtol,atol,stats):
    if torch.is_tensor(a):
        stats['tensors']+=1
        if not torch.equal(a,b):stats['changed_tensors']+=1
        if a.numel():stats['max_abs']=max(stats['max_abs'],(a.double()-b.double()).abs().max().item())
        torch.testing.assert_close(a,b,rtol=rtol,atol=atol)
    elif isinstance(a,dict):
        if a.keys()!=b.keys():raise AssertionError('State keys differ')
        for k in a:equal(a[k],b[k],rtol,atol,stats)
    elif isinstance(a,(list,tuple)):
        if len(a)!=len(b):raise AssertionError('State lengths differ')
        for x,y in zip(a,b):equal(x,y,rtol,atol,stats)
    elif a!=b:raise AssertionError('State scalar differs')

def main():
    p=argparse.ArgumentParser();p.add_argument('continuous');p.add_argument('resumed')
    p.add_argument('--exact',action='store_true');a=p.parse_args()
    roots=[Path(a.continuous),Path(a.resumed)]
    rtol,atol=(0.,0.) if a.exact else (1e-5,1e-12)
    report=dict(rtol=rtol,atol=atol)
    for name,states in [('model',[load_file(str(r/'state/model.safetensors')) for r in roots]),
                        ('optimizer',[torch.load(r/'state/optimizer.bin',map_location='cpu',weights_only=True) for r in roots])]:
        stats=dict(tensors=0,changed_tensors=0,max_abs=0.)
        equal(*states,rtol,atol,stats);report[name]=stats
    print(json.dumps(dict(status='passed',**report),indent=2))

if __name__=='__main__':main()
