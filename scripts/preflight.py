"""Validate the configured NVIDIA training environment; no weights are loaded."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import torch
from aircraft_rl.data import read_tasks
from aircraft_rl.train import validate_config

def main():
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--config',default='configs/train.json')
    parser.add_argument('--resume', help='checkpoint passed through to training')
    args=parser.parse_args()
    cfg=json.loads(Path(args.config).read_text());validate_config(cfg)
    for name in ['torch','transformers','peft','accelerate']:
        print(name,importlib.metadata.version(name))
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; install NVIDIA PyTorch/check driver')
    if torch.cuda.device_count()!=4:raise RuntimeError('Expose exactly four GPUs for this launcher')
    for i in range(4):
        with torch.cuda.device(i):
            p=torch.cuda.get_device_properties(i);free,total=torch.cuda.mem_get_info()
            print(i,p.name,'total GiB',round(total/1024**3,1),'free GiB',round(free/1024**3,1))
            if cfg['precision']=='bf16' and not torch.cuda.is_bf16_supported():
                raise RuntimeError(f'GPU {i} does not support required BF16')
    from aircraft_rl.loading import load_config_tokenizer
    config,tok,_=load_config_tokenizer(cfg['model'],cfg['context_tokens'],cfg.get('model_revision'))
    for row in read_tasks(cfg['data']):
        from aircraft_rl.env import AircraftEnv
        tokens=tok.apply_chat_template(AircraftEnv(row,cfg['turns']).messages(),tokenize=True,add_generation_prompt=True)
        if len(tokens)+cfg['max_new_tokens']>cfg['context_tokens']:raise ValueError('Initial prompt exceeds budget')
    print('Preflight passed; four-GPU compute and learning-signal smoke test is still required.')

if __name__=='__main__':main()
