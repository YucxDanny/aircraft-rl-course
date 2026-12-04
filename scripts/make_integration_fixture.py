"""Offline Qwen3 fixture with whole-JSON action tokens for real reward updates.

Artificial action vocabulary tests optimization, not natural-language skill.
It avoids the old random fixture's all-invalid/zero-advantage blind spot.
"""
import itertools
import argparse
import json
from pathlib import Path
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast,Qwen3Config,Qwen3ForCausalLM

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=Path('outputs/integration-fixture'))
    root=parser.parse_args().root
    if root.exists():raise FileExistsError('Keep existing fixture; use a clean copy of the project for regeneration')
    model_dir=root/'model';model_dir.mkdir(parents=True)
    vocab={'<pad>':0,'<eos>':1,'<unk>':2}
    for factors in itertools.product((.85,1.,1.15),repeat=3):
        action=json.dumps(dict(zip(('span_scale','wing_area_scale','tail_area_scale'),factors)),separators=(',',':'))
        vocab[action]=len(vocab)
    backend=Tokenizer(WordLevel(vocab,unk_token='<unk>'));backend.pre_tokenizer=WhitespaceSplit()
    tok=PreTrainedTokenizerFast(tokenizer_object=backend,pad_token='<pad>',eos_token='<eos>',unk_token='<unk>')
    tok.chat_template="{% for message in messages %}{{ message['role'] + ' ' + message['content'] + '\n' }}{% endfor %}{% if add_generation_prompt %}assistant {% endif %}"
    tok.save_pretrained(model_dir)
    torch.manual_seed(42)
    Qwen3ForCausalLM(Qwen3Config(vocab_size=len(vocab),hidden_size=16,intermediate_size=32,
        num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,head_dim=8,
        max_position_embeddings=4096,pad_token_id=0,eos_token_id=1)).save_pretrained(model_dir)
    cfg=json.loads(Path('configs/train.json').read_text())
    cfg.update(model=str(model_dir),model_revision=None,max_new_tokens=1,precision='no',steps=2,save_every=1,
               lora_rank=2,lora_alpha=4,learning_rate=.001)
    for name,steps,output in [('continuous',2,'continuous'),('split',1,'resumed'),('resume',2,'resumed')]:
        config=dict(cfg,steps=steps,output=str(root/output))
        (root/f'{name}.json').write_text(json.dumps(config,indent=2))
    (root/'bf16.json').write_text(json.dumps(dict(cfg,steps=1,precision='bf16',ppo_epochs=2,output=str(root/'bf16')),indent=2))
    print('Fixture created:',root)

if __name__=='__main__':main()
