"""Offline random tiny model for pipeline testing, not a learned policy."""
from pathlib import Path
import json
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast,GPT2Config,GPT2LMHeadModel

root=Path('outputs/tiny-model');root.mkdir(parents=True,exist_ok=True)
vocab={'<pad>':0,'<eos>':1,'<unk>':2,'user':3,'assistant':4,'system':5,'1':6,'0':7}
backend=Tokenizer(WordLevel(vocab,unk_token='<unk>'));backend.pre_tokenizer=Whitespace()
tok=PreTrainedTokenizerFast(tokenizer_object=backend,pad_token='<pad>',eos_token='<eos>',unk_token='<unk>')
tok.chat_template="{% for message in messages %}{{ message['role'] + ': ' + message['content'] + '\\n' }}{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"
tok.save_pretrained(root)
GPT2LMHeadModel(GPT2Config(vocab_size=len(vocab),n_positions=4096,n_embd=16,n_layer=1,n_head=2,
    eos_token_id=1,pad_token_id=0,resid_pdrop=0,embd_pdrop=0,attn_pdrop=0)).save_pretrained(root)
cfg=json.loads(Path('configs/train.json').read_text())
cfg.update(model=str(root),model_revision=None,output='outputs/tiny-train',steps=1,save_every=1,group_size=2,
           max_new_tokens=4,precision='no',gradient_checkpointing=False)
Path('configs/tiny-smoke.json').write_text(json.dumps(cfg,indent=2))
print('Run: python -m aircraft_rl.train --config configs/tiny-smoke.json')
