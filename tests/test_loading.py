from types import SimpleNamespace
import torch
import pytest
from transformers import GPT2Config,GPT2LMHeadModel,PreTrainedTokenizerFast
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from aircraft_rl import loading
from aircraft_rl.policy import generation_config,rollout
from aircraft_rl.data import make_tasks

def fake_tokenizer(vocab_size=8):
    return SimpleNamespace(chat_template='template',eos_token_id=1,pad_token_id=0,
                           get_vocab=lambda:{str(i):i for i in range(vocab_size)})

def test_assets_share_the_resolved_commit(monkeypatch):
    config=SimpleNamespace(model_type='qwen3',_commit_hash='immutable-commit',vocab_size=8,max_position_embeddings=128)
    tok=fake_tokenizer();model=SimpleNamespace(config=config,generation_config=SimpleNamespace(eos_token_id=[1,2]))
    monkeypatch.setattr(loading.AutoConfig,'from_pretrained',lambda *a,**kw:config)
    def tokenizer_loader(*a,**kwargs):
        assert kwargs['revision']=='immutable-commit'
        return tok
    def model_loader(*a,**kwargs):
        assert kwargs['revision']=='immutable-commit' and kwargs['config'] is config
        return model
    monkeypatch.setattr(loading.AutoTokenizer,'from_pretrained',tokenizer_loader)
    monkeypatch.setattr(loading.AutoModelForCausalLM,'from_pretrained',model_loader)
    assert loading.load_base_model('org/model',torch.float32,64,'main')==(model,tok)

def test_bad_vocab_and_context_fail_before_weight_loading(monkeypatch):
    config=SimpleNamespace(model_type='qwen3',_commit_hash=None,vocab_size=8,max_position_embeddings=128,eos_token_id=1)
    monkeypatch.setattr(loading.AutoConfig,'from_pretrained',lambda *a,**kw:config)
    monkeypatch.setattr(loading.AutoTokenizer,'from_pretrained',lambda *a,**kw:fake_tokenizer(9))
    def forbidden(*args,**kwargs):raise AssertionError('Weights should not be loaded')
    monkeypatch.setattr(loading.AutoModelForCausalLM,'from_pretrained',forbidden)
    with pytest.raises(ValueError,match='vocabulary'):loading.load_base_model('org/model',torch.float32,64)
    with pytest.raises(ValueError,match='context'):loading.load_base_model('org/model',torch.float32,256)

def test_default_model_uses_frozen_revision(monkeypatch):
    config=SimpleNamespace(model_type='qwen3',_commit_hash=loading.DEFAULT_REVISION,vocab_size=8,max_position_embeddings=128)
    def config_loader(*args,**kwargs):
        assert kwargs['revision']==loading.DEFAULT_REVISION
        return config
    monkeypatch.setattr(loading.AutoConfig,'from_pretrained',config_loader)
    monkeypatch.setattr(loading.AutoTokenizer,'from_pretrained',lambda *a,**kw:fake_tokenizer())
    _,_,revision=loading.load_config_tokenizer(loading.DEFAULT_MODEL,64)
    assert revision==loading.DEFAULT_REVISION

def test_secondary_eos_stops_generation():
    model=GPT2LMHeadModel(GPT2Config(vocab_size=4,n_embd=8,n_layer=1,n_head=1,eos_token_id=[0,1],pad_token_id=2))
    for parameter in model.parameters():parameter.data.zero_()
    tok=SimpleNamespace(eos_token_id=1,pad_token_id=2)
    stops=loading.stop_token_ids(model.generation_config,tok)
    output=model.generate(torch.tensor([[3]]),
        generation_config=generation_config(tok,3,1.,True,stops),use_model_defaults=False)
    assert stops==[0,1] and output.tolist()==[[3,0]]

def test_decode_does_not_silently_repair_invalid_json():
    # cleanup=True repairs '1 .15' into '1.15', changing environment behavior.
    backend=Tokenizer(WordLevel({'<unk>':0,'{"span_scale":1':1,
        '.15,"wing_area_scale":1,"tail_area_scale":1}':2,'prompt':3,'<eos>':4},unk_token='<unk>'))
    backend.pre_tokenizer=WhitespaceSplit()
    tok=PreTrainedTokenizerFast(tokenizer_object=backend,eos_token='<eos>',pad_token='<eos>',
                               unk_token='<unk>',clean_up_tokenization_spaces=True)
    tok.chat_template='prompt'
    assert '1.15' in tok.decode([1,2])
    class Model:
        generation_config=SimpleNamespace(eos_token_id=4)
        def eval(self):pass
        def generate(self,input_ids,**kwargs):
            return SimpleNamespace(sequences=torch.cat([input_ids,torch.tensor([[1,2]])],dim=1))
    result=rollout(Model(),tok,make_tasks(1,42,'t')[0],1,2,128,'cpu',collect_logprobs=False)
    assert result['invalid']==1 and '1 .15' in result['trace'][0]['action']
