"""Freeze source and tokenizer identity across checkpoint restoration."""
import hashlib
import json
import importlib.metadata
from pathlib import Path
from .loading import stop_token_ids

def file_digest(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()

def weights_identity(model):
    commit=getattr(model.config,'_commit_hash',None)
    root=Path(model.config._name_or_path)
    if commit and not root.is_dir():
        return dict(hub_commit=commit)
    files=sorted(root.glob('*.safetensors')) or sorted(root.glob('pytorch_model*.bin'))
    if not files:
        raise ValueError('Local base model requires safetensors/bin weight files')
    identities={}
    for path in files:
        identities[path.name]=file_digest(path)
    return dict(local_weight_files=identities)

def tokenizer_identity(tokenizer):
    return dict(tokenizer_sha256=hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),
                chat_template=tokenizer.chat_template, special_tokens=tokenizer.special_tokens_map)

def training_identity(model, tokenizer, include_weights=False):
    root=Path(__file__).parent
    files=('env.py','policy.py','objective.py','data.py','train.py','provenance.py','runtime.py','loading.py')
    identity=dict(sources={f:(root/f).read_text() for f in files},
        model_config=model.config.to_dict(),model_commit=getattr(model.config,'_commit_hash',None),
        **tokenizer_identity(tokenizer),
        termination_ids=stop_token_ids(model.generation_config,tokenizer))
    if include_weights:
        identity['weights']=weights_identity(model)
    identity['libraries']={name:importlib.metadata.version(name) for name in ('torch','transformers','peft','accelerate')}
    # JSON checkpoints stringify integer dictionary keys (e.g. id2label).
    return json.loads(json.dumps(identity))

def check_identity(saved,current):
    if saved!=current:
        raise ValueError('Checkpoint source/model/tokenizer identity differs; start a fresh experiment')

def startup_signature(config,identity,dataset):
    return dict(config=config,identity=identity,dataset_sha256=hashlib.sha256(dataset).hexdigest())

def check_rank_signatures(signatures):
    if not signatures or any(value!=signatures[0] for value in signatures):
        raise ValueError('Ranks disagree on config, model, tokenizer, source or dataset')

def check_adapter_base(saved,current):
    if not saved or 'weights' not in saved:
        raise ValueError('Adapter checkpoint lacks verified base weight identity')
    for key in ('weights','tokenizer_sha256','chat_template','special_tokens','termination_ids'):
        if key not in saved or key not in current:raise ValueError(f'Missing model identity field: {key}')
        if saved[key]!=current[key]:raise ValueError(f'Adapter training base differs: {key}')
    def architecture(config):
        return {k:v for k,v in config.items() if k not in
                ('_name_or_path','transformers_version','dtype','torch_dtype','use_cache')}
    if architecture(saved['model_config'])!=architecture(current['model_config']):
        raise ValueError('Adapter base model architecture/config differs')

def required_checkpoint_files(world_size):
    return ['trainer.json','train.jsonl','adapter/adapter_config.json','adapter/adapter_model.safetensors',
            'state/model.safetensors','state/optimizer.bin']+[
            f'state/random_states_{rank}.pkl' for rank in range(world_size)]

def validate_checkpoint(path,world_size):
    path=Path(path)
    marker=json.loads((path/'complete.json').read_text())
    if marker.get('schema_version')!=2:raise ValueError('Unsupported checkpoint completion protocol')
    if marker['world_size']!=world_size:raise ValueError('Checkpoint world size differs')
    metadata=json.loads((path/'trainer.json').read_text())
    if marker['step']!=metadata['step']:raise ValueError('Checkpoint completion step differs')
    if marker['files']!=required_checkpoint_files(world_size):raise ValueError('Checkpoint file manifest differs')
    if metadata.get('world_size')!=world_size:raise ValueError('Checkpoint metadata world size differs')
    for name in marker['files']:
        if not (path/name).is_file():raise ValueError(f'Checkpoint missing {name}')
        if file_digest(path/name)!=marker['sha256'].get(name):raise ValueError(f'Checkpoint content changed: {name}')
    return metadata

def complete_checkpoint(path,step,world_size):
    path=Path(path)
    required=required_checkpoint_files(world_size)
    for name in required:
        if not (path/name).is_file():raise ValueError(f'Checkpoint missing {name}')
    (path/'complete.json').write_text(json.dumps(dict(schema_version=2,step=step,world_size=world_size,
        files=required,sha256={name:file_digest(path/name) for name in required})))
