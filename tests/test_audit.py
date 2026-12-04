import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from aircraft_rl.train import validate_output,validate_config
from aircraft_rl.compare import load_paired
from aircraft_rl.env import AircraftEnv
from aircraft_rl.data import make_tasks
from aircraft_rl.policy import generation_config

def test_generation_policy_has_no_inherited_warpers():
    cfg=generation_config(SimpleNamespace(pad_token_id=0,eos_token_id=1),128,.7,False)
    assert cfg.temperature==.7 and cfg.top_p==1 and cfg.top_k==0
    assert cfg.repetition_penalty==1 and cfg.min_p is None
    assert cfg.suppress_tokens is None and cfg.forced_eos_token_id is None

def test_resume_prevents_duplicate_steps(tmp_path):
    validate_output(tmp_path)
    (tmp_path/'metrics.jsonl').write_text('{"step":1}\n{"step":2}\n')
    validate_output(tmp_path,2,tmp_path/'checkpoint-2')
    with pytest.raises(ValueError,match='own checkpoint'):validate_output(tmp_path,2,tmp_path/'other/checkpoint-2')
    with pytest.raises(ValueError):validate_output(tmp_path,1)
    with pytest.raises(ValueError):validate_output(tmp_path)

def test_partial_output_rejected(tmp_path):
    (tmp_path/'config.json').write_text('{}')
    with pytest.raises(ValueError):validate_output(tmp_path)

def test_validation_rejects_nan_and_fp16():
    cfg=json.loads(Path('configs/train.json').read_text())
    validate_config(cfg)
    with pytest.raises(ValueError):validate_config(dict(cfg,beta=float('nan')))
    with pytest.raises(ValueError):validate_config(dict(cfg,precision='fp16'))
    task=make_tasks(1,42,'t')[0]
    for value in (0,-1,float('nan'),True):
        with pytest.raises(ValueError):AircraftEnv(dict(task,speed_mps=value))

def test_pairing_requires_complete_unique_tasks(tmp_path):
    roots=[tmp_path/'a',tmp_path/'b']
    tasks=make_tasks(2,42,'t')
    settings=dict(method='initial',model='same',turns=3,seed=42,greedy=False,
                  max_new_tokens=128,context_tokens=4096,temperature=1.)
    originals=[]
    for task in tasks:
        env=AircraftEnv(task);trace=[]
        action='{"span_scale":1,"wing_area_scale":1,"tail_area_scale":1}'
        for _ in range(3):trace.append(dict(action=action,observation=env.step(action)))
        originals.append(dict(task_id=task['id'],turns=3,reward=env.reward(),final=env.observation(),
                              trace=trace,invalid=env.invalid,initial_score=env.initial_score))
    for root in roots:
        root.mkdir()
        from aircraft_rl.evaluate import summarize
        (root/'summary.json').write_text(json.dumps(dict(settings=settings,metrics=summarize(originals))))
        (root/'tasks.jsonl').write_text(''.join(json.dumps(t)+'\n' for t in tasks))
        from aircraft_rl.evaluate import evaluation_sources
        (root/'evaluator.json').write_text(json.dumps(evaluation_sources()))
        (root/'complete.json').write_text('{"tasks":2}')
        (root/'episodes.jsonl').write_text(''.join(json.dumps(t)+'\n' for t in originals))
    load_paired(roots)
    changed=[dict(row) for row in originals]
    changed[0]['reward']=.123
    (roots[1]/'episodes.jsonl').write_text(''.join(json.dumps(t)+'\n' for t in changed))
    with pytest.raises(ValueError,match='action replay'):load_paired(roots)
    # Both arms missing the same task must still fail.
    for root in roots:(root/'episodes.jsonl').write_text(json.dumps(originals[0])+'\n')
    with pytest.raises(ValueError):load_paired(roots)
    for root in roots:(root/'episodes.jsonl').write_text(''.join(json.dumps(t)+'\n' for t in originals+[originals[0]]))
    with pytest.raises(ValueError):load_paired(roots)
