import json
import os
from argparse import Namespace
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from aircraft_rl.compare import check_method, load_paired
from aircraft_rl.data import make_tasks, parse_tasks
from aircraft_rl.evaluate import evaluate_run, verified_adapter
from aircraft_rl.provenance import file_digest
from scripts.check_training_run import audit


def test_duplicate_task_fields_report_line_and_key():
    task = make_tasks(1, 7, 't')[0]
    encoded = json.dumps(task)
    for field in ('id', 'mass_kg', 'wing_area_m2'):
        duplicate = encoded.replace(f'"{field}":', f'"{field}": null, "{field}":')
        with pytest.raises(ValueError, match=f'line 2: duplicate field.*{field}'):
            parse_tasks('\n' + duplicate)
    task['id'] = 'part\u2028two'
    assert parse_tasks(json.dumps(task, ensure_ascii=False)) == [task]


@pytest.mark.parametrize('method, message', [('initial', 'declared baseline'), ('model', 'base model identity')])
def test_random_trace_cannot_be_relabelled(tmp_path, method, message):
    tasks = tmp_path/'data.jsonl'
    tasks.write_text(json.dumps(make_tasks(1, 5, 't')[0]))
    roots = [tmp_path/'a', tmp_path/'b']
    for root in roots:
        root.mkdir()
        args = Namespace(method='random', seed=7, turns=2, greedy=False, temperature=1.,
                         limit=None, context_tokens=128, max_new_tokens=4, data=str(tasks))
        evaluate_run(args, root)
    load_paired(roots)
    summary = roots[1]/'summary.json'
    report = json.loads(summary.read_text())
    report['settings']['method'] = method
    summary.write_text(json.dumps(report))
    with pytest.raises(ValueError, match=message):
        load_paired(roots)


@pytest.fixture(scope='module')
def training_run(tmp_path_factory):
    root = tmp_path_factory.mktemp('evidence')/'fixture'
    env = dict(os.environ, OMP_NUM_THREADS='1', HF_HUB_OFFLINE='1',
               ACCELERATE_USE_CPU='true', CUDA_VISIBLE_DEVICES='')
    subprocess.run([sys.executable, '-m', 'scripts.make_integration_fixture', '--root', str(root)],
                   env=env, check=True)
    data = root/'tasks.jsonl'
    data.write_text('\n'.join(map(json.dumps, make_tasks(6, 5, 't'))))
    path = root/'split.json'
    cfg = json.loads(path.read_text())
    cfg.update(data=str(data), turns=1, max_new_tokens=2)
    path.write_text(json.dumps(cfg))
    subprocess.run([sys.executable, '-m', 'aircraft_rl.train', '--config', str(path)],
                   env=env, check=True)
    (root/'model').rename(root/'moved-base-model')
    run = Path(cfg['output'])
    assert audit(run, 1)['episodes'] == cfg['group_size']
    return run


def test_only_verified_adapter_can_be_loaded(training_run, tmp_path):
    checkpoint = tmp_path/'checkpoint-1'
    shutil.copytree(training_run/'checkpoint-1', checkpoint)
    canonical = checkpoint/'adapter'
    alias = tmp_path/'my-adapter'
    alias.symlink_to(canonical, target_is_directory=True)
    path, _, evidence = verified_adapter(alias)
    assert path == canonical
    assert evidence == dict(step=1, config_sha256=file_digest(canonical/'adapter_config.json'),
                            weights_sha256=file_digest(canonical/'adapter_model.safetensors'))
    report = dict(settings=dict(method='model', adapter=str(alias)), model_identity={'weights': 'base'},
                  adapter_identity=evidence)
    check_method(report)
    with pytest.raises(ValueError, match='verified adapter identity'):
        check_method(dict(report, adapter_identity=None))
    with pytest.raises(ValueError, match='Base-only'):
        check_method(dict(report, settings=dict(method='model', adapter=None)))
    sibling = checkpoint/'other'
    shutil.copytree(canonical, sibling)
    (sibling/'adapter_model.safetensors').write_bytes(b'unverified')
    with pytest.raises(ValueError, match='manifest'):
        verified_adapter(sibling)


@pytest.mark.parametrize('change, message', [
    ('config', 'configuration'), ('data', 'dataset'), ('template', 'tokenizer'),
    ('cap_flag', 'Recorded token cap'), ('cap_rate', 'metrics disagree'),
    ('early_eos', 'EOS stopping rule'), ('over_budget', 'configured budget'),
])
def test_audit_rejects_inconsistent_evidence(training_run, tmp_path, change, message):
    root = tmp_path/'run'
    shutil.copytree(training_run, root)
    if change == 'config':
        path = root/'config.json'
        path.write_text(json.dumps(dict(json.loads(path.read_text()), learning_rate=10.)))
    elif change == 'data':
        with (root/'train.jsonl').open('a') as f:
            f.write('\n')
    elif change == 'template':
        (root/'checkpoint-1/adapter/chat_template.jinja').write_text('different')
    elif change == 'cap_rate':
        path = root/'metrics.jsonl'
        row = json.loads(path.read_text())
        row['token_cap_rate'] = .123
        path.write_text(json.dumps(row) + '\n')
    else:
        path = root/'rollouts-rank0.jsonl'
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        turn = rows[0]['trace'][0]
        record = rows[0]['policy_records'][0]
        boundary = record['prompt_length']
        if change == 'cap_flag':
            turn['token_cap_reached'] = not turn['token_cap_reached']
        elif change == 'early_eos':
            record['ids'][0][boundary:] = [1, 3]
            turn['generated_tokens'] = 2
        elif change == 'over_budget':
            record['ids'][0][boundary:] = [3, 3, 3]
            turn['generated_tokens'] = 3
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    with pytest.raises(ValueError, match=message):
        audit(root, 1)
