import json
import math
import pytest
from aircraft_rl.env import AircraftEnv,Design,evaluate,parse_action
from aircraft_rl.data import make_tasks

def test_valid_invalid_and_budget():
    env=AircraftEnv(make_tasks(1,42,'t')[0])
    before=env.design
    for invalid in ['{}','{"span_scale":NaN}',
        '{"span_scale":1,"wing_area_scale":1,"tail_area_scale":true}']:
        assert env.step(invalid)['action_error']
        assert env.design==before
    assert env.invalid==3
    with pytest.raises(RuntimeError):env.step('{}')

def test_reward_and_noop():
    for t in make_tasks(100,42,'t'):
        env=AircraftEnv(t);initial=env.reward()
        assert env.step('{"span_scale":1,"wing_area_scale":1,"tail_area_scale":1}')['action_error'] is None
        assert env.reward()==initial
        assert math.isfinite(initial) and 0<=initial<=1
        m=evaluate(env.design,t)
        assert (m['score']>=.6)==m['feasible']

def test_strict_json_and_atomic_bounds():
    with pytest.raises(ValueError):parse_action('{"span_scale":1,"span_scale":1,"wing_area_scale":1,"tail_area_scale":1}')
    task=make_tasks(1,42,'t')[0];task['initial']['span_m']=4.5
    env=AircraftEnv(task);before=env.design
    assert env.step('{"span_scale":1.1,"wing_area_scale":1,"tail_area_scale":1}')['action_error']
    assert env.design==before

def test_seed_reproducible():
    assert make_tasks(10,42,'t')==make_tasks(10,42,'t')
    assert make_tasks(10,42,'t')!=make_tasks(10,43,'t')
