"""Deterministic educational surrogate; not an aircraft certification model.

SI units. Parabolic drag polar, sea-level density, fixed mass and tail arm.
The static-margin expression is a monotone toy proxy, not a trim solver.
"""
from dataclasses import dataclass, asdict
import json
import math

BOUNDS = {"span_m": (2.0, 4.5), "wing_area_m2": (0.6, 1.8),
          "tail_area_m2": (0.10, 0.50)}
TASK_BOUNDS={'mass_kg':(0.1,1000.),'speed_mps':(1.,200.),
             'max_wing_loading':(1.,10000.),'min_static_margin':(0.001,.30)}
SYSTEM = """You optimize a fixed-layout small aircraft in an educational simulator.
Reply ONLY with one JSON object of relative multipliers, exactly these keys:
{"span_scale":1.0,"wing_area_scale":1.0,"tail_area_scale":1.0}.
Each value must be a finite number between 0.85 and 1.15 inclusive.
Keep all constraints satisfied and maximize the final lift-to-drag score.
Increasing span can reduce induced drag but may violate aspect ratio.
Increasing wing area reduces wing loading but changes drag and tail volume.
Increasing tail area increases the stability proxy but also drag.
You have a fixed number of turns. Use observations to revise your design.
"""

@dataclass
class Design:
    span_m: float = 3.0
    wing_area_m2: float = 1.1
    tail_area_m2: float = 0.25

def evaluate(design, task):
    b, s, st = design.span_m, design.wing_area_m2, design.tail_area_m2
    ar = b*b/s
    q = 0.5 * 1.225 * task["speed_mps"]**2
    cl = task["mass_kg"] * 9.81 / (q*s)
    cd = 0.025 + 0.008*s + 0.012*st/s + cl*cl/(math.pi*0.80*ar)
    ld = cl / cd
    loading = task["mass_kg"]*9.81/s
    margin = 0.04 + 0.35*(st*1.0/(s*(s/b))) - 0.08
    violations = {
        "wing_loading_high": max(0.0, loading/task["max_wing_loading"]-1),
        "stability_low": max(0.0, (task["min_static_margin"]-margin)/0.10),
        "stability_high": max(0.0, (margin-0.30)/0.10),
        "aspect_ratio_high": max(0.0, ar/14-1),
        "lift_coefficient_high": max(0.0, cl/1.2-1),
    }
    feasible = all(v == 0 for v in violations.values())
    quality = min(ld/20.0, 1.0)
    # Every feasible design scores >= .6; every infeasible one scores < .6.
    score = (0.6 + 0.4*quality if feasible else
             0.59*quality*math.exp(-3*sum(violations.values())))
    return dict(lift_to_drag=ld, static_margin_proxy=margin, wing_loading=loading,
                aspect_ratio=ar, cl=cl, feasible=feasible,
                violations={k:v for k,v in violations.items() if v > 0}, score=score)

def parse_action(text):
    if not isinstance(text,str):raise ValueError('Action must be a JSON string')
    def unique(pairs):
        result = {}
        for k,v in pairs:
            if k in result:
                raise ValueError("duplicate JSON key")
            result[k] = v
        return result
    action = json.loads(text.strip(), object_pairs_hook=unique)
    keys = ("span_scale", "wing_area_scale", "tail_area_scale")
    if not isinstance(action, dict) or set(action) != set(keys):
        raise ValueError("expected exactly three scale keys")
    if any(isinstance(action[k], bool) or not isinstance(action[k], (int,float))
           or not .85 <= action[k] <= 1.15 for k in keys):
        raise ValueError("scales must be finite numbers in [0.85,1.15]")
    return action

class AircraftEnv:
    def __init__(self, task, turns=3):
        if type(turns) is not int or turns < 1:
            raise ValueError("turns must be positive")
        if not isinstance(task,dict) or not isinstance(task.get('initial'),dict) or set(task['initial'])!=set(BOUNDS):
            raise ValueError('Expected an initial design with exactly three parameters')
        for key,(low,high) in TASK_BOUNDS.items():
            if key not in task:raise ValueError(f'Missing requirement {key}')
            value=task[key]
            try:
                valid=(not isinstance(value,bool) and isinstance(value,(int,float))
                       and math.isfinite(value) and low<=value<=high)
            except OverflowError:
                valid=False
            if not valid:
                raise ValueError(f'{key} must be finite and in [{low},{high}]')
        if task['min_static_margin']>0.30:
            raise ValueError('minimum stability proxy exceeds maximum')
        self.task, self.turns = task, turns
        self.design = Design(**task["initial"])
        for k,(low,high) in BOUNDS.items():
            value=getattr(self.design,k)
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not low <= value <= high:
                raise ValueError("initial design outside bounds")
        self.used = self.invalid = 0
        self.initial_score = evaluate(self.design,task)["score"]

    def observation(self):
        return dict(requirements={k:self.task[k] for k in (
            "mass_kg","speed_mps","max_wing_loading","min_static_margin")},
            design=asdict(self.design), bounds=BOUNDS,
            metrics=evaluate(self.design,self.task), turns_remaining=self.turns-self.used)

    def step(self, text):
        if self.used >= self.turns:
            raise RuntimeError("episode already complete")
        self.used += 1
        try:
            action = parse_action(text)
            values = {}
            for key,scale in zip(BOUNDS, ("span_scale","wing_area_scale","tail_area_scale")):
                values[key] = getattr(self.design,key)*action[scale]
                low,high = BOUNDS[key]
                if not low <= values[key] <= high:
                    raise ValueError("result outside absolute design bounds")
            self.design = Design(**values)
            error = None
        except (ValueError, TypeError, RecursionError) as e:
            self.invalid += 1
            error = str(e)
        return dict(self.observation(), action_error=error)

    def reward(self):
        return max(0.0, evaluate(self.design,self.task)["score"] - .15*self.invalid)

    def messages(self):
        return [dict(role="system",content=SYSTEM),dict(role="user",content=json.dumps(self.observation()))]
