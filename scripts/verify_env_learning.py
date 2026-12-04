"""GRPO reward sanity with a categorical policy, not a language model result.

Enumerates 27 constant action strategies (same action in three rounds), then
learns a separate categorical distribution per task with group advantages.
This isolates reward learnability from JSON generation and language modeling.
"""
import itertools
import json
import torch
from aircraft_rl.data import make_tasks
from aircraft_rl.env import AircraftEnv
from aircraft_rl.objective import group_advantages

def main():
    torch.manual_seed(42)
    tasks=make_tasks(16,42,'reward-sanity')
    actions=[json.dumps(dict(zip(('span_scale','wing_area_scale','tail_area_scale'),x)))
             for x in itertools.product((.9,1.,1.1),repeat=3)]
    rewards=[]
    for task in tasks:
        row=[]
        for action in actions:
            env=AircraftEnv(task)
            for _ in range(3):env.step(action)
            row.append(env.reward())
        rewards.append(row)
    rewards=torch.tensor(rewards);logits=torch.nn.Parameter(torch.zeros_like(rewards))
    optimizer=torch.optim.Adam([logits],lr=.1)
    before=(logits.softmax(-1)*rewards).sum(-1).mean().item()
    for _ in range(100):
        distribution=torch.distributions.Categorical(logits=logits)
        choices=distribution.sample((16,)).T
        sampled=rewards.gather(1,choices)
        advantages=torch.stack([group_advantages(row) for row in sampled])
        logp=logits.log_softmax(-1).gather(1,choices)
        loss=-(logp*advantages).mean()
        optimizer.zero_grad();loss.backward();optimizer.step()
    after=(logits.softmax(-1)*rewards).sum(-1).mean().item()
    assert after>before+.05
    print(json.dumps(dict(policy='per-task categorical; NOT LLM',tasks=16,
        initial_expected_reward=before,trained_expected_reward=after,
        enumerated_best=rewards.max(-1).values.mean().item()),indent=2))

if __name__=='__main__':main()
