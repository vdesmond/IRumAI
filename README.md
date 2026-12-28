<div align="center">
  <img src="docs/banner.png" width="800" alt="IRumAI">
  <p><em>Reinforcement learning for Indian Rummy.</em></p>
  <p><a href="https://arxiv.org/abs/2606.21975"><img src="https://img.shields.io/badge/arXiv-2606.21975-b31b1b.svg" alt="arXiv:2606.21975"></a></p>
</div>

**IRumAI** (Indian Rummy AI) is the first RL agent for 13-card Indian Rummy. It uses PPO with a dual-branch convolutional policy, meld-aware observation encoding, and deadwood-driven reward shaping to learn competitive play without any explicit search at inference time.

- **Beats search-based agents it never trained against**, including a 53.9% win rate against the strongest one
- **0.33 ms per action** on a single CPU core, over 7,000× faster than those agents
- **Small**, at about 580K parameters

## Results

Mean win rate over 5,000 games per opponent (1,000 games on each of five seeds), and the time each opponent takes per action:

| Opponent | IRumAI win rate | Opponent latency |
| --- | ---: | ---: |
| RandomAgent | 99.8% | 0.05 ms |
| MinScoreAgent | 66.9% | 26 ms |
| MinScoreOppAgent | 68.5% | 40 ms |
| MinDistAgent * | 57.2% | 2403 ms |
| MinDistScoreAgent * | 55.7% | 2394 ms |
| MinDistOppAgent * | 53.9% | 2426 ms |

\* Search-based, and not seen during RL training.

The [paper](https://arxiv.org/abs/2606.21975) has the full results, ablations and a look at how the network models the opponent's hidden hand.

## Installation

```bash
git clone https://github.com/vdesmond/irumai.git
cd irumai
uv sync
```

For training (requires CUDA):

```bash
uv sync --group train
```

## Quick start

```python
from meldmaster.env import RummyEnv
from meldmaster.agents import RandomAgent, MinScoreOppAgent

env = RummyEnv(seed=42)
env.reset()

agents = {"player_0": MinScoreOppAgent(), "player_1": RandomAgent(seed=0)}

while not all(env.terminations.values()):
    agent = env.agent_selection
    obs = env.observe(agent)
    action = agents[agent].act(obs)
    env.step(action)

print(env.rewards)
```

## Training

```bash
# PPO training with BC warm-start
PYTHONPATH=. uv run --group train python examples/train.py --n-envs 128 --updates 10000

# resume from checkpoint
PYTHONPATH=. uv run --group train python examples/train.py --resume checkpoints/rummy_final.pt
```

## Evaluation

```bash
# heuristic baseline tournament
PYTHONPATH=. uv run python examples/tournament.py

# evaluate checkpoints against all baselines
PYTHONPATH=. uv run python examples/evaluate_baselines.py --games 1000 --csv evals/results.csv
```

## Citation

```bibtex
@misc{mohan2026irumai,
  title         = {{IRumAI}: Reinforcement Learning for {I}ndian Rummy},
  author        = {Mohan, Vignesh},
  year          = {2026},
  eprint        = {2606.21975},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2606.21975}
}
```
