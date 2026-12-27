<div align="center">

<img src="assets/ai%20plays%20snake%20logo.png" alt="AI Plays Snake logo" width="260">

# AI Plays Snake

### Teaching an Artificially Intelligent Agent to Play Snake through Deep Reinforcement Learning

**Python · PyTorch · Deep Q-Learning · Pygame**

*Project by Harshita Nagasubramanian*

[Watch the learning progression](outputs/animations/learning%20progression.mp4) · [Watch the score-61 showcase](outputs/animations/best%20gameplay.mp4) · [Explore the official notebook](ai-plays-snake.ipynb)

</div>

---

## Overview

Can an AI agent learn to navigate a grid, collect food, avoid collisions, and improve its own decision-making without being explicitly taught how to play?

**AI Plays Snake** investigates this question by training a Deep Q-Network (DQN) to play a custom-built version of Snake using reinforcement learning. Instead of following a predefined strategy, the agent develops a policy through environmental interactions, rewards, exploration, and experience replay.

The project covers the complete reinforcement learning workflow, from environment design and neural network implementation to training, checkpoint selection, reproducible evaluation, and arcade-style gameplay visualization.

## Comparative Gameplay

<div align="center">

https://github.com/user-attachments/assets/f58948a8-98fe-40a4-9392-def62d22008a

*Untrained, Early, Intermediate, and Final Gameplays Compared*

</div>

## Results at a Glance

| Metric | Result |
|---|---:|
| Training episodes | 25,000 |
| Original training duration | 63.9 minutes |
| Model checkpoints | 12 |
| Selected checkpoint | Episode 12,500 |
| Highest training score | 50 |
| Highest reproducible showcase score | 61 |
| Selected agent's independent mean score | 31.34 |
| Selected agent's independent mean survival steps | 381.6 |
| Controlled checkpoint evaluation games | 480 |
| Independent evaluation games | 200 |

<div align="center">
<img src="outputs/figures/08%20-%20selected%20vs%20final%20checkpoint.png" alt="Selected checkpoint compared with the final checkpoint across 50 independent paired games" width="100%">
</div>

Interestingly, the model trained for 12,500 episodes outperformed the model trained for 25,000 episodes. Across 50 previously unseen environment seeds, its average score was **23.1% higher**, winning 29 of the 50 paired games.

This highlights a central finding of the project: more training does not necessarily produce a better policy, and checkpoint selection should be based on evaluation rather than training duration alone.

## Watch It Learn

The gameplay recordings demonstrate how the agent's behaviour changes throughout training. Four representative recordings use the same environment seed, while a separate recording showcases the selected model's peak performance.

| Learning stage | Training episodes | Recorded score | Gameplay |
|---|---:|---:|---|
| Untrained | 0 | 0 | [Watch](outputs/animations/untrained%20gameplay.mp4) |
| Early | 1,250 | 25 | [Watch](outputs/animations/early%20gameplay.mp4) |
| Intermediate | 12,500 | 34 | [Watch](outputs/animations/intermediate%20gameplay.mp4) |
| Final | 25,000 | 26 | [Watch](outputs/animations/final%20gameplay.mp4) |
| Best showcase | 12,500 | **61** | [Watch](outputs/animations/best%20gameplay.mp4) |

**[Watch the four-stage synchronized comparison](outputs/animations/learning%20progression.mp4)**

The representative recordings use seed 2047. The peak showcase uses seed 2030 and is not intended to represent the agent's average performance. Videos are stored as external MP4 files to keep the notebook lightweight.

## Methodology

### Build the Environment

A custom 15 × 15 Snake environment provides the game mechanics, collision detection, food generation, scoring, and episode termination. The snake starts with a fixed position, direction, and length.

Rather than observing the complete board, the agent receives an 11-dimensional binary observation vector:

- Three features describing immediate collision risks.
- Four features describing the current movement direction.
- Four features describing the relative position of food.

The action space consists of three relative actions: move straight, turn left, and turn right.

| Event | Reward |
|---|---:|
| Collect food | +10 |
| Collision | −10 |
| Ordinary movement | 0 |

An episode also terminates after 225 consecutive steps without collecting food or when the board is completed.

<div align="center">
<img src="outputs/figures/01%20-%20agent%20perception.png" alt="Visualization of how the Snake board is converted into an 11-feature observation" width="100%">
</div>

### Teach the Agent

The agent uses a fully connected Deep Q-Network with an online network, a periodically synchronized target network, experience replay, and epsilon-greedy exploration.

| Configuration | Value |
|---|---|
| Network architecture | 11 inputs → 128 hidden units (ReLU) → 3 action values |
| Trainable parameters | 1,923 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Discount factor (γ) | 0.99 |
| Loss function | Huber loss |
| Replay buffer capacity | 50,000 transitions |
| Replay warm-up | 1,000 transitions |
| Batch size | 64 |
| Exploration rate | 1.0 → 0.05 |
| Exploration decay | 0.995 per episode |
| Training device | CPU |

Training begins with 5,000 episodes and continues in eight batches of 2,500 episodes, preserving 12 checkpoints from the untrained model to episode 25,000.

<div align="center">
<img src="outputs/figures/fig%2003%20-%20training%20score%20progression.png" alt="Training scores, rolling average and cumulative maximum over 25,000 episodes" width="100%">
</div>

### Watch It Learn

All 12 saved checkpoints are compared across the same 40 environment seeds using greedy policies, without exploration or additional optimization. Episode 12,500 achieves the highest mean score of 31.875 and is selected for the independent final evaluation.

<div align="center">
<img src="outputs/figures/fig%2005%20-%20checkpoint%20performance.png" alt="Controlled evaluation of all twelve model checkpoints" width="100%">
</div>

## Independent Evaluation

To separate checkpoint selection from final performance assessment, four policies are evaluated across a new set of 50 shared environment seeds.

| Policy | Mean score | Highest score | Mean survival steps |
|---|---:|---:|---:|
| Uniform random | 0.12 | 1 | 39.7 |
| Untrained DQN | 0.40 | 2 | 171.3 |
| **Selected DQN — episode 12,500** | **31.34** | 50 | **381.6** |
| Final DQN — episode 25,000 | 25.46 | **51** | 290.3 |

<div align="center">
<img src="outputs/figures/07%20-%20independent%20policy%20comparison.png" alt="Independent comparison of random, untrained, selected and final policies" width="100%">
</div>

The selected agent substantially outperformed the random and untrained baselines, while self-collisions became the dominant failure mode as the snake grew longer.

The score of 61 belongs to the separate checkpoint-evaluation showcase, rather than the independent evaluation. Although the final checkpoint achieved a slightly higher individual maximum in the independent test, the selected checkpoint performed better on average.

## Analytical Figures

The project uses a custom Retro Arcade visual identity, combining a cream checkerboard background, maroon and teal accents, centered figure titles, and consistent project branding.

| Figure | Analysis |
|---|---|
| [Fig 1 — Agent Perception](outputs/figures/01%20-%20agent%20perception.png) | Environment and observation representation |
| [Fig 2 — Before the Learning Begins](outputs/figures/02%20-%20random%20policy%20baseline.png) | Preliminary random-policy baseline |
| [Fig 3 — Watch It Learn](outputs/figures/fig%2003%20-%20training%20score%20progression.png) | Training score progression |
| [Fig 4 — Inside the Learning Process](outputs/figures/fig%2004%20-%20learning%20dynamics.png) | Exploration, loss, rewards and survival |
| [Fig 5 — More Isn't Always Better](outputs/figures/fig%2005%20-%20checkpoint%20performance.png) | Controlled checkpoint comparison |
| [Fig 6 — After the Learning Ends](outputs/figures/06%20-%20trained%20policy%20performance.png) | Selected policy performance |
| [Fig 7 — How Far Has It Come?](outputs/figures/07%20-%20independent%20policy%20comparison.png) | Independent policy comparison |
| [Fig 8 — More Training, Better Performance?](outputs/figures/08%20-%20selected%20vs%20final%20checkpoint.png) | Paired selected-versus-final comparison |

## Project Structure

```text
ai-plays-snake/
├── ai-plays-snake.ipynb       # official project notebook
├── README.md
├── assets/                   # project logos and chart background
├── learning modules/         # reinforcement learning study notes
├── models/                   # 12 saved PyTorch checkpoints
├── outputs/
│   ├── animations/           # 6 MP4 recordings and selection metadata
│   ├── figures/              # 8 high-resolution analytical figures
│   ├── training metrics.csv
│   ├── evaluation metrics.csv
│   ├── checkpoint reevaluation.csv
│   ├── checkpoint reevaluation trials.csv
│   ├── final evaluation summary.csv
│   └── final evaluation trials.csv
├── playground.ipynb          # exploratory learning experiments
└── project-proposal.md       # original project scope
```

The official notebook is self-contained with the saved artifacts and contains 71 code cells, including final validation checks.

## Getting Started

1. Clone or download the repository and open the project folder in VS Code or Jupyter.
2. Use a Python environment with the required libraries installed:

   ```bash
   python -m pip install numpy pandas matplotlib matplotlib-inline torch pygame Pillow imageio imageio-ffmpeg ipython ipykernel
   ```

   If a pinned `requirements.txt` is provided, install from that file instead.

3. Open [ai-plays-snake.ipynb](ai-plays-snake.ipynb), select the Python kernel, and use the project root as the working directory.
4. Ensure the execution controls in the first code cell remain disabled:

   ```python
   RUN_TRAINING=False
   REBUILD_EVALUATIONS=False
   REBUILD_VIDEOS=False
   REBUILD_FIGURES=False
   ```

5. Select **Run All** to reproduce the completed experiment.

By default, historical training logs are reconstructed from the saved metrics, existing checkpoints and evaluation files are loaded, figures are displayed, and gameplay recordings are reused. Lightweight benchmarks and validation tests run automatically. The original 64-minute training process is not repeated.

To play Snake manually or watch the selected agent in a live Pygame window, uncomment the relevant gameplay call in the notebook and execute that cell individually. Close the window before continuing notebook execution.

## Reproducibility and Validation

The notebook was successfully executed from a fresh kernel, and all 37 required project artifacts passed the implemented availability, inference, consistency, or media-readability checks.

The controlled evaluation and gameplay recordings are reproducible using the saved models and fixed environment seeds. The original preliminary monitoring results are retained as historical records and are not used to select the best checkpoint.

Retraining from scratch is not guaranteed to produce identical weights or results because the original training experiment did not persist all random generator states or replay-buffer contents. The default execution mode is intended to reproduce the completed experiment rather than start a new training run.

## Limitations and Future Directions

The compact observation space is efficient but does not describe the entire board or provide explicit long-range path planning. This limits the agent's ability to avoid trapping itself as its body grows.

Potential extensions include richer spatial observations, Double DQN, prioritized experience replay, alternative reward structures, and evaluation across multiple independently trained agents. These were intentionally kept outside the scope of this mini-project.

## Tools and Technologies

**Python** · **PyTorch** · **NumPy** · **Pandas** · **Matplotlib** · **Pygame** · **ImageIO** · **Pillow** · **Jupyter Notebook**

---

