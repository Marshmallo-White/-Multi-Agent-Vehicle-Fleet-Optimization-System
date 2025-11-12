

# Multi-Agent Vehicle Fleet Optimization System

## Overview

This project is an advanced **Multi-Agent Reinforcement Learning (MARL) system for optimizing a fleet of taxis** in a simulated city environment. The primary objective is to efficiently pick up and deliver passengers while minimizing the total travel distance and optimizing fleet-wide performance. This system leverages both classical algorithmic and modern reinforcement learning-based approaches to simulate and control vehicle agents in a dynamic, grid-based city layout.

## Features

- **Multi-Agent Simulation:** Simulates a city environment with roads, buildings, multiple taxi agents, and passengers.
- **Reinforcement Learning Control:** Utilizes the Multi-Agent Deep Deterministic Policy Gradient (MADDPG) algorithm for decentralized taxi control.
- **Seamless Mode Switching:** Choose between classical algorithmic taxi dispatch or advanced RL-based control.
- **Interactive/Accelerated Training:** Supports both interactive visualization and high-speed accelerated (headless) training for RL.
- **Extensible Codebase:** Modular structure for easy modification and experimentation.

## File Structure

- `main.py`: Entry-point for project; provides menu to select simulation mode.
- `simulation.py`: Classical algorithmic simulation logic.
- `simulation_rl.py`: RL-based simulation and training loop.
- `taxi_agent.py`: Classical taxi agent logic.
- `taxi_agent_rl.py`: RL-enabled taxi agent, state/action/reward functions.
- `maddpg.py`: Core implementation of the MADDPG RL algorithm.
- `passenger_agent.py`: Handles passenger creation and assignment.
- `city_grid.py`: Defines environment layout, roads, and city grid.
- `reset_models.py`: Utility functions for model checkpoint resets.
- `requirements.txt`: Python dependencies.
- `RL_IMPLEMENTATION_DETAILS.txt`: Technical explanation of the RL system.

## Installation

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/Marshmallo-White/-Multi-Agent-Vehicle-Fleet-Optimization-System.git
   cd -Multi-Agent-Vehicle-Fleet-Optimization-System
   ```

2. **Install Dependencies:**
   Ensure you have Python 3.8+ installed. Then run:
   ```bash
   pip install -r requirements.txt
   ```

   Required packages:
   - pygame 2.5.2
   - numpy 1.26.0

   *(The code will also use PyTorch for RL—ensure it is installed for RL mode and GPU acceleration.)*

## How to Run

### Starting the Simulation

You can run either the classical algorithmic simulation or the RL-based version. There are two main interfaces:

#### 1. Interactive Menu

Simply run:

```bash
python main.py
```

A **GUI menu** will let you select:
- **Algorithmic Mode** (classical dispatch)
- **Reinforcement Learning (RL) Mode** (uses MARL agents)

#### 2. Command-Line Arguments

- **Algorithmic:**  
  ```bash
  python main.py algo
  ```
- **Reinforcement Learning (RL):**  
  ```bash
  python main.py rl
  ```
- **Accelerated RL Training (fastest, minimal GUI):**  
  ```bash
  python main.py fast
  ```

#### RL Training Modes

- **Interactive Mode (`rl`):** Visualizes the simulation while RL agents train.
- **Accelerated Mode (`fast`):** Runs training at maximum speed using GPU (no/few visuals), optimized for research/training.

## Expected Output and Evaluation

- **Algorithmic Mode:** Taxis behave according to classic dispatch logic. Results in predictable, reasonable routing.
- **RL Mode:** Taxis learn optimal policies over many simulated episodes. Over time, expect improved passenger pickup rates, reduced travel distances, and emergent taxi behaviors.
- **Progress:** RL model saves checkpoints automatically during training. On startup, the system attempts to load the latest checkpoint to resume or evaluate performance.

## System Requirements and Notes

- **Hardware:** For large or accelerated RL runs, a CUDA-capable GPU is strongly recommended.
- **Software:** Works cross-platform on Windows, macOS, and Linux. GUI requires display (pygame).
- **Extensibility:** The modular structure allows for plugging in new algorithms, new map layouts, and modified agent behaviors.

## File References

For further details, see:
- `RL_IMPLEMENTATION_DETAILS.txt` — Deep dive into RL architecture and implementation.
- `taxi_agent_rl.py`, `simulation_rl.py`, `maddpg.py` — RL code modules.
- `city_grid.py`, `passenger_agent.py`, `taxi_agent.py` — Environment and agent logic.

## Citation

If you use this project for research or educational purposes, please cite accordingly and acknowledge the original author.

***

Just copy-paste all of the above into your README editor on GitHub right now!

[1](https://github.com/Marshmallo-White/-Multi-Agent-Vehicle-Fleet-Optimization-System/edit/main/README.md)
