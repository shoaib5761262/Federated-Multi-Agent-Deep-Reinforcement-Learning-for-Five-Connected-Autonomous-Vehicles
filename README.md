# Federated Multi-Agent Deep Reinforcement Learning for Connected Autonomous Vehicles

Five electric connected autonomous vehicles drive at the same time in one shared area with obstacles.
Each vehicle learns its own driving policy with a **Double Deep Q-Network (DQN)** from its own experience.
A federated server never sees that experience: after every round it only averages the vehicles'
network weights (**FedAvg**) and sends the average back. An optional **DP-FedAvg** mode clips each
vehicle's update and adds Gaussian noise, to show the cost of privacy-style protection.

## Run it in Google Colab

1. Open `Fed_MADRL_5_Vehicles_Colab.ipynb` in Colab (File > Upload notebook, or open it from GitHub).
2. A CPU runtime is enough; the networks are small.
3. Runtime > Run all. The full experiment (3 set-ups x 3 seeds) takes about 15 minutes.
   Set `QUICK_RUN = True` in the second cell for a short demonstration run of a few minutes.
4. The last cell downloads `fed_madrl_results.zip` with the figures, metrics and saved models.

To run outside Colab: `pip install -r requirements.txt` and `python fed_madrl.py`.

## What is compared

| Set-up | What is shared between vehicles |
| --- | --- |
| FedAvg | network weights, averaged every round (weighted by each vehicle's new samples) |
| DP-FedAvg | each vehicle's update clipped to norm 1.0, Gaussian noise added to the average (noise multiplier 0.02) |
| Local only | nothing: each vehicle learns alone |
| Random | no learning: random actions |

Every set-up is trained for 60 rounds (3 shared episodes per round) with 3 seeds. The checkpoint with the
best success on 20 validation scenarios is kept, and all set-ups are then tested on the same 40 unseen
test scenarios (200 vehicle-episodes per seed).

## Results (3 seeds, 600 test vehicle-episodes per set-up)

| Set-up | Reached goal | Hit obstacle | Hit another vehicle | Hit wall | Timeout |
| --- | --- | --- | --- | --- | --- |
| FedAvg | **74.0% ± 2.7** | 3.5% | 21.0% | 0.5% | 1.0% |
| DP-FedAvg | 71.8% ± 5.1 | 7.5% | 20.7% | 0.0% | 0.0% |
| Local only | 68.7% ± 1.5 | 17.7% | 13.7% | 0.0% | 0.0% |
| Random | 1.5% | 30.0% | 13.0% | 42.5% | 13.0% |

* **Federation speeds up learning.** After 5 rounds, 66% of vehicles reached their goal with FedAvg on the
  validation scenarios, against 35% for vehicles learning alone.
* **FedAvg ends best.** Every FedAvg seed (71.0%, 77.5%, 73.5%) beat every local-only seed (66.5%, 69.5%, 70.0%).
* **Collisions change kind.** FedAvg cut obstacle collisions from 17.7% to 3.5%, but more of its failures are
  vehicle-to-vehicle collisions (21.0% against 13.7%).
* **Privacy-style noise costs a little.** DP-FedAvg reached 71.8% with more variation between seeds, and learned
  more slowly at first because clipping limits the large early updates.

Exact numbers will differ slightly on another machine or TensorFlow version.

![Learning curve](results/fig1_success_vs_round.png)
![Final outcomes](results/fig2_final_outcomes.png)
![Example trajectories](results/fig4_example_trajectories.png)

## Repository contents

| File | What it is |
| --- | --- |
| `fed_madrl.py` | The full code as a Python script (cells marked with `# %%`) |
| `Fed_MADRL_5_Vehicles_Colab.ipynb` | The same code as a Colab notebook |
| `results/` | Figures, `metrics.json` (all numbers and learning curves) and the saved global models |
| `CHANGES.md` | Problems found in the first version of the code and how they were fixed |
| `original/fed_madrl_original.py` | The first version, kept for reference |
| `requirements.txt` | Python packages |

## Method in brief

* **Environment**: 100 m x 100 m area, 8 round obstacles (radius 4 m), 5 vehicles (radius 1.5 m), each with its own goal at least 40 m away.
  Simple kinematic model, 0.2 s time step, up to 250 steps per episode.
* **Observation (20 values)**: 16 range sensors (walls, obstacles and other vehicles, 20 m range), speed, direction and distance to the goal.
* **Actions (9)**: accelerate, keep speed or brake, combined with turn left, go straight or turn right.
* **Reward**: progress towards the goal, +20 for reaching it, -20 for a collision, a small cost per step and near obstacles.
* **Learner**: Double DQN, 128-128 MLP, Adam (learning rate 0.0005), Huber loss, replay buffer of 30,000, target network every 400 updates, epsilon from 1.0 to 0.05 over 30 rounds.

## Limitations

* A simplified 2-D simulator, not real vehicle dynamics or sensors.
* All vehicles see the same kind of scenarios; federated learning usually matters more when vehicles' data differ.
* Three seeds only; the differences between FedAvg, DP-FedAvg and local learning are a few percentage points.
* DP-FedAvg here has no formal privacy accounting (no epsilon is computed).
* Communication cost and delay between vehicles and the server are not modelled.

## Author

Muhammad Shoaib, Electronics Engineer, Fatima Jinnah Women University, Rawalpindi, Pakistan.
