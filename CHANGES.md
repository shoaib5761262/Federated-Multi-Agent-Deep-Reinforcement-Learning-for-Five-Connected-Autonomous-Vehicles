# What changed from the original script, and why

The original script (`original/fed_madrl_original.py`) ran, but its results could not be trusted.
Each problem below was checked by running the original code.

| # | Problem in the original | Effect | Fix in `fed_madrl.py` |
| --- | --- | --- | --- |
| 1 | Sensor readings were random numbers between 50 and 100 m, unrelated to any obstacle | A collision could never happen: collision rate was always 0% and "success rate" always 100% | Real obstacles and walls; 16 ray-cast range sensors measure the true distance to obstacles, walls and other vehicles |
| 2 | "Success" was counted as "no collision", not "goal reached" | The metric measured nothing | Each vehicle's outcome is recorded as goal, collision (obstacle, vehicle or wall) or timeout |
| 3 | Each vehicle trained in its own separate environment | No interaction between vehicles, so not multi-agent | All five vehicles drive at the same time in one shared area; they sense and can collide with each other |
| 4 | The DQN update ignored the action taken: all three outputs were set to the same target, and actions were the tanh of Q-values | Not Q-learning; the network learned a value estimate, not a policy | Nine discrete actions (accelerate / keep / brake x left / straight / right); Double DQN updates Q(s, a) of the action actually taken, with a Huber loss and a target network |
| 5 | Steering limit given in degrees but used as radians | Heading could change by tens of radians per step | Yaw rate in rad/s (max 0.8 rad/s), time step 0.2 s |
| 6 | Evaluation loop had no step limit | Could run forever if a vehicle stopped | Every episode ends after at most 250 steps (timeout) |
| 7 | `save_model` saved vehicle 0's local model | The saved file was not the federated global model | Saves the global FedAvg (or DP-FedAvg) model |
| 8 | BatchNorm and Dropout inside the Q-network | Noisy Q-targets; FedAvg averaged batch statistics | Plain two-layer MLP (128-128) |
| 9 | FedAvg gave every vehicle equal weight | Ignored how much data each vehicle collected | FedAvg weighted by the number of new samples per vehicle |
| 10 | `model.predict` and `model.fit` called at every step (about 166 ms per step) | About 2 hours for 20 rounds | Compiled `tf.function` training step; the full experiment (9 training runs) takes about 15 minutes on a CPU |
| 11 | Evaluated on freshly random scenarios, one seed, no baseline | No way to tell if learning helped | Fixed unseen test scenarios, separate validation scenarios for checkpoint selection, 3 seeds, and a random-policy baseline |
| 12 | `input_dim` argument (deprecated in Keras 3) | Warning on Colab | `keras.Input` layer |

New in this version:

* **Local-only baseline**: the same vehicles learning without any federation, to measure what FedAvg adds.
* **DP-FedAvg option**: each vehicle's update is clipped and Gaussian noise is added to the average, to show the cost of privacy-style protection. No formal privacy budget (epsilon) is computed.
* **Colab notebook** that runs end to end and downloads the results as a zip file.
