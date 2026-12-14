# %% [markdown]
# # Federated Multi-Agent Deep Reinforcement Learning for Connected Autonomous Vehicles
#
# Five electric connected autonomous vehicles drive in **one shared area** with obstacles.
# Each vehicle learns its own driving policy with a **Double Deep Q-Network (DQN)** from its own
# experience. A federated server never sees that experience: after every round it only averages
# the vehicles' network weights (**FedAvg**) and sends the average back.
#
# The notebook compares four set-ups on the same test scenarios:
#
# | Set-up | What is shared between vehicles |
# | --- | --- |
# | `fedavg` | network weights, averaged every round |
# | `dp_fedavg` | clipped weight updates with added Gaussian noise (privacy-style protection) |
# | `local` | nothing: each vehicle learns alone |
# | `random` | no learning: random actions (lower bound) |
#
# Run all cells from top to bottom (Runtime > Run all). With `QUICK_RUN = True` the whole
# notebook takes a few minutes; with `QUICK_RUN = False` it runs the full experiment.

# %%
import os, json, time, random, math, zipfile
from dataclasses import dataclass, asdict
from typing import List, Dict, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
import keras
tf.get_logger().setLevel("ERROR")
import matplotlib
import matplotlib.pyplot as plt

print("TensorFlow", tf.__version__, "| Keras", keras.__version__,
      "| GPU:", bool(tf.config.list_physical_devices("GPU")))

QUICK_RUN = False          # True: short demo run; False: full experiment
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


# %% [markdown]
# ## 1. Configuration

# %%
@dataclass
class Config:
    # Shared driving area
    num_vehicles: int = 5
    world_size: float = 100.0        # square area, metres (-50 .. +50)
    num_obstacles: int = 8
    obstacle_radius: float = 4.0     # m
    vehicle_radius: float = 1.5      # m
    goal_radius: float = 3.0         # m
    min_start_goal_distance: float = 40.0
    dt: float = 0.2                  # seconds per step
    max_speed: float = 8.0           # m/s
    max_accel: float = 2.0           # m/s^2
    max_yaw_rate: float = 0.8        # rad/s
    num_rays: int = 16               # range sensors around the vehicle (every 22.5 degrees)
    sensor_range: float = 20.0       # m
    max_steps: int = 250             # per episode (50 s)
    # Double DQN
    hidden: int = 128
    lr: float = 5e-4
    gamma: float = 0.98
    batch_size: int = 64
    buffer_size: int = 30000
    learning_starts: int = 500
    train_every: int = 2
    target_update_steps: int = 400
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_rounds: int = 30
    # Federated learning
    rounds: int = 60
    episodes_per_round: int = 3
    eval_every: int = 5
    eval_episodes: int = 20
    final_eval_episodes: int = 40
    # DP-FedAvg (clip each vehicle's update, then add Gaussian noise to the average)
    dp_clip: float = 1.0
    dp_noise_multiplier: float = 0.02


# Discrete actions: (acceleration, steering), each in {-1, 0, +1}
ACTIONS = [(a, s) for a in (-1, 0, 1) for s in (-1, 0, 1)]
N_ACTIONS = len(ACTIONS)
OUTCOME_NAMES = {1: "goal", 2: "collision", 3: "timeout"}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


# %% [markdown]
# ## 2. Shared multi-vehicle environment
#
# All five vehicles move at the same time in one area with walls and round obstacles.
# Each vehicle sees 16 range sensors (walls, obstacles **and other vehicles**), its speed,
# and the direction and distance to its own goal. A vehicle's episode ends when it
# reaches its goal, collides, or runs out of time.

# %%
class MultiVehicleEnv:
    @staticmethod
    def obs_dim(cfg: Config) -> int:
        return cfg.num_rays + 4   # range sensors + speed + goal bearing (cos, sin) + goal distance

    def __init__(self, cfg: Config, seed: int = 0):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.half = cfg.world_size / 2
        self.ray_angles = np.linspace(0, 2 * np.pi, cfg.num_rays, endpoint=False)

    # ---------- scenario generation ----------
    def _free_point(self, avoid: List[np.ndarray], clearance: float) -> np.ndarray:
        margin = 6.0
        for _ in range(2000):
            p = self.rng.uniform(-self.half + margin, self.half - margin, 2)
            if all(np.linalg.norm(p - q) > clearance for q in avoid):
                return p
        return p

    def reset(self, seed: int = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        c = self.cfg
        self.obstacles = np.array([self._free_point([], 0) for _ in range(c.num_obstacles)])
        obs_pts = list(self.obstacles)
        starts, goals = [], []
        for _ in range(c.num_vehicles):
            s = self._free_point(obs_pts + starts, c.obstacle_radius + 6.0)
            for _ in range(500):
                g = self._free_point(obs_pts + goals, c.obstacle_radius + 5.0)
                if np.linalg.norm(g - s) >= c.min_start_goal_distance:
                    break
            starts.append(s)
            goals.append(g)
        self.pos = np.array(starts, dtype=np.float64)
        self.goal = np.array(goals, dtype=np.float64)
        to_goal = self.goal - self.pos
        self.heading = np.arctan2(to_goal[:, 1], to_goal[:, 0]) + self.rng.uniform(-np.pi / 2, np.pi / 2, c.num_vehicles)
        self.speed = np.zeros(c.num_vehicles)
        self.active = np.ones(c.num_vehicles, dtype=bool)
        self.outcome = np.zeros(c.num_vehicles, dtype=int)
        self.collision_kind = [""] * c.num_vehicles
        self.steps = 0
        self.dist = np.linalg.norm(self.goal - self.pos, axis=1)
        self.paths = [[p.copy()] for p in self.pos]
        return self.observe()

    # ---------- sensing ----------
    def _ray_distances(self, i: int) -> np.ndarray:
        c, half = self.cfg, self.half
        p = self.pos[i]
        angles = self.heading[i] + self.ray_angles
        u = np.stack([np.cos(angles), np.sin(angles)], axis=1)            # (R, 2)
        # walls
        with np.errstate(divide="ignore", invalid="ignore"):
            tx = np.where(u[:, 0] > 0, (half - p[0]) / u[:, 0], np.where(u[:, 0] < 0, (-half - p[0]) / u[:, 0], np.inf))
            ty = np.where(u[:, 1] > 0, (half - p[1]) / u[:, 1], np.where(u[:, 1] < 0, (-half - p[1]) / u[:, 1], np.inf))
        best = np.minimum(tx, ty)
        # circles: obstacles and other active vehicles
        others = [j for j in range(c.num_vehicles) if j != i and self.active[j]]
        centres = np.concatenate([self.obstacles, self.pos[others]]) if others else self.obstacles
        radii = np.concatenate([np.full(len(self.obstacles), c.obstacle_radius),
                                np.full(len(others), c.vehicle_radius)])
        f = p[None, :] - centres                                          # (C, 2)
        b = u @ f.T                                                       # (R, C)
        cc = np.sum(f * f, axis=1) - radii ** 2                           # (C,)
        disc = b ** 2 - cc[None, :]
        t = -b - np.sqrt(np.maximum(disc, 0))
        t = np.where((disc >= 0) & (t >= 0), t, np.inf)
        best = np.minimum(best, t.min(axis=1))
        return np.clip(best / c.sensor_range, 0.0, 1.0)

    def observe(self) -> np.ndarray:
        c = self.cfg
        R = c.num_rays
        obs = np.zeros((c.num_vehicles, self.obs_dim(c)), dtype=np.float32)
        for i in range(c.num_vehicles):
            d = self.goal[i] - self.pos[i]
            bearing = np.arctan2(d[1], d[0]) - self.heading[i]
            obs[i, :R] = self._ray_distances(i)
            obs[i, R] = self.speed[i] / c.max_speed
            obs[i, R + 1] = np.cos(bearing)
            obs[i, R + 2] = np.sin(bearing)
            obs[i, R + 3] = min(np.linalg.norm(d) / c.world_size, 1.0)
        return obs

    # ---------- dynamics and reward ----------
    def step(self, actions: List[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        c = self.cfg
        was_active = self.active.copy()
        rewards = np.zeros(c.num_vehicles, dtype=np.float32)
        for i in np.where(was_active)[0]:
            acc, steer = ACTIONS[actions[i]]
            self.speed[i] = np.clip(self.speed[i] + acc * c.max_accel * c.dt, 0.0, c.max_speed)
            self.heading[i] = (self.heading[i] + steer * c.max_yaw_rate * c.dt + np.pi) % (2 * np.pi) - np.pi
            self.pos[i] += self.speed[i] * c.dt * np.array([np.cos(self.heading[i]), np.sin(self.heading[i])])
            self.paths[i].append(self.pos[i].copy())
        self.steps += 1

        new_dist = np.linalg.norm(self.goal - self.pos, axis=1)
        for i in np.where(was_active)[0]:
            rewards[i] += (self.dist[i] - new_dist[i]) - 0.05            # progress minus time cost
            hit_wall = np.any(np.abs(self.pos[i]) > self.half - c.vehicle_radius)
            hit_obstacle = np.any(np.linalg.norm(self.obstacles - self.pos[i], axis=1) < c.obstacle_radius + c.vehicle_radius)
            hit_vehicle = any(np.linalg.norm(self.pos[j] - self.pos[i]) < 2 * c.vehicle_radius
                              for j in np.where(was_active)[0] if j != i)
            if hit_wall or hit_obstacle or hit_vehicle:
                rewards[i] -= 20.0
                self.outcome[i] = 2
                self.collision_kind[i] = "vehicle" if hit_vehicle else ("obstacle" if hit_obstacle else "wall")
            elif new_dist[i] < c.goal_radius:
                rewards[i] += 20.0
                self.outcome[i] = 1
            elif self.steps >= c.max_steps:
                self.outcome[i] = 3
        self.dist = new_dist
        self.active = was_active & (self.outcome == 0)
        obs = self.observe()
        near = obs[:, :c.num_rays].min(axis=1) < 0.15                     # closer than 3 m
        rewards[was_active & near & self.active] -= 0.1
        dones = was_active & ~self.active
        return obs, rewards, dones


# %% [markdown]
# ## 3. Double DQN agent (one per vehicle)

# %%
class ReplayBuffer:
    def __init__(self, size: int, obs_dim: int, seed: int):
        self.s = np.zeros((size, obs_dim), np.float32)
        self.a = np.zeros(size, np.int32)
        self.r = np.zeros(size, np.float32)
        self.s2 = np.zeros((size, obs_dim), np.float32)
        self.d = np.zeros(size, np.float32)
        self.size, self.ptr, self.n = size, 0, 0
        self.rng = np.random.default_rng(seed)

    def add(self, s, a, r, s2, d):
        self.s[self.ptr], self.a[self.ptr], self.r[self.ptr] = s, a, r
        self.s2[self.ptr], self.d[self.ptr] = s2, d
        self.ptr = (self.ptr + 1) % self.size
        self.n = min(self.n + 1, self.size)

    def sample(self, k: int):
        idx = self.rng.integers(0, self.n, k)
        return self.s[idx], self.a[idx], self.r[idx], self.s2[idx], self.d[idx]


def build_q_network(obs_dim: int, hidden: int, seed: int) -> keras.Model:
    init = lambda k: keras.initializers.GlorotUniform(seed=seed * 10 + k)
    inp = keras.Input(shape=(obs_dim,))
    x = keras.layers.Dense(hidden, activation="relu", kernel_initializer=init(1))(inp)
    x = keras.layers.Dense(hidden, activation="relu", kernel_initializer=init(2))(x)
    out = keras.layers.Dense(N_ACTIONS, kernel_initializer=init(3))(x)
    return keras.Model(inp, out)


class DQNAgent:
    """One vehicle's learner. Its replay buffer (its driving data) never leaves the vehicle."""

    def __init__(self, cfg: Config, agent_id: int, seed: int):
        self.cfg, self.agent_id = cfg, agent_id
        self.q = build_q_network(MultiVehicleEnv.obs_dim(cfg), cfg.hidden, seed)
        self.target = build_q_network(MultiVehicleEnv.obs_dim(cfg), cfg.hidden, seed)
        self.target.set_weights(self.q.get_weights())
        self.opt = keras.optimizers.Adam(learning_rate=cfg.lr)
        self.opt.build(self.q.trainable_variables)
        self.buffer = ReplayBuffer(cfg.buffer_size, MultiVehicleEnv.obs_dim(cfg), seed)
        self.rng = np.random.default_rng(seed + 7)
        self.samples_this_round = 0
        self.grad_steps = 0
        self._q_fn = tf.function(self._q_values, autograph=False)
        self._train_fn = tf.function(self._train_step, autograph=False)

    def _q_values(self, x):
        return self.q(x, training=False)

    def act(self, obs: np.ndarray, eps: float) -> int:
        if self.rng.random() < eps:
            return int(self.rng.integers(N_ACTIONS))
        return int(np.argmax(self._q_fn(obs[None, :])[0]))

    def _train_step(self, s, a, r, s2, d):
        # Double DQN target: the online network picks the next action, the target network scores it
        a_next = tf.argmax(self.q(s2, training=False), axis=1, output_type=tf.int32)
        q_next = tf.gather(self.target(s2, training=False), a_next, batch_dims=1)
        y = r + self.cfg.gamma * (1.0 - d) * q_next
        with tf.GradientTape() as tape:
            q_sa = tf.gather(self.q(s, training=True), a, batch_dims=1)   # Q of the action actually taken
            err = y - q_sa
            loss = tf.reduce_mean(tf.where(tf.abs(err) < 1.0, 0.5 * err ** 2, tf.abs(err) - 0.5))  # Huber
        grads = tape.gradient(loss, self.q.trainable_variables)
        grads, _ = tf.clip_by_global_norm(grads, 10.0)
        self.opt.apply_gradients(zip(grads, self.q.trainable_variables))
        return loss

    def remember(self, s, a, r, s2, d):
        self.buffer.add(s, a, r, s2, d)
        self.samples_this_round += 1

    def train(self):
        if self.buffer.n < self.cfg.learning_starts:
            return None
        s, a, r, s2, d = self.buffer.sample(self.cfg.batch_size)
        loss = self._train_fn(s, a, r, s2, d)
        self.grad_steps += 1
        if self.grad_steps % self.cfg.target_update_steps == 0:
            self.target.set_weights(self.q.get_weights())
        return float(loss)

    def get_weights(self):
        return self.q.get_weights()

    def set_weights(self, weights):
        self.q.set_weights(weights)
        self.target.set_weights(weights)


# %% [markdown]
# ## 4. Federated server: FedAvg and DP-FedAvg
#
# * **FedAvg** averages the vehicles' weights, weighted by how many new samples each collected.
# * **DP-FedAvg** clips each vehicle's *update* (new weights minus global weights) to a maximum
#   norm and adds Gaussian noise to the average, so no single vehicle's update can be read back
#   exactly. This notebook does not compute a formal privacy budget (epsilon); it shows the
#   accuracy cost of this kind of protection.

# %%
def fedavg(client_weights: List[List[np.ndarray]], counts: List[int]) -> List[np.ndarray]:
    w = np.asarray(counts, dtype=np.float64)
    w = w / w.sum() if w.sum() > 0 else np.full(len(counts), 1.0 / len(counts))
    return [sum(wi * cw[k] for wi, cw in zip(w, client_weights)).astype(np.float32)
            for k in range(len(client_weights[0]))]


def dp_fedavg(global_w, client_weights, clip: float, noise_multiplier: float, rng) -> Tuple[List[np.ndarray], List[float]]:
    deltas, norms = [], []
    for cw in client_weights:
        d = [c - g for c, g in zip(cw, global_w)]
        norm = float(np.sqrt(sum(np.sum(x ** 2) for x in d)))
        norms.append(norm)
        scale = min(1.0, clip / (norm + 1e-12))
        deltas.append([x * scale for x in d])
    n = len(client_weights)
    sigma = noise_multiplier * clip / n
    new_w = []
    for k in range(len(global_w)):
        avg = sum(d[k] for d in deltas) / n
        new_w.append((global_w[k] + avg + rng.normal(0.0, sigma, size=avg.shape)).astype(np.float32))
    return new_w, norms


# %% [markdown]
# ## 5. Evaluation on fixed test scenarios

# %%
VAL_SEED_BASE = 50_000     # validation scenarios: used only to pick the best checkpoint
EVAL_SEED_BASE = 100_000   # test scenarios: never used for training or model selection


def run_episode(env: MultiVehicleEnv, policies, eps: float, seed: int, agents_learn=None, train_every: int = 2):
    """Run one shared episode. policies[i] is a DQNAgent or None (random)."""
    obs = env.reset(seed=seed)
    rng = np.random.default_rng(seed + 1)
    returns = np.zeros(env.cfg.num_vehicles)
    step_count = 0
    while env.active.any():
        actions = []
        for i in range(env.cfg.num_vehicles):
            if not env.active[i]:
                actions.append(0)
            elif policies[i] is None:
                actions.append(int(rng.integers(N_ACTIONS)))
            else:
                actions.append(policies[i].act(obs[i], eps))
        was_active = env.active.copy()
        next_obs, rewards, dones = env.step(actions)
        returns += rewards
        if agents_learn is not None:
            for i in np.where(was_active)[0]:
                agents_learn[i].remember(obs[i], actions[i], rewards[i], next_obs[i], float(dones[i] and env.outcome[i] != 3))
            step_count += 1
            if step_count % train_every == 0:
                for i in np.where(was_active)[0]:
                    agents_learn[i].train()
        obs = next_obs
    return returns, env.outcome.copy(), env.steps


def evaluate(cfg: Config, policies, n_episodes: int, seed_base: int = EVAL_SEED_BASE) -> Dict[str, float]:
    env = MultiVehicleEnv(cfg)
    outcomes, returns, goal_steps, kinds = [], [], [], []
    for k in range(n_episodes):
        ret, out, _ = run_episode(env, policies, eps=0.0, seed=seed_base + k)
        outcomes.extend(out.tolist())
        returns.extend(ret.tolist())
        goal_steps.extend([len(p) - 1 for p, o in zip(env.paths, out) if o == 1])
        kinds.extend(env.collision_kind)
    outcomes = np.array(outcomes)
    return {
        "success_rate": float(np.mean(outcomes == 1)),
        "collision_rate": float(np.mean(outcomes == 2)),
        "timeout_rate": float(np.mean(outcomes == 3)),
        "mean_return": float(np.mean(returns)),
        "mean_steps_to_goal": float(np.mean(goal_steps)) if goal_steps else float("nan"),
        "collision_with_obstacle": float(np.mean(np.array(kinds) == "obstacle")),
        "collision_with_vehicle": float(np.mean(np.array(kinds) == "vehicle")),
        "collision_with_wall": float(np.mean(np.array(kinds) == "wall")),
        "vehicle_episodes": int(len(outcomes)),
    }


# %% [markdown]
# ## 6. Federated training loop

# %%
class AutonomousVehicleFleet:
    def __init__(self, cfg: Config, mode: str, seed: int):
        assert mode in ("fedavg", "dp_fedavg", "local")
        self.cfg, self.mode, self.seed = cfg, mode, seed
        set_seed(seed)
        self.agents = [DQNAgent(cfg, i, seed * 100 + i) for i in range(cfg.num_vehicles)]
        if mode != "local":                       # every vehicle starts from the same global model
            self.global_w = self.agents[0].get_weights()
            for a in self.agents:
                a.set_weights(self.global_w)
        self.env = MultiVehicleEnv(cfg, seed)
        self.dp_rng = np.random.default_rng(seed + 999)
        self.history = []
        self.best = None
        self.best_round = None

    def epsilon(self, rnd: int) -> float:
        c = self.cfg
        frac = min(1.0, rnd / max(1, c.eps_decay_rounds))
        return c.eps_start + frac * (c.eps_end - c.eps_start)

    def policies(self):
        return self.agents

    def train(self, verbose: bool = True):
        c = self.cfg
        t0 = time.time()
        for rnd in range(1, c.rounds + 1):
            eps = self.epsilon(rnd - 1)
            for a in self.agents:
                a.samples_this_round = 0
            train_returns = []
            for ep in range(c.episodes_per_round):
                ret, _, _ = run_episode(self.env, self.agents, eps, seed=self.seed * 10_000 + rnd * 100 + ep,
                                        agents_learn=self.agents, train_every=c.train_every)
                train_returns.append(ret.mean())
            # ---- federated aggregation (only network weights travel, never driving data) ----
            update_norms = []
            if self.mode == "fedavg":
                self.global_w = fedavg([a.get_weights() for a in self.agents],
                                       [a.samples_this_round for a in self.agents])
            elif self.mode == "dp_fedavg":
                self.global_w, update_norms = dp_fedavg(self.global_w, [a.get_weights() for a in self.agents],
                                                        c.dp_clip, c.dp_noise_multiplier, self.dp_rng)
            if self.mode != "local":
                for a in self.agents:
                    a.set_weights(self.global_w)
            record = {"round": rnd, "epsilon": round(eps, 3), "train_return": float(np.mean(train_returns))}
            if update_norms:
                record["mean_update_norm"] = float(np.mean(update_norms))
            if rnd % c.eval_every == 0 or rnd == c.rounds:
                record.update(evaluate(c, self.policies(), c.eval_episodes, seed_base=VAL_SEED_BASE))
                score = (record["success_rate"], record["mean_return"])
                if self.best is None or score > self.best[0]:
                    self.best = (score, rnd, [a.get_weights() for a in self.agents])
                if verbose:
                    print(f"[{self.mode:9s} seed {self.seed}] round {rnd:3d}/{c.rounds} | eps {eps:.2f} | "
                          f"success {record['success_rate']:.0%} | collision {record['collision_rate']:.0%} | "
                          f"return {record['mean_return']:7.2f} | {time.time() - t0:5.0f}s", flush=True)
            self.history.append(record)
        # keep the checkpoint that did best on the validation scenarios
        (_, self.best_round, best_weights) = self.best
        for a, w in zip(self.agents, best_weights):
            a.set_weights(w)
        if self.mode != "local":
            self.global_w = best_weights[0]
        if verbose:
            print(f"[{self.mode:9s} seed {self.seed}] best validation checkpoint: round {self.best_round}", flush=True)
        return self.history

    def save_global_model(self, path: str):
        """Save the federated global model (FedAvg modes) or vehicle 0's model (local mode)."""
        model = build_q_network(MultiVehicleEnv.obs_dim(self.cfg), self.cfg.hidden, 0)
        model.set_weights(self.global_w if self.mode != "local" else self.agents[0].get_weights())
        model.save(path)


# %% [markdown]
# ## 7. Run the experiment
#
# Every set-up is trained with the same seeds and tested on the same 40 unseen scenarios
# (5 vehicles each, so 200 vehicle-episodes per set-up and seed).

# %%
cfg = Config()
SEEDS = [0, 1, 2]
MODES = ["fedavg", "dp_fedavg", "local"]
if QUICK_RUN:
    cfg.rounds, cfg.eval_every, cfg.final_eval_episodes = 10, 5, 10
    SEEDS = [0]

all_history, final_rows = {}, []
start = time.time()
for mode in MODES:
    for seed in SEEDS:
        fleet = AutonomousVehicleFleet(cfg, mode, seed)
        all_history[f"{mode}_seed{seed}"] = fleet.train()
        final = evaluate(cfg, fleet.policies(), cfg.final_eval_episodes)
        final_rows.append({"mode": mode, "seed": seed, "best_round": fleet.best_round, **final})
        if mode != "local" and seed == SEEDS[0]:
            fleet.save_global_model(os.path.join(RESULTS_DIR, f"global_model_{mode}.keras"))
        if mode == "fedavg" and seed == SEEDS[0]:
            demo_fleet = fleet
for seed in SEEDS:
    set_seed(seed)
    final_rows.append({"mode": "random", "seed": seed,
                       **evaluate(cfg, [None] * cfg.num_vehicles, cfg.final_eval_episodes)})
print(f"\nAll runs finished in {(time.time() - start) / 60:.1f} minutes")


# %% [markdown]
# ## 8. Results table

# %%
def summarise(rows):
    table = {}
    for mode in MODES + ["random"]:
        r = [x for x in rows if x["mode"] == mode]
        table[mode] = {k: (float(np.nanmean([x[k] for x in r])) if not all(np.isnan([x[k] for x in r])) else float("nan"),
                           float(np.nanstd([x[k] for x in r])) if not all(np.isnan([x[k] for x in r])) else float("nan"))
                       for k in ("success_rate", "collision_rate", "timeout_rate", "mean_return",
                                 "collision_with_obstacle", "collision_with_vehicle", "collision_with_wall",
                                 "mean_steps_to_goal")}
    return table


summary = summarise(final_rows)
print(f"{'set-up':10s} {'success':>16s} {'collision':>16s} {'timeout':>16s} {'return':>16s}")
for mode, m in summary.items():
    print(f"{mode:10s} " + " ".join(f"{m[k][0]:8.1%} ± {m[k][1]:4.1%}" if k != "mean_return"
                                    else f"{m[k][0]:8.2f} ± {m[k][1]:5.2f}"
                                    for k in ("success_rate", "collision_rate", "timeout_rate", "mean_return")))

with open(os.path.join(RESULTS_DIR, "metrics.json"), "w") as f:
    json.dump({"config": asdict(cfg), "seeds": SEEDS, "final": final_rows,
               "summary": summary, "history": all_history}, f, indent=2)


# %% [markdown]
# ## 9. Figures

# %%
COLORS = {"fedavg": "#1f77b4", "dp_fedavg": "#2ca02c", "local": "#ff7f0e", "random": "#7f7f7f"}
LABELS = {"fedavg": "FedAvg", "dp_fedavg": "DP-FedAvg", "local": "Local only", "random": "Random"}


def curve(mode, key):
    runs = [all_history[f"{mode}_seed{s}"] for s in SEEDS]
    rounds = [h["round"] for h in runs[0] if key in h]
    vals = np.array([[h[key] for h in run if key in h] for run in runs])
    return np.array(rounds), vals.mean(0), vals.min(0), vals.max(0)


fig, ax = plt.subplots(figsize=(7, 4))
for mode in MODES:
    x, m, lo, hi = curve(mode, "success_rate")
    ax.plot(x, m * 100, marker="o", color=COLORS[mode], label=LABELS[mode])
    ax.fill_between(x, lo * 100, hi * 100, color=COLORS[mode], alpha=0.15)
ax.axhline(summary["random"]["success_rate"][0] * 100, color=COLORS["random"], ls="--", label="Random")
ax.set_xlabel("Federated round"); ax.set_ylabel("Vehicles reaching goal (%)")
ax.set_title("Learning curve on validation scenarios (mean and range of 3 seeds)"); ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(RESULTS_DIR, "fig1_success_vs_round.png"), dpi=150); plt.show()

fig, ax = plt.subplots(figsize=(8.5, 4))
order = MODES + ["random"]
bottom = np.zeros(len(order))
for key, col, name in [("success_rate", "#2ca02c", "Goal reached"), ("collision_with_obstacle", "#8c564b", "Hit obstacle"),
                       ("collision_with_vehicle", "#d62728", "Hit another vehicle"), ("collision_with_wall", "#9467bd", "Hit wall"),
                       ("timeout_rate", "#bdbdbd", "Timeout")]:
    vals = np.array([summary[m][key][0] * 100 for m in order])
    ax.bar([LABELS[m] for m in order], vals, bottom=bottom, color=col, label=name)
    bottom += vals
ax.set_ylabel("Share of vehicle-episodes (%)"); ax.set_title("Final test outcomes (40 unseen scenarios x 5 vehicles, 3 seeds)")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8); ax.set_ylim(0, 100); fig.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig2_final_outcomes.png"), dpi=150); plt.show()

fig, ax = plt.subplots(figsize=(7, 4))
for mode in MODES:
    runs = [all_history[f"{mode}_seed{s}"] for s in SEEDS]
    vals = np.array([[h["train_return"] for h in run] for run in runs]).mean(0)
    ax.plot(range(1, len(vals) + 1), vals, color=COLORS[mode], label=LABELS[mode])
ax.set_xlabel("Federated round"); ax.set_ylabel("Mean training return per vehicle")
ax.set_title("Training return (with exploration)"); ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(RESULTS_DIR, "fig3_training_return.png"), dpi=150); plt.show()

# Example: trajectories of the FedAvg global model on one unseen scenario
env = MultiVehicleEnv(cfg)
_, outcome, _ = run_episode(env, demo_fleet.policies(), eps=0.0, seed=EVAL_SEED_BASE)
fig, ax = plt.subplots(figsize=(5.5, 5.5))
for (x, y) in env.obstacles:
    ax.add_patch(plt.Circle((x, y), cfg.obstacle_radius, color="#555555", alpha=0.6))
for i, path in enumerate(env.paths):
    p = np.array(path)
    ax.plot(p[:, 0], p[:, 1], lw=2, label=f"Vehicle {i + 1}: {OUTCOME_NAMES.get(outcome[i], '?')}")
    ax.plot(*p[0], "o", color=ax.lines[-1].get_color())
    ax.plot(*env.goal[i], "*", ms=14, color=ax.lines[-1].get_color())
ax.set_xlim(-50, 50); ax.set_ylim(-50, 50); ax.set_aspect("equal")
ax.set_title("FedAvg policy on an unseen scenario (o start, * goal)"); ax.legend(fontsize=7, loc="lower left")
fig.tight_layout(); fig.savefig(os.path.join(RESULTS_DIR, "fig4_example_trajectories.png"), dpi=150); plt.show()


# %% [markdown]
# ## 10. Download the results (Colab)

# %%
with zipfile.ZipFile("fed_madrl_results.zip", "w") as z:
    for name in os.listdir(RESULTS_DIR):
        z.write(os.path.join(RESULTS_DIR, name))
print("Saved fed_madrl_results.zip")
try:
    from google.colab import files
    files.download("fed_madrl_results.zip")
except ImportError:
    pass
