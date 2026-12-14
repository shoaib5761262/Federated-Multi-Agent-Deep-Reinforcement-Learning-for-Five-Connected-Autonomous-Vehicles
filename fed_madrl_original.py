"""
Electric Connected Autonomous Vehicle with Federated Learning and Deep Reinforcement Learning
Author: Autonomous Vehicle Development Team
Description: A comprehensive framework for training autonomous vehicles using federated learning
             and deep reinforcement learning techniques.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from collections import deque
import random
from typing import Tuple, List, Dict, Optional
import pickle
import os
from dataclasses import dataclass
from abc import ABC, abstractmethod
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class VehicleConfig:
    """Configuration parameters for the autonomous vehicle"""
    max_speed: float = 30.0  # m/s
    max_acceleration: float = 5.0  # m/s^2
    max_steering_angle: float = 45.0  # degrees
    sensor_range: float = 100.0  # meters
    num_sensors: int = 8
    state_dim: int = 20
    action_dim: int = 3
    batch_size: int = 32
    learning_rate: float = 0.001


class VehicleEnvironment:
    """Simulated environment for autonomous vehicle training"""
    
    def __init__(self, config: VehicleConfig):
        self.config = config
        self.state = self._initialize_state()
        self.episode_reward = 0.0
        self.collision = False
        
    def _initialize_state(self) -> np.ndarray:
        """Initialize vehicle state (position, velocity, orientation, sensor readings)"""
        state = np.zeros(self.config.state_dim)
        # Position: x, y
        state[0:2] = np.random.uniform(-50, 50, 2)
        # Velocity: vx, vy
        state[2:4] = np.random.uniform(-5, 5, 2)
        # Orientation: theta
        state[4] = np.random.uniform(-np.pi, np.pi)
        # Sensor readings (8 sensors)
        state[5:13] = np.random.uniform(0, self.config.sensor_range, 8)
        # Previous action
        state[13:16] = 0
        # Goal position
        state[16:18] = np.random.uniform(-100, 100, 2)
        # Distance to goal, obstacle distance
        state[18:20] = 0
        
        return state
    
    def reset(self) -> np.ndarray:
        """Reset environment and return initial state"""
        self.state = self._initialize_state()
        self.episode_reward = 0.0
        self.collision = False
        return self.state
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool]:
        """
        Execute one step in the environment
        
        Args:
            action: [acceleration, steering_angle, brake] normalized to [-1, 1]
            
        Returns:
            next_state, reward, done
        """
        # Denormalize action
        acceleration = action[0] * self.config.max_acceleration
        steering = action[1] * self.config.max_steering_angle
        brake = action[2]
        
        # Update velocity
        vx, vy = self.state[2], self.state[3]
        speed = np.sqrt(vx**2 + vy**2)
        
        # Apply acceleration and braking
        if brake > 0:
            speed = max(0, speed - brake * 2.0)
        else:
            speed = min(self.config.max_speed, speed + acceleration)
        
        # Update position
        theta = self.state[4]
        self.state[0] += speed * np.cos(theta) * 0.1  # dt = 0.1s
        self.state[1] += speed * np.sin(theta) * 0.1
        
        # Update orientation
        self.state[4] += (steering * speed / 2.7) * 0.1  # 2.7m wheelbase
        self.state[4] = np.arctan2(np.sin(self.state[4]), np.cos(self.state[4]))
        
        # Update velocity
        self.state[2] = speed * np.cos(theta)
        self.state[3] = speed * np.sin(theta)
        
        # Update sensor readings (simulate obstacle detection)
        self.state[5:13] = self._update_sensors()
        
        # Update previous action
        self.state[13:16] = action
        
        # Calculate distance to goal
        goal_pos = self.state[16:18]
        distance_to_goal = np.linalg.norm(self.state[0:2] - goal_pos)
        self.state[18] = distance_to_goal
        
        # Calculate minimum obstacle distance
        min_obstacle_dist = np.min(self.state[5:13])
        self.state[19] = min_obstacle_dist
        
        # Reward calculation
        reward = self._calculate_reward(distance_to_goal, min_obstacle_dist, speed)
        
        # Check terminal conditions
        done = self._check_terminal_condition(distance_to_goal, min_obstacle_dist)
        
        self.episode_reward += reward
        
        return self.state, reward, done
    
    def _update_sensors(self) -> np.ndarray:
        """Simulate sensor readings"""
        # In a real scenario, this would simulate LIDAR, RADAR, camera inputs
        readings = np.random.uniform(self.config.sensor_range * 0.5, 
                                     self.config.sensor_range, 8)
        # Add some correlation to nearby sensors
        for i in range(1, 8):
            readings[i] = 0.7 * readings[i] + 0.3 * readings[i-1]
        
        return readings
    
    def _calculate_reward(self, distance_to_goal: float, 
                         min_obstacle_dist: float, speed: float) -> float:
        """Calculate reward based on vehicle behavior"""
        reward = 0.0
        
        # Reward for moving towards goal
        if distance_to_goal > 1.0:
            reward += (1.0 / (distance_to_goal + 1.0))
        else:
            reward += 10.0  # Reached goal
        
        # Penalty for collision
        if min_obstacle_dist < 2.0:
            reward -= 10.0
            self.collision = True
        elif min_obstacle_dist < 5.0:
            reward -= 2.0
        else:
            # Reward for maintaining safe distance
            reward += 0.5
        
        # Penalty for excessive speed
        if speed > self.config.max_speed * 0.8:
            reward -= 1.0
        
        # Small reward for efficiency
        reward += 0.1 * (speed / self.config.max_speed)
        
        return reward
    
    def _check_terminal_condition(self, distance_to_goal: float, 
                                  min_obstacle_dist: float) -> bool:
        """Check if episode should terminate"""
        if self.collision:
            return True
        if distance_to_goal < 1.0:
            return True
        if abs(self.state[0]) > 100 or abs(self.state[1]) > 100:
            return True
        
        return False


class DQNAgent:
    """Deep Q-Network Agent for autonomous vehicle control"""
    
    def __init__(self, config: VehicleConfig, agent_id: int = 0):
        self.config = config
        self.agent_id = agent_id
        self.memory = deque(maxlen=10000)
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.gamma = 0.95
        
        # Build neural network
        self.model = self._build_model()
        self.target_model = self._build_model()
        self.update_target_model()
        
    def _build_model(self) -> keras.Model:
        """Build the DQN neural network"""
        model = keras.Sequential([
            keras.layers.Dense(128, activation='relu', 
                             input_dim=self.config.state_dim),
            keras.layers.BatchNormalization(),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(128, activation='relu'),
            keras.layers.BatchNormalization(),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(64, activation='relu'),
            keras.layers.Dense(self.config.action_dim, activation='linear')
        ])
        
        model.compile(optimizer=keras.optimizers.Adam(
            learning_rate=self.config.learning_rate),
            loss='mse')
        
        return model
    
    def update_target_model(self):
        """Update target model with current model weights"""
        self.target_model.set_weights(self.model.get_weights())
    
    def remember(self, state: np.ndarray, action: int, reward: float, 
                 next_state: np.ndarray, done: bool):
        """Store experience in replay memory"""
        self.memory.append((state, action, reward, next_state, done))
    
    def act(self, state: np.ndarray, training: bool = True) -> np.ndarray:
        """Select action using epsilon-greedy strategy"""
        if training and np.random.random() < self.epsilon:
            # Random action
            return np.random.uniform(-1, 1, self.config.action_dim)
        
        # Neural network action
        state_tensor = tf.expand_dims(state, axis=0)
        q_values = self.model(state_tensor, training=False).numpy()[0]
        action = np.tanh(q_values)  # Normalize to [-1, 1]
        
        return action
    
    def replay(self, batch_size: int):
        """Train on random batch from memory"""
        if len(self.memory) < batch_size:
            return
        
        minibatch = random.sample(self.memory, batch_size)
        
        states = np.array([exp[0] for exp in minibatch])
        actions = np.array([exp[1] for exp in minibatch])
        rewards = np.array([exp[2] for exp in minibatch])
        next_states = np.array([exp[3] for exp in minibatch])
        dones = np.array([exp[4] for exp in minibatch])
        
        # Predict Q-values
        target = self.model.predict(states, verbose=0)
        target_next = self.target_model.predict(next_states, verbose=0)
        
        for i in range(batch_size):
            # Calculate max Q-value for next state
            if dones[i]:
                target[i] = rewards[i]
            else:
                target[i] = rewards[i] + self.gamma * np.max(target_next[i])
        
        self.model.fit(states, target, epochs=1, verbose=0)
        
        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
    
    def get_weights(self) -> List[np.ndarray]:
        """Get model weights for federated learning"""
        return self.model.get_weights()
    
    def set_weights(self, weights: List[np.ndarray]):
        """Set model weights for federated learning"""
        self.model.set_weights(weights)
        self.update_target_model()


class FederatedLearningCoordinator:
    """Coordinator for federated learning across multiple vehicles"""
    
    def __init__(self, num_agents: int, config: VehicleConfig):
        self.num_agents = num_agents
        self.config = config
        self.agents: List[DQNAgent] = []
        self.global_weights = None
        self.round = 0
        
        # Initialize agents
        for i in range(num_agents):
            agent = DQNAgent(config, agent_id=i)
            self.agents.append(agent)
        
        # Store initial global weights
        self.global_weights = self.agents[0].get_weights()
    
    def aggregate_weights(self, client_weights: List[List[np.ndarray]]) -> List[np.ndarray]:
        """
        Aggregate weights from multiple clients (FedAvg algorithm)
        
        Args:
            client_weights: List of weight lists from each client
            
        Returns:
            Aggregated global weights
        """
        aggregated_weights = []
        
        for layer_idx in range(len(client_weights[0])):
            # Stack weights for this layer from all clients
            layer_weights = np.stack([client_weights[i][layer_idx] 
                                     for i in range(len(client_weights))])
            # Average across clients
            avg_weight = np.mean(layer_weights, axis=0)
            aggregated_weights.append(avg_weight)
        
        return aggregated_weights
    
    def federated_round(self, local_epochs: int = 2):
        """Execute one round of federated learning"""
        self.round += 1
        logger.info(f"Starting Federated Learning Round {self.round}")
        
        # Distribute global weights to all agents
        for agent in self.agents:
            agent.set_weights(self.global_weights)
        
        # Local training on each agent
        for agent_idx, agent in enumerate(self.agents):
            env = VehicleEnvironment(self.config)
            
            for epoch in range(local_epochs):
                state = env.reset()
                done = False
                steps = 0
                
                while not done and steps < 200:
                    action = agent.act(state, training=True)
                    next_state, reward, done = env.step(action)
                    agent.remember(state, action, reward, next_state, done)
                    
                    # Train on batch
                    agent.replay(self.config.batch_size)
                    
                    state = next_state
                    steps += 1
            
            logger.info(f"Agent {agent_idx} - Episode Reward: {env.episode_reward:.2f}")
        
        # Aggregate weights from all agents
        client_weights = [agent.get_weights() for agent in self.agents]
        self.global_weights = self.aggregate_weights(client_weights)
        
        logger.info(f"Round {self.round} completed - Weights aggregated")
    
    def distributed_training(self, num_rounds: int, local_epochs: int = 2):
        """
        Execute multiple rounds of federated learning
        
        Args:
            num_rounds: Number of federated learning rounds
            local_epochs: Local training epochs per round
        """
        logger.info(f"Starting Distributed Training with {num_rounds} rounds")
        
        for _ in range(num_rounds):
            self.federated_round(local_epochs)
    
    def evaluate_global_model(self, num_episodes: int = 10) -> Dict[str, float]:
        """
        Evaluate the global model on test episodes
        
        Args:
            num_episodes: Number of evaluation episodes
            
        Returns:
            Dictionary with evaluation metrics
        """
        logger.info(f"Evaluating global model on {num_episodes} episodes")
        
        # Create test agent with global weights
        test_agent = DQNAgent(self.config)
        test_agent.set_weights(self.global_weights)
        
        rewards = []
        collisions = 0
        
        for episode in range(num_episodes):
            env = VehicleEnvironment(self.config)
            state = env.reset()
            done = False
            
            while not done:
                action = test_agent.act(state, training=False)
                state, reward, done = env.step(action)
            
            rewards.append(env.episode_reward)
            if env.collision:
                collisions += 1
        
        metrics = {
            'mean_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
            'max_reward': np.max(rewards),
            'min_reward': np.min(rewards),
            'collision_rate': collisions / num_episodes,
            'success_rate': (num_episodes - collisions) / num_episodes
        }
        
        logger.info(f"Evaluation Results: {metrics}")
        return metrics


class AutonomousVehicleFleet:
    """Fleet manager for multiple autonomous vehicles with federated learning"""
    
    def __init__(self, num_vehicles: int, config: VehicleConfig):
        self.num_vehicles = num_vehicles
        self.config = config
        self.coordinator = FederatedLearningCoordinator(num_vehicles, config)
        self.training_history = []
    
    def train_fleet(self, num_federated_rounds: int, local_epochs_per_round: int = 2):
        """
        Train the entire fleet using federated learning
        
        Args:
            num_federated_rounds: Total federated learning rounds
            local_epochs_per_round: Local training epochs per round
        """
        logger.info(f"Training fleet of {self.num_vehicles} vehicles")
        logger.info(f"Total federated rounds: {num_federated_rounds}")
        
        for round_num in range(num_federated_rounds):
            self.coordinator.federated_round(local_epochs_per_round)
            
            # Evaluate every 5 rounds
            if (round_num + 1) % 5 == 0:
                metrics = self.coordinator.evaluate_global_model(num_episodes=5)
                self.training_history.append({
                    'round': round_num + 1,
                    'metrics': metrics
                })
    
    def save_model(self, filepath: str):
        """Save the global model"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        self.coordinator.agents[0].model.save(filepath)
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load a pre-trained global model"""
        loaded_model = keras.models.load_model(filepath)
        self.coordinator.agents[0].model = loaded_model
        self.coordinator.global_weights = loaded_model.get_weights()
        logger.info(f"Model loaded from {filepath}")
    
    def export_training_history(self, filepath: str):
        """Export training history to file"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(self.training_history, f)
        logger.info(f"Training history exported to {filepath}")


def main():
    """Main execution function"""
    # Configuration
    config = VehicleConfig(
        state_dim=20,
        action_dim=3,
        batch_size=32,
        learning_rate=0.001
    )
    
    # Create fleet
    num_vehicles = 5
    fleet = AutonomousVehicleFleet(num_vehicles, config)
    
    logger.info("="*60)
    logger.info("Electric Connected Autonomous Vehicle Fleet")
    logger.info("with Federated Learning and Deep Reinforcement Learning")
    logger.info("="*60)
    logger.info(f"Fleet Size: {num_vehicles} vehicles")
    logger.info(f"Configuration: {config}")
    logger.info("="*60)
    
    # Train the fleet
    num_federated_rounds = 20
    local_epochs = 2
    fleet.train_fleet(num_federated_rounds, local_epochs)
    
    # Final evaluation
    logger.info("\n" + "="*60)
    logger.info("Final Model Evaluation")
    logger.info("="*60)
    final_metrics = fleet.coordinator.evaluate_global_model(num_episodes=20)
    
    logger.info("\nFinal Metrics:")
    for metric, value in final_metrics.items():
        logger.info(f"  {metric}: {value:.4f}")
    
    # Save results
    fleet.save_model("models/autonomous_vehicle_global_model.h5")
    fleet.export_training_history("results/training_history.pkl")
    
    logger.info("\n" + "="*60)
    logger.info("Training completed successfully!")
    logger.info("="*60)


if __name__ == "__main__":
    main()