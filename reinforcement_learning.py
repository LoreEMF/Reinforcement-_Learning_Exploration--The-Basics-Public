# -*- coding: utf-8 -*-
"""
  Created on Wed Apr  2 15:06:34 2025
  @author:  onno.niemann@uam.es  alberto.suarez@uam.es

Adapted from Gymnasium by José Ancizar Arbeláez Nieto and Lorena Elena Mohanu.
"""

from tqdm.notebook import tqdm
import numpy as np
import gymnasium as gym

# ---------------------
# Políticas
# ---------------------
def greedy_policy(Qtable: np.ndarray, state: int) -> int:
    """
    Exploitation only: take the action with the highest (state, action) value.

    Args:
        Qtable (np.ndarray): Q-table of shape (n_states, n_actions).
        state (int): Current state index.

    Returns:
        int: Selected action.
    """
    return int(np.argmax(Qtable[state]))


def epsilon_greedy_policy(Qtable: np.ndarray,
                          state: int,
                          epsilon: float,
                          environment: gym.Env) -> int:
    """
    Epsilon-greedy policy: with probability epsilon select a random action 
    (exploration), otherwise select the greedy action (exploitation).

    Args:
        Qtable (np.ndarray): Q-table of shape (n_states, n_actions).
        state (int): Current state index.
        epsilon (float): Exploration rate (0 <= epsilon <= 1).
        environment (gym.Env): The training environment 
        (must support action_space.sample()).

    Returns:
        int: Selected action.
    """
    if np.random.random() < epsilon:
        return int(environment.action_space.sample())
    return greedy_policy(Qtable, state)

# -----------------------------------------------------------
# Algoritmos de Aprendizaje por Refuerzo
# -----------------------------------------------------------
def q_learning(
  environment: gym.Env,
  n_training_episodes: int,
  max_steps: int,
  learning_rate: float,
  gamma: float,
  min_epsilon: float,
  max_epsilon: float,
  decay_rate: float,
  Qtable: np.ndarray,
  ) -> np.ndarray:
  """
  Q-Learning algorithm: off-policy TD control with epsilon-greedy exploration.

  Args:
      environment (gym.Env): RL environment.
      n_training_episodes (int): Number of episodes to train.
      max_steps (int): Maximum steps per episode.
      learning_rate (float): Learning rate alpha.
      gamma (float): Discount factor for future rewards.
      min_epsilon (float): Minimum exploration rate.
      max_epsilon (float): Initial exploration rate.
      decay_rate (float): Exponential decay rate for epsilon.
      Qtable (np.ndarray): Initialized Q-table of shape (n_states, n_actions).

  Returns:
      np.ndarray: Trained Q-table.
  """
  for episode in tqdm(range(n_training_episodes), desc="Training Q-learning"):
      # Decay epsilon for current episode
      epsilon = (
          min_epsilon
          + (max_epsilon - min_epsilon) * np.exp(-decay_rate * episode)
      )

      # Reset environment to initial state
      state, _ = environment.reset()
      episode_over = False
      step = 0

      # Run one episode
      while not episode_over and step < max_steps:
          step += 1
          # Select action using epsilon-greedy policy
          action = epsilon_greedy_policy(Qtable, state, epsilon, environment)

          # Take action and observe outcome
          next_state, reward, terminated, truncated, _ = (
            environment.step(action))
          episode_over = terminated or truncated

          # Compute TD target and error
          best_next_q = np.max(Qtable[next_state]) if not episode_over else 0.0
          td_target = reward + gamma * best_next_q
          td_error = td_target - Qtable[state, action]

          # Update Q-table
          Qtable[state, action] += learning_rate * td_error

          # Move to next state
          state = next_state

      # Continue to next episode
  return Qtable

#  Implement SARSA 
def sarsa_learning(
  environment: gym.Env,
  n_training_episodes: int,
  learning_rate: float,
  gamma: float,
  min_epsilon: float,
  max_epsilon: float,
  decay_rate: float,
  max_steps: int,
  Qtable: np.ndarray,
  ) -> np.ndarray:
  """
  Implements the on-policy SARSA algorithm (State-Action-Reward-State-Action) 
  to learn optimal action-values (Q-table) for a given environment.
  
  Uses an epsilon-greedy policy for action selection and Q-value updates, 
  with epsilon decaying exponentially over episodes. Assumes existence of an 
  `epsilon_greedy_policy` function elsewhere in the scope.
  
  Args:
      environment (gym.Env): The OpenAI Gym environment instance.
      n_training_episodes (int): The total number of episodes to run for 
      training.
      learning_rate (float): The learning rate alpha used for Q-value updates.
      gamma (float): The discount factor gamma weighting future rewards.
      min_epsilon (float): The minimum exploration probability.
      max_epsilon (float): The initial/maximum exploration probability.
      decay_rate (float): The exponential decay rate for the exploration 
      probability.
      max_steps (int): The maximum number of steps allowed per episode before 
      truncation.
      Qtable (np.ndarray): The initial Q-table (shape: [n_states, n_actions]). 
                              This table is updated in-place during training.
  
  Returns:
      np.ndarray: The learned Q-table after training is completed.
  """
  for episode in tqdm(range(n_training_episodes), desc="Training SARSA"):
      epsilon = (
          min_epsilon
          + (max_epsilon - min_epsilon) * np.exp(-decay_rate * episode)
      )
      state, _ = environment.reset()
      # Select initial action using policy
      action = epsilon_greedy_policy(Qtable, state, epsilon, environment)
      done = False
      step = 0
      while not done and step < max_steps:
          step += 1
          # Take action and observe outcome
          next_state, reward, terminated, truncated, _ = (
            environment.step(action))
          done = terminated or truncated
          # Select next action using the same policy (on-policy)
          next_action = (
            epsilon_greedy_policy(Qtable, next_state, epsilon, environment))
          # Compute SARSA update
          next_q = Qtable[next_state, next_action] if not done else 0.0
          td_target = reward + gamma * next_q
          td_error = td_target - Qtable[state, action]
          Qtable[state, action] += learning_rate * td_error
          # Move to next state-action pair
          state, action = next_state, next_action
      # end episode loop
  return Qtable



# -----------------------------------------------------------
# Algoritmos de Aprendizaje Modificados para el ejercicio 5
# -----------------------------------------------------------

def q_learning_con_retornos(
  environment: gym.Env,
  n_training_episodes: int,
  max_steps: int,
  learning_rate: float,
  gamma: float,
  min_epsilon: float,
  max_epsilon: float,
  decay_rate: float,
  Qtable: np.ndarray,
  ) -> tuple[np.ndarray, list[float], list[int], list[float]]: 
  """
  Implements the off-policy Q-Learning algorithm to learn an optimal Q-table.
  
  Uses epsilon-greedy for action selection during training and updates the
  Q-value based on the maximum Q-value estimate of the next state (off-policy).
  Tracks and returns training metrics per episode. Assumes existence of an
  `epsilon_greedy_policy` function elsewhere in the scope.
  
  Args:
      environment (gym.Env): The OpenAI Gym environment instance.
      n_training_episodes (int): The total number of episodes to run for 
      training.
      max_steps (int): The maximum number of steps allowed per episode before 
      truncation.
      learning_rate (float): The learning rate alpha$) used for Q-value updates.
      gamma (float): The discount factor ($\gamma$) weighting future rewards.
      min_epsilon (float): The minimum exploration probability.
      max_epsilon (float): The initial/maximum exploration probability.
      decay_rate (float): The exponential decay rate for the exploration 
      probability.
      Qtable (np.ndarray): The initial Q-table (shape: [n_states, n_actions]).
                              This table is updated in-place during training.
  
  Returns:
      tuple[np.ndarray, list[float], list[int], list[float]]: 
      A tuple containing:
          - Qtable (np.ndarray): The learned Q-table after training.
          - episode_rewards (list[float]): List of total rewards obtained per 
          episode.
          - episode_lengths (list[int]): List of steps taken per episode.
          - episode_avg_td_errors (list[float]): List of average absolute TD 
          errors per episode.
  """
  # Listas para guardar métricas por episodio
  episode_rewards = []
  episode_lengths = []
  episode_avg_td_errors = []

  for episode in tqdm(range(n_training_episodes), desc="Training Q-learning"):
      epsilon = (
          min_epsilon
          + (max_epsilon - min_epsilon) * np.exp(-decay_rate * episode)
      )
      state, _ = environment.reset()
      episode_over = False
      step = 0
      current_episode_reward = 0.0
      current_episode_td_errors = []

      while not episode_over and step < max_steps:
          step += 1
          action = epsilon_greedy_policy(Qtable, state, epsilon, environment)
          next_state, reward, terminated, truncated, _ = (
           environment.step(action))
          episode_over = terminated or truncated

          # Cálculo del TD Error (antes de la actualización)
          best_next_q = np.max(Qtable[next_state]) if not episode_over else 0.0
          td_target = reward + gamma * best_next_q
          td_error = td_target - Qtable[state, action]
          # Guardamos el error absoluto:
          current_episode_td_errors.append(np.abs(td_error))

          # Actualización de la Q-table
          Qtable[state, action] += learning_rate * td_error

          current_episode_reward += reward
          state = next_state

      # Guardar métricas del episodio
      episode_rewards.append(current_episode_reward)
      episode_lengths.append(step)
      avg_td = (
        np.mean(current_episode_td_errors) if current_episode_td_errors else 0)
      episode_avg_td_errors.append(avg_td)

  return Qtable, episode_rewards, episode_lengths, episode_avg_td_errors


def sarsa_learning_con_retornos(
  environment: gym.Env,
  n_training_episodes: int,
  max_steps: int, # Añadido max_steps como argumento
  learning_rate: float,
  gamma: float,
  min_epsilon: float,
  max_epsilon: float,
  decay_rate: float,
  Qtable: np.ndarray,
  ) -> tuple[np.ndarray, list[float], list[int], list[float]]:
  """
    Implements the on-policy SARSA (State-Action-Reward-State-Action) algorithm
    to learn an optimal Q-table while tracking training metrics.

    Uses epsilon-greedy for selecting both the current and the next action.
    The Q-value update is based on the Q-value of the state and *action* pair
    that is actually chosen for the next step (on-policy), making it different
    from Q-Learning. Tracks and returns metrics per episode. Assumes existence
    of an `epsilon_greedy_policy` function elsewhere in the scope.

    Args:
        environment (gym.Env): The OpenAI Gym environment instance.
        n_training_episodes (int): The total number of episodes to run for 
        training.
        max_steps (int): The maximum number of steps allowed per episode before 
        truncation.
        learning_rate (float): The learning rate alpha used for Q-value updates.
        gamma (float): The discount factor gamma weighting future rewards.
        min_epsilon (float): The minimum exploration probability.
        max_epsilon (float): The initial/maximum exploration probability.
        decay_rate (float): The exponential decay rate for the exploration 
        probability.
        Qtable (np.ndarray): The initial Q-table (shape: [n_states, n_actions]).
                             This table is updated in-place during training.

    Returns:
        tuple[np.ndarray, list[float], list[int], list[float]]: 
        A tuple containing:
            - Qtable (np.ndarray): The learned Q-table after training.
            - episode_rewards (list[float]): List of total rewards obtained 
            per episode.
            - episode_lengths (list[int]): List of steps taken per episode.
            - episode_avg_td_errors (list[float]): List of average absolute 
            TD errors per episode.
    """
  # Listas para guardar métricas por episodio
  episode_rewards = []
  episode_lengths = []
  episode_avg_td_errors = []

  for episode in tqdm(range(n_training_episodes), desc="Training SARSA"):
      epsilon = (
          min_epsilon
          + (max_epsilon - min_epsilon) * np.exp(-decay_rate * episode)
      )
      state, _ = environment.reset()
      # Acción inicial:
      action = epsilon_greedy_policy(Qtable, state, epsilon, environment) 
      done = False
      step = 0
      current_episode_reward = 0.0
      current_episode_td_errors = []

      while not done and step < max_steps:
          step += 1
          next_state, reward, terminated, truncated, _ = (
                environment.step(action))
          done = terminated or truncated

          # Seleccionar la SIGUIENTE acción (a') usando la misma política 
          # epsilon-greedy
          next_action = epsilon_greedy_policy(Qtable, next_state, epsilon, 
                                                                  environment)

          # Cálculo del TD Error (antes de la actualización)
          next_q = Qtable[next_state, next_action] if not done else 0.0
          td_target = reward + gamma * next_q
          td_error = td_target - Qtable[state, action]
          # Guardamos el error absoluto:
          current_episode_td_errors.append(np.abs(td_error)) 

          # Actualización de la Q-table (para el par estado-acción actual)
          Qtable[state, action] += learning_rate * td_error

          current_episode_reward += reward
          state, action = next_state, next_action # Actualizar estado y ACCIÓN

      # Guardar métricas del episodio
      episode_rewards.append(current_episode_reward)
      episode_lengths.append(step)
      avg_td = (
      np.mean(current_episode_td_errors) if current_episode_td_errors else 0)
      episode_avg_td_errors.append(avg_td)

  return Qtable, episode_rewards, episode_lengths, episode_avg_td_errors

# -----------------------------------------
# Procesamiento y Visualización
# -----------------------------------------

def block_average(data: list, block_size: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Calcula la media de bloques no solapados y los puntos x correspondientes.

    Args:
        data (list): Lista de datos numéricos (ej. recompensas por episodio).
        block_size (int): Tamaño de cada bloque o ventana.

    Returns:
        tuple[np.ndarray, np.ndarray]:
            - block_means: Array con la media de cada bloque.
            - block_x_axis: Array con el número del último episodio de cada
             bloque.
    """
    num_blocks = len(data) // block_size
    block_means = []
    block_x_axis = []

    # Manejar caso donde hay menos datos que el tamaño del bloque
    if num_blocks == 0: 
        if data: # Si hay datos, calcular la media de lo que haya
             block_means.append(np.mean(data))
             block_x_axis.append(len(data))
        return np.array(block_means), np.array(block_x_axis)

    for i in range(num_blocks):
        start_index = i * block_size
        end_index = start_index + block_size
        block_data = data[start_index:end_index]
        block_means.append(np.mean(block_data))
        block_x_axis.append(end_index) # Usar el final del bloque como punto x

    return np.array(block_means), np.array(block_x_axis)

