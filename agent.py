import flappy_bird_gymnasium
import gymnasium as gym
from dqn import DQN
from experience_replay import ReplayMemory
import itertools
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
import os
import argparse
import random
from collections import deque

if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

RUNS_DIR = "runs"
os.makedirs(RUNS_DIR, exist_ok=True)


class Agent:
    def __init__(self, param_set):
        self.param_set = param_set

        with open("parameters.yaml", "r") as f:
            all_param_set = yaml.safe_load(f)
            params = all_param_set[param_set]

        self.alpha = params["alpha"]
        self.gamma = params["gamma"]

        self.epsilon_init = params["epsilon_init"]
        self.epsilon_min = params["epsilon_min"]
        self.epsilon_decay = params["epsilon_decay"]  # applied PER STEP

        self.replay_memory_size = params["replay_memory_size"]
        self.mini_batch_size = params["mini_batch_size"]
        self.learning_starts = params.get("learning_starts", 1000)

        self.reward_threshold = params["reward_threshold"]
        self.network_sync_rate = params["network_sync_rate"]  # in env steps
        self.use_lidar = params.get("use_lidar", False)

        self.loss_fn = nn.SmoothL1Loss()  # Huber loss, more stable than MSE
        self.optimizer = None

        self.LOG_FILE = os.path.join(RUNS_DIR, f"{self.param_set}.log")
        self.MODEL_FILE = os.path.join(RUNS_DIR, f"{self.param_set}.pt")

    def run(self, is_training=True, render=False):

        env = gym.make(
            "FlappyBird-v0",
            render_mode="human" if render else None,
            use_lidar=self.use_lidar,
        )

        num_states = env.observation_space.shape[0]  # input dim
        num_actions = env.action_space.n  # output dim

        policy_dqn = DQN(num_states, num_actions).to(device)

        if is_training:
            memory = ReplayMemory(self.replay_memory_size)
            epsilon = self.epsilon_init

            target_dqn = DQN(num_states, num_actions).to(device)
            # copy the wt & bias vals from policy => target
            target_dqn.load_state_dict(policy_dqn.state_dict())
            target_dqn.eval()

            total_steps = 0  # global env-step counter
            self.optimizer = optim.Adam(policy_dqn.parameters(), lr=self.alpha)

            # best model is judged on the average of the last 100 episodes,
            # not on one lucky episode
            recent_rewards = deque(maxlen=100)
            best_avg_reward = float("-inf")
            best_single_reward = float("-inf")

        else:
            # best policy load
            policy_dqn.load_state_dict(torch.load(self.MODEL_FILE, map_location=device))
            policy_dqn.eval()

        for episode in itertools.count():
            state, _ = env.reset()
            state = torch.tensor(state, dtype=torch.float)  # kept on CPU

            episode_reward = 0
            terminated = False
            truncated = False

            while not (terminated or truncated) and episode_reward < self.reward_threshold:
                # epsilon-greedy action selection
                if is_training and random.random() < epsilon:
                    action = env.action_space.sample()  # explore
                else:
                    with torch.no_grad():
                        q_values = policy_dqn(state.to(device).unsqueeze(0))
                        action = q_values.argmax(dim=1).item()  # exploit

                next_state, reward, terminated, truncated, _ = env.step(action)
                episode_reward += reward

                next_state = torch.tensor(next_state, dtype=torch.float)  # CPU

                if is_training:
                    # store plain python values / CPU tensors (light on memory)
                    memory.append((state, action, next_state, float(reward), terminated))
                    total_steps += 1

                    # ---- train EVERY step ----
                    if len(memory) >= max(self.mini_batch_size, self.learning_starts):
                        mini_batch = memory.sample(self.mini_batch_size)
                        self.optimize(mini_batch, policy_dqn, target_dqn)

                    # ---- sync target net by env-step count ----
                    if total_steps % self.network_sync_rate == 0:
                        target_dqn.load_state_dict(policy_dqn.state_dict())

                    # ---- decay epsilon PER STEP ----
                    epsilon = max(epsilon * self.epsilon_decay, self.epsilon_min)

                state = next_state

            if is_training:
                recent_rewards.append(episode_reward)
                avg_reward = sum(recent_rewards) / len(recent_rewards)

                if (episode + 1) % 20 == 0:
                    print(
                        f"episode={episode+1} steps={total_steps} "
                        f"reward={episode_reward:.1f} avg100={avg_reward:.2f} "
                        f"epsilon={epsilon:.4f}"
                    )

                # save when the 100-episode average improves
                if len(recent_rewards) == recent_rewards.maxlen and avg_reward > best_avg_reward:
                    best_avg_reward = avg_reward
                    torch.save(policy_dqn.state_dict(), self.MODEL_FILE)
                    log_msg = (
                        f"new best avg100 = {avg_reward:.2f} "
                        f"at episode={episode+1} (steps={total_steps})"
                    )
                    print(log_msg)
                    with open(self.LOG_FILE, "a") as f:
                        f.write(log_msg + "\n")

                if episode_reward > best_single_reward:
                    best_single_reward = episode_reward
                    with open(self.LOG_FILE, "a") as f:
                        f.write(
                            f"best single reward = {episode_reward:.1f} for episode={episode+1}\n"
                        )
            else:
                print(f"episode={episode+1} with total reward={episode_reward:.1f}")

            # env.close() - manually stop

    def optimize(self, mini_batch, policy_dqn, target_dqn):
        # get batch of experiences
        states, actions, next_states, rewards, terminations = zip(*mini_batch)

        states = torch.stack(states).to(device)
        next_states = torch.stack(next_states).to(device)
        actions = torch.tensor(actions, dtype=torch.long, device=device)
        rewards = torch.tensor(rewards, dtype=torch.float, device=device)
        terminations = torch.tensor(terminations, dtype=torch.float, device=device)

        # calculate target Q-values using Double DQN:
        # policy net picks the best next action, target net evaluates it.
        # if terminated => no future reward
        with torch.no_grad():
            best_next_actions = policy_dqn(next_states).argmax(dim=1, keepdim=True)
            next_q = target_dqn(next_states).gather(1, best_next_actions).squeeze(1)
            target_q = rewards + (1 - terminations) * self.gamma * next_q

        # y_pred i.e. Q-value of the taken action from current policy
        current_q = policy_dqn(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # compute loss
        loss = self.loss_fn(current_q, target_q)

        # optimize model
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy_dqn.parameters(), 10)
        self.optimizer.step()


if __name__ == "__main__":
    # Parse command line inputs
    parser = argparse.ArgumentParser(description="Train or test model.")
    parser.add_argument("hyperparameters", help="name of the set in parameters.yaml")
    parser.add_argument("--train", help="Training mode", action="store_true")
    args = parser.parse_args()

    dql = Agent(param_set=args.hyperparameters)

    if args.train:
        dql.run(is_training=True)
    else:
        dql.run(is_training=False, render=True)
