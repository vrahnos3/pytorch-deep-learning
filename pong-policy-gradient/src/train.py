import argparse
import ale_py
import gymnasium as gym
from policy import policy_forward_pass, policy_backpropagation
import torch
from utils import preprocess_observations, update_input, discount_rewards


def train(env, max_episodes=100):
    batch_size = 10
    learning_rate = 1e-4

    observation = env.reset()[0]
    previous_input = None
    running_reward = None
    reward_sum = 0
    episode_number = 0

    # Lists to store the variables for each episode
    # These lists will full during backpropagation of agent's training
    preproc_observations = []
    all_hidden_states = []
    all_gradients = []
    all_rewards = []
    DIM = 80 * 80
    HIDDEN_SIZE = 200

    model = {}
    model['W1'] = torch.randn(HIDDEN_SIZE, DIM) / torch.sqrt(torch.tensor(DIM, dtype=torch.float32))
    model['W2'] = torch.randn(HIDDEN_SIZE) / torch.sqrt(torch.tensor(HIDDEN_SIZE, dtype=torch.float32))
    decay_rate = 0.99
    gamma = 0.99

    # Initialize gradient buffers and RMSProp cache
    grad_buffer = {k: torch.zeros_like(v) for k, v in model.items()}
    rms_cache = {k: torch.zeros_like(v) for k, v in model.items()}

    while episode_number < max_episodes:
        current_input = preprocess_observations(observation).reshape(-1)
        input = update_input(previous_input, current_input, DIM)
        previous_input = current_input
        output, hidden = policy_forward_pass(input, model)
        if torch.rand(1).item() < output:
            action = 2 # move up (right)
        else:
            action = 3 # move down (left)

        preproc_observations.append(input)
        all_hidden_states.append(hidden)
        if action == 2:
            y = 1
        else:
            y = 0
        grad = y - output
        all_gradients.append(grad)
        observation, reward, terminated, truncated, info = env.step(action)
        reward_sum += reward
        all_rewards.append(reward)


        # When episode is finished
        if terminated or truncated:
            episode_number += 1
            episode_observations = torch.stack(preproc_observations)
            episode_hidden_states = torch.stack(all_hidden_states)
            episode_gradients = torch.stack(all_gradients)
            episode_rewards = torch.tensor(all_rewards, dtype=torch.float32)

            # Restore for new episode
            preproc_observations = []
            all_hidden_states = []
            all_gradients = []
            all_rewards = []

            discounted_episode_rewards = discount_rewards(episode_rewards, gamma)

            episode_gradients *= discounted_episode_rewards
            grad = policy_backpropagation(episode_hidden_states, episode_gradients, model, episode_observations)

            # Save the policy gradients in a buffer.
            for k in model:
                grad_buffer[k] += grad[k]
            if episode_number % batch_size == 0:
                for k, v in model.items():
                    g = grad_buffer[k]
                    rms_cache[k] = decay_rate * rms_cache[k] + (1 - decay_rate) * g.pow(2)
                    model[k] += learning_rate * g / (torch.sqrt(rms_cache[k]) + 1e-5)
                    grad_buffer[k] = torch.zeros_like(v)

            if running_reward is None:
                running_reward = reward_sum
            else:
                running_reward  = running_reward * 0.99 + reward_sum * 0.01
            print('Resetting the Pong environment. Episode total reward: {} Running mean: {}'.format(reward_sum, running_reward))
            reward_sum = 0
            observation, _ = env.reset()
            previous_input = None

    return model


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train a two-action policy on Atari Pong.')
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    gym.register_envs(ale_py)
    with gym.make('ALE/Pong-v5', render_mode='human' if args.render else None) as env:
        train(env, args.episodes)
