import torch
from matplotlib import pyplot as plt


def plot_initial_obs(init_obs):
    #init_obs = cv2.cvtColor(init_obs, cv2.COLOR_RGB2GRAY)
    plt.imshow(init_obs,cmap='gray')
    plt.title('Initial Observation of Pong Environment (Grayscale)')
    plt.axis('off')  # Hide axes
    plt.show()


def preprocess_observations(observation):
    # Crop the frame.
    # Downsample the frame by a factor of 2.
    # Remove the background and apply other enhancements.

    observation = observation[35:195]
    observation_frame = observation[::2, ::2, 0].copy()
    observation_frame[observation_frame == 144] = 0 # Erase the background (type 1).
    observation_frame[observation_frame == 109] = 0 # Erase the background (type 2).
    observation_frame[observation_frame != 0] = 1 # Set the items (rackets, ball) to 1.
    # Return the preprocessed frame as a 1D floating-point array.
    #print(f'After preprocessing:  {observation_frame.shape}')
    observation_frame = torch.tensor(observation_frame, dtype=torch.float32)

    return observation_frame


def discount_rewards(rewards, gamma):
    discounted_r = torch.zeros_like(rewards, dtype=torch.float32)
    running_add = 0
    # From the last reward to the first...
    for t in reversed(range(0, rewards.size(0))):
        # ...reset the reward sum
        if rewards[t] != 0: running_add = 0
        # ...compute the discounted reward
        running_add = running_add * gamma + rewards[t]
        discounted_r[t] = running_add
    return discounted_r


def update_input(previous_input, current_input, dim):
    if previous_input is not None:
        input = current_input - previous_input
    else:
        input = torch.zeros(dim, dtype=current_input.dtype)
    return input
