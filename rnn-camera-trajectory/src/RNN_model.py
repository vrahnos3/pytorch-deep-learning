import torch
import torch.nn as nn
import torch.nn.functional as F


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class RNN(nn.Module):
    """Original single-step cell. The training loop resets the state for each window."""
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        super(RNN, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        self.input_to_hidden = nn.Linear(input_size, hidden_size)
        self.hidden_to_hidden = nn.Linear(hidden_size, hidden_size)
        self.hidden_to_output = nn.Linear(hidden_size, output_size)

    def forward(self, input_, hidden_state):
        preactivation = self.input_to_hidden(input_) + self.hidden_to_hidden(hidden_state)

        hidden_state = torch.tanh(preactivation)
        output = self.hidden_to_output(hidden_state)
        output = output[:, -1, :]

        return output, hidden_state

    def init_zero_hidden(self):
        return torch.zeros(1, self.hidden_size)
