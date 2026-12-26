import torch
import torch.nn.functional as F


def policy_forward_pass(input, model):
    if not isinstance(input, torch.Tensor):
        input = torch.tensor(input, dtype=torch.float32)
    hidden = torch.matmul(model['W1'], input)
    hidden = F.relu(hidden)
    output = torch.dot(model['W2'], hidden)
    output = torch.sigmoid(output)

    return output, hidden


def policy_backpropagation(hidden, grad_output, model, input):
    if not isinstance(hidden, torch.Tensor):
        hidden = torch.tensor(hidden, dtype=torch.float32)
    if not isinstance(grad_output, torch.Tensor):
        grad_output = torch.tensor(grad_output, dtype=torch.float32)
    if not isinstance(input, torch.Tensor):
        input = torch.tensor(input, dtype=torch.float32)

    grad_w2 = torch.matmul(hidden.T, grad_output).ravel()
    grad_hidden = torch.outer(grad_output, model['W2'])
    grad_hidden = grad_hidden * (hidden > 0)  # ReLU derivative at each step
    grad_w1 = torch.matmul(grad_hidden.T, input)

    return {'W1': grad_w1, 'W2': grad_w2}
