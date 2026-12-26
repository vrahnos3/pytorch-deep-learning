from pathlib import Path
import torch.optim
import torch.nn as nn
from time import time
import numpy as np
from RNN_model import RNN
from data_utils import (load_data, prepare_data_for_visualization,
                        visualize_3d, visualize_2d, plot_loss_per_epoch)
from torch.utils.data import DataLoader


def train(model: RNN, dataloader: DataLoader, epochs: int, translations):
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    epoch_losses = []

    strart = time()
    for epoch in range(epochs):
        model.train()
        predictions = []
        targets = []

        for input_seq, target in dataloader:
            optimizer.zero_grad()
            hidden = model.init_zero_hidden()

            input_seq = input_seq.to(device)
            target = target.to(device)
            hidden = hidden.to(device)

            pred, hidden = model(input_seq, hidden)
            predictions.append(pred.detach().cpu())
            targets.append(target.detach().cpu())

            loss = loss_fn(pred, target)
            loss.backward()
            optimizer.step()
        epoch_losses.append((loss.item()))
        r2 = compute_r2_score(predictions, targets)
        print(f'Epoch: {epoch+1}, Loss: {loss.item():.4f}, R2 Score: {r2:.4f}')

    return predictions, epoch_losses


def compute_r2_score(predictions, targets):
    predictions = torch.cat(predictions, dim=0)
    targets = torch.cat(targets, dim=0)
    residual = (targets - predictions).square().sum(dim=0)
    total = (targets - targets.mean(dim=0)).square().sum(dim=0)
    return (1 - residual / total).mean()


if __name__ == '__main__':

    input_size = 3
    output_size = 3

    epochs = 40
    hidden_size = 128
    seq_len = 700

    root = Path(__file__).resolve().parents[1]
    json_file = root / 'data' / 'transforms.json'
    output_dir = root / 'results' / 'generated'
    output_dir.mkdir(parents=True, exist_ok=True)
    epoch_plot_path = output_dir / f'loss_{epochs}ep_{hidden_size}hid_{seq_len}seq.png'
    plot_3d_path_path = output_dir / f'3d_plot_{epochs}ep_{hidden_size}hid_{seq_len}seq.png'
    plot_2d_path_path = output_dir / f'2d_plot_{epochs}ep_{hidden_size}hid_{seq_len}seq.png'

    dataloader, translations = load_data(json_file=json_file, sequence_len=seq_len)
    translations = translations.reshape(len(translations), 3)
    model = RNN(input_size=input_size,
                hidden_size=hidden_size,
                output_size=output_size)
    predictions, epoch_losses = train(model=model,
                                      dataloader=dataloader,
                                      epochs=epochs,
                                      translations=translations)

    original_data, preds = prepare_data_for_visualization(dataloader=dataloader, predictions=predictions)
    visualize_3d(translations, preds, plot_3d_path_path)
    visualize_2d(translations, preds, plot_2d_path_path)
    plot_loss_per_epoch(epoch_losses_list=epoch_losses, output_path=epoch_plot_path)
