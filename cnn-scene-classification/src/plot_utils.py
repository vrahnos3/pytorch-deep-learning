from pathlib import Path
import matplotlib.pyplot as plt
from typing import List
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def plot_loss_per_batch(batch_losses_list: List, output_path: str):
    plt.figure(figsize=(10, 6))
    #batches = [64, 256, 1024]
    #lrs = [0.1, 0.00001]
    #for i, lr in enumerate(lrs):
    #    plt.plot(batch_losses_list[i], label=f'lr: {lr}')
    plt.plot(batch_losses_list)#, label=f'Batch: {256}')
    plt.xlabel('Steps')
    plt.ylabel('Loss')
    plt.title('Loss per Batch')
    #plt.legend()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    #plt.show()


def plot_loss_per_epoch(epoch_losses_list: List, output_path: str):
    plt.figure(figsize=(10, 6))
    #batches = [64, 256, 1024]
    #lrs = [0.1, 0.00001]
    #for i, lr in enumerate(lrs):
    #    plt.plot(epoch_losses_list[i], label=f'lr: {lr}')
    plt.plot(epoch_losses_list)#, label=f'Batch: {256}')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Loss per Epoch')
    #plt.legend()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    # plt.show()


def plot_accuracy(train_acc_list: List, test_acc_list: List, output_path: str):
    plt.figure(figsize=(10, 6))
    #batches = [64, 256, 1024]
    #lrs = [0.1, 0.00001]
    #for i, lr in enumerate(lrs):
    #    plt.plot(train_acc_list[i], label=f'TrainAcc:{lr}')
    #    plt.plot(test_acc_list[i], linestyle='--', label=f'TestAcc:{lr}')
    plt.plot(train_acc_list, label=f'TrainAcc')
    plt.plot(test_acc_list, linestyle='--', label=f'TestAcc')

    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.title('Train and Test Accuracy')
    plt.legend()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    # plt.show()

#ConvNet3
#train acc = 85.81
#test acc = 79.53
def bar_plot():
    x_values = ['ConvNet0', 'ConvNet1', 'ConvNet2', 'ConvNet3', 'ConvNet4', 'ConvNet5']
    #train_accuracies = [93.52, 99.93, 87.25, 91.19, 85.81, 88.51]
    #test_accuracies = [82.63, 82.0, 81.47, 80.83, 79.53, 83.03]
    time = [16.57, 16.98, 16.46, 15.33, 16.28, 22.96]


    bar_width = 0.3
    index = np.arange(len(x_values))

    fig, ax = plt.subplots(figsize=(12, 8))
    time_bars = ax.bar(index, time, bar_width, label='Execution Time', color='#A890F0')
    #train_bars = ax.bar(index, train_accuracies, bar_width, label='Train Accuracy', color='red')
    #test_bars = ax.bar(index + bar_width, test_accuracies, bar_width, label='Test Accuracy')

    ax.set_xlabel('Architectures')
    ax.set_ylabel('Time (min)')
    ax.set_title('Total Execution Time for Different Architectures')
    ax.set_xticks(index + bar_width / 2)
    ax.set_xticklabels(x_values)
    ax.legend()
    for bar in time_bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, height, f'{height:.2f}', ha='center', va='bottom')
    #for bar in test_bars:
    #    height = bar.get_height()
    #    ax.text(bar.get_x() + bar.get_width() / 2.0, height, f'{height:.2f}', ha='center', va='bottom')

    (ROOT / 'results' / 'generated').mkdir(parents=True, exist_ok=True)
    plt.savefig(ROOT / 'results' / 'generated' / f'time-architectures.png')
    plt.show()


if __name__ == '__main__':
    bar_plot()
    #test()
