import torch
from time import time
import torch.nn as nn
from pathlib import Path
from data import load_train_valid_data, load_train_test_data


from torch.utils.data import DataLoader
from models import ConvNet0,ConvNet1, ConvNet2, ConvNet3, ConvNet4, ConvNet5
from plot_utils import (plot_loss_per_batch,
                        plot_loss_per_epoch,
                        plot_accuracy)


ROOT = Path(__file__).resolve().parents[1]


def train(model, train_loader: DataLoader, test_loader: DataLoader, epochs: int, lr: float, save_model_path=None):
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    epoch_losses = []
    batch_losses = []
    train_acc_list = []
    test_acc_list = []

    start = time()
    for epoch in range(epochs):
        model.train()
        loss_epoch = 0

        for batch_idx, (data, label) in enumerate(train_loader):
            data = data.to(device)
            label = label.to(device)
            optimizer.zero_grad()
            pred = model(data)
            loss = loss_fn(pred, label)
            loss.backward()
            optimizer.step()

            batch_losses.append(loss.item())
            loss_epoch += loss.item()

        #mean_loss_epoch = loss_epoch / (len(train_loader.dataset))
        epoch_losses.append((loss_epoch))

        print((f'Epoch: {epoch}   loss: {loss_epoch}'))

        # ------------------- Evaluate after each epoch ------------------------------
        train_accuracy = round(evaluate(model=model, loader=train_loader), 2)
        test_accuracy = round(evaluate(model=model, loader=test_loader), 2)
        print((f'Train Accuracy: {train_accuracy}% \nTest Accuracy: {test_accuracy}%\n'
              f'----------------------------------------------------------------'))
        train_acc_list.append(train_accuracy)
        test_acc_list.append(test_accuracy)
        if save_model_path is not None:
            Path(save_model_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), save_model_path)
        # ----------------------------------------------------------------------------
    end = time()
    total = round((end - start), 2)
    total_min = round(total/60, 2)
    print(f'Total training time: {total}sec --> {total_min}min')

    return batch_losses, epoch_losses, train_acc_list, test_acc_list


@torch.no_grad()
def evaluate(model, loader: DataLoader):
    '''
    Pass data through network (model). Save to 'pred' variable the max value
    of the 6 output neurons (one for each class). This tells us which class
    is predicted for each image.
    max() returns a tuple with max value and the position of the value. We
    are interested in the position. Then, pred is compared with the corresponding
    label and returns true if equals.

    :param model: the model will be trained
    :param loader: the data that will be used either for train or test
    :return: accuracy
    '''
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()

    correct_predictions = 0
    total_samples = 0
    for (data, label) in loader:
        data = data.to(device)
        label = label.to(device)

        output = model(data)
        pred = output.max(1)[1]
        correct_predictions += pred.eq(label).sum().to(device).item()
        total_samples += data.size(0)
        accuracy = 100*correct_predictions/total_samples

    return accuracy


def test(train_root_dir: Path, test_root_dir: Path, train_output_file:Path, test_output_file: Path, model):

    print(model)
    model_path = ROOT / 'checkpoints' / f'{type(model).__name__}.pth'

    model.load_state_dict(torch.load(model_path, map_location='cpu', weights_only=True))
    train_loader, test_loader = load_train_test_data(train_root_dir,
                                                     test_root_dir,
                                                     train_output_file,
                                                     test_output_file,
                                                     256)

    train_acc = evaluate(model, train_loader)
    test_acc = evaluate(model, test_loader)

    print(train_acc, test_acc)


def finetune_params(epochs: int):

    torch.manual_seed(41)
    #batches = [64, 256, 1024]
    lrs = [0.1, 0.00001]

    total_epoch_losses = []
    total_batch_losses = []
    total_train_acc = []
    total_test_acc = []

    # --------------------------- Experiments for batch size finetuning ---------------------------
    for i, lr in enumerate(lrs):
        print((f'-------------------- LR: {lr} --------------------'))
        train_loader, valid_loader = load_train_valid_data(train_data_path=train_root_dir,
                                                           train_csv_path=train_output_file,
                                                           batch_size=256)
        model = ConvNet0()
        batch_losses, epoch_losses, train_acc_list, test_acc_list = train(model=model,
                                                                          train_loader=train_loader,
                                                                          test_loader=valid_loader,
                                                                          epochs=epochs, lr=lr)
                                                                          #save_model_path=save_model_path)

        total_batch_losses.append(batch_losses)
        total_epoch_losses.append(epoch_losses)
        total_train_acc.append(train_acc_list)
        total_test_acc.append(test_acc_list)

    # --------------------------- Plot loss-acc for each bach size ---------------------------
    batch_plot_path = ROOT / 'results' / 'generated' / f'lr_batch_plot.png'
    epoch_plot_path = ROOT / 'results' / 'generated' / f'lr_epoch_plot.png'
    acc_plot_path = ROOT / 'results' / 'generated' / f'lr_acc_plot.png'

    plot_loss_per_batch(batch_losses_list=total_batch_losses, output_path=batch_plot_path)
    plot_loss_per_epoch(epoch_losses_list=total_epoch_losses, output_path=epoch_plot_path)
    plot_accuracy(train_acc_list=total_train_acc, test_acc_list=total_test_acc, output_path=acc_plot_path)
    # ----------------------------------------------------------------------------------------


# ---------------------------------------- CREATE AND LOAD DATA ----------------------------------------------------
def simple_run(batch_size: int, epochs: int, lr: float):

    torch.manual_seed(41)
    train_loader, test_loader = load_train_test_data(train_data_path=train_root_dir, test_data_path=test_root_dir,
                                                     train_csv_path=train_output_file, test_csv_path=test_output_file,
                                                     batch_size=batch_size)

    # ---------------------------------------- CREATE AND TRAIN MODEL --------------------------------------------------
    model = ConvNet3()
    exp = type(model).__name__
    print(model)
    save_model_path = ROOT / 'checkpoints' / f'{type(model).__name__}.pth'
    batch_losses, epoch_losses, train_acc_list, test_acc_list = train(model=model,
                                                                      train_loader=train_loader,
                                                                      test_loader=test_loader,
                                                                      epochs=epochs,
                                                                      lr=lr,
                                                                      save_model_path=save_model_path)
    batch_plot_path = ROOT / 'results' / 'generated' / f'{exp}_batch_plot.png'
    epoch_plot_path = ROOT / 'results' / 'generated' / f'{exp}_epoch_plot.png'
    acc_plot_path = ROOT / 'results' / 'generated' / f'{exp}_acc_plot.png'

    plot_loss_per_batch(batch_losses_list=batch_losses, output_path=batch_plot_path)
    plot_loss_per_epoch(epoch_losses_list=epoch_losses, output_path=epoch_plot_path)
    plot_accuracy(train_acc_list=train_acc_list, test_acc_list=test_acc_list, output_path=acc_plot_path)


if __name__ == '__main__':

    print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
    train_root_dir = ROOT / 'data' / 'seg_train'
    test_root_dir = ROOT / 'data' / 'seg_test'
    train_output_file = ROOT / 'data' / 'train.csv'
    test_output_file = ROOT / 'data' / 'test.csv'

    BATCH_SIZE = 256
    EPOCHS = 20
    LR = 0.001

    #finetune_params(epochs=EPOCHS)
    simple_run(batch_size=BATCH_SIZE, epochs=EPOCHS, lr=LR)
