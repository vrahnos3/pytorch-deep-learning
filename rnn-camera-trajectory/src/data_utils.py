import matplotlib.pyplot as plt
from dataset import CameraPoseDataset
from torch.utils.data import DataLoader
from preprocess_data import *
import numpy as np


def load_data(json_file: str, sequence_len: int):
    poses = read_json(json_file)
    oriented_poses, transform = auto_orient_and_center_poses(poses)
    translations = extract_translation_XYZ_from_poses(oriented_poses)
    dataset = CameraPoseDataset(translations, sequence_len)
    dataloader = DataLoader(dataset)

    return dataloader, translations


def prepare_data_for_visualization(dataloader: DataLoader, predictions):
    '''
    iterates through data and convert them in array and suitable shape
    so that can be visualized

    :param dataloader: original data
    :param predictions:
    :return: arrays of original_data, predictions
    '''

    original_data = []
    preds = []
    for (data, tar), pred in zip(dataloader, predictions):
        val = data[0][0]
        val = np.array(val)
        original_data.append(val)
        pred = pred.cpu().detach().numpy()
        preds.append(pred)
    original_data = np.array(original_data)
    preds = np.array(preds)
    preds = preds.reshape(len(preds), 3)

    return original_data, preds


def visualize_3d(translations, predictions, output_path):
    cmap = plt.get_cmap('viridis')
    norm = plt.Normalize(0, len(translations) - 1)
    colors = cmap(norm(range(len(translations))))

    fig = plt.figure(figsize=(20, 14))
    ax = fig.add_subplot(111, projection='3d')

    '''
    # ------------------------------- TRAJECTORY ---------------------------------------------------------------
    # Visualize with colorbar in which each color corresponds to an image so
    # that the trajectory of camera can be identified

    for i in range(1, len(translations)):
        ax.plot(translations[i - 1:i + 1, 0], translations[i - 1:i + 1, 1], translations[i - 1:i + 1, 2],
            color=colors[i], linestyle='-', marker='o', linewidth=0.1, alpha=0.5)

    # ------------------------------------------------------------------------------------------------------------
    '''
    ax.scatter(translations[:, 0], translations[:, 1], translations[:, 2], c='blue', alpha=0.2, label='Original Data')
    ax.scatter(predictions[:, 0], predictions[:, 1], predictions[:, 2], c='red', alpha=0.2, label='Predicted Data')


    # Plot distances if sequence length is >1
    total_length = len(translations)
    prediction_length = len(predictions)
    start_idx = total_length - prediction_length
    for i in range(prediction_length):
        original_idx = start_idx + i
        ax.plot([translations[original_idx, 0], predictions[i, 0]],
                [translations[original_idx, 1], predictions[i, 1]],
                [translations[original_idx, 2], predictions[i, 2]],
                'k--', linewidth=0.5, alpha=0.5)
    # ------------------------------------------------------------------------------------------------------------

    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_zticklabels([])
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    #fig.colorbar(sm, label='Image ID', fraction=0.03, orientation='horizontal')
    plt.legend()
    plt.savefig(output_path)
    #plt.show()


def visualize_2d(translations, predictions, output_path):
    norm = plt.Normalize(0, len(translations) - 1)
    fig, ax = plt.subplots(figsize=(20, 14))

    # Plot the predictions data
    ax.scatter(translations[:, 0], translations[:, 1], c='blue', alpha=0.2, label='Original Data')
    ax.scatter(predictions[:, 0], predictions[:, 1], c='red', alpha=0.2, label='Predicted Data')

# ------------------------------------------------------------------------------------------------------------
    # Plot distances
    total_length = len(translations)
    prediction_length = len(predictions)
    start_idx = total_length - prediction_length
    for i in range(prediction_length):
        original_idx = start_idx + i
        ax.plot([translations[original_idx, 0], predictions[i, 0]],
                [translations[original_idx, 1], predictions[i, 1]],
                'k--', linewidth=0.5, alpha=0.5)
# ------------------------------------------------------------------------------------------------------------

    # Draw lines between each original and predicted point
    #for i in range(len(translations)):
    #    ax.plot([translations[i, 1], predictions[i, 1]], [translations[i, 2], predictions[i, 2]],
    #            'k--', linewidth=0.5, alpha=0.5)

    ax.set_xlabel('X')
    ax.set_ylabel('Y')

    sm = plt.cm.ScalarMappable(norm=norm)
    sm.set_array([])
    plt.legend()
    plt.savefig(output_path)
    #plt.show()


def plot_loss_per_epoch(epoch_losses_list, output_path: str):
    plt.figure(figsize=(10, 6))
    plt.plot(epoch_losses_list)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Loss per Epoch')
    #plt.legend()
    plt.savefig(output_path)
    # plt.show()
