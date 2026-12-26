import os
import cv2
import csv
import random
import pandas as pd
import torch.utils.data
from pathlib import Path

import matplotlib.pyplot as plt
from collections import Counter
from torchvision import transforms
from torch.utils.data import DataLoader, random_split
from torchvision.transforms import InterpolationMode


ROOT = Path(__file__).resolve().parents[1]


class Dataset(torch.utils.data.Dataset):

    def __init__(self, csv_file, transform=None):
        self.data = pd.read_csv(csv_file)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image_path = self.data.iloc[idx, 1]
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = self.transform(img)
        class_name = self.data.iloc[idx, 2]
        class_idx = self.data.iloc[idx, 3]

        #return img, image_path, class_name, class_idx
        return img, class_idx

    def plot_image_sample(self):
        plt.figure(figsize=(12, 14))
        for i in range(15):
            idx = random.randrange(len(self.data))
            image, class_index = self[idx]
            image_path, class_name = self.data.iloc[idx, 1:3]
            ax = plt.subplot(3, 5, i + 1)
            ax.title.set_text(f'{class_index}.{class_name} - {str(os.path.basename(image_path))}')
            plt.imshow(image.permute(1, 2, 0))
        plt.show()


def create_csv(root_dir: Path, output_file: Path):
    '''
    Create csv file with the following details: file_name, file_path, class_name, class_idx

    :param root_dir: path to folder with images (train/test)
    :param output_file: path to save the csv file
    '''

    class_names_list = [d.name for d in root_dir.iterdir() if d.is_dir()]
    class_names_list.sort()
    #print(class_names_list)
    with open(output_file, 'w', newline='') as f:
        writer = csv.writer(f, delimiter=',')
        writer.writerow(['file_name', 'file_path', 'class_name', 'class_idx'])

        for class_name in class_names_list:

            class_path = os.path.join(root_dir, class_name)
            images_names_list = sorted(n for n in os.listdir(class_path) if n.lower().endswith(('.jpg', '.jpeg', '.png')))
            #print('names:', images_names_list)

            for image_name in images_names_list:
                image_path = os.path.join(root_dir, class_name, image_name)
                #print('full path:', image_path)
                writer.writerow([image_name, image_path, class_name, class_names_list.index(class_name)])


def create_transform():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((140, 140), interpolation=InterpolationMode.BICUBIC)
    ])
    return transform


def create_dataset(data_path: Path, csv_path: Path):
    create_csv(root_dir=data_path, output_file=csv_path)
    dataset = Dataset(csv_file=csv_path, transform=create_transform())

    return dataset


def split_train_valid_set(train_dataset: Dataset, len_train_data: int, len_valid_data: int):
    print((f'Number of total train data: {len(train_dataset)}'))
    #train_class_counter = dict((Counter(sample[1] for sample in train_dataset)))
    #print(train_class_counter)
    new_train_dataset, valid_dataset = random_split(train_dataset, [len_train_data, len_valid_data])

    # Count the number of samples for each class to check the balance
    class_counter = dict((Counter(sample[1] for sample in valid_dataset)))
    sorted_class_counter = dict(sorted(class_counter.items()))
    print(f'Num of validation samples for each class: {sorted_class_counter}')
    print((f'Successfully split train data to {len_train_data} for train and {len_valid_data} for validation') )

    return new_train_dataset, valid_dataset


def load_train_valid_data(train_data_path: Path, train_csv_path: Path, batch_size: int):
    '''
    Creates the train-validation datasets. Split the train dataset
    into train-validation dataset and return dataloaders for train,validation datasets

    :param train_data_path: path/to/train/images/folder
    :param train_csv_path: path/to/train/csv
    :param batch_size:
    :return: train, validation DataLoaders
    '''

    # Create Dataset
    train_dataset = create_dataset(data_path=train_data_path, csv_path=train_csv_path)

    # Define size of train and validation datasets
    len_train_data = len(train_dataset) - (int(len(train_dataset)*0.2))
    len_valid_data = int(len(train_dataset)*0.2)

    new_train_dataset, valid_dataset = split_train_valid_set(train_dataset=train_dataset, len_train_data=len_train_data, len_valid_data=len_valid_data)

    # Create DataLoaders
    train_loader = DataLoader(new_train_dataset, batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=True)

    #print(len(train_loader), len(valid_loader), len(test_loader))
    return train_loader, valid_loader


def load_train_test_data(train_data_path: Path, test_data_path: Path, train_csv_path: Path, test_csv_path: Path, batch_size: int):

    # Create Dataset
    train_dataset = create_dataset(data_path=train_data_path, csv_path=train_csv_path)
    test_dataset = create_dataset(data_path=test_data_path, csv_path=test_csv_path)

    # Create DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True)

    #print(len(train_loader), len(test_loader))
    return train_loader, test_loader


if __name__ == '__main__':

    train_root_dir = ROOT / 'data' / 'seg_train'
    test_root_dir = ROOT / 'data' / 'seg_test'

    train_output_file = ROOT / 'data' / 'train.csv'
    test_output_file = ROOT / 'data' / 'test.csv'

    torch.manual_seed(41)
    BATCH_SIZE = 256

    train_loader, test_loader = load_train_test_data(train_data_path=train_root_dir,
                                                     test_data_path=test_root_dir,
                                                     train_csv_path=train_output_file,
                                                     test_csv_path=test_output_file,
                                                     batch_size=BATCH_SIZE)
    print(len(train_loader))
    print(len(test_loader))

    #print(list(train_loader)[0][1])
    #print(list(valid_loader)[0][1])

    #train_dataset = create_dataset(data_path=train_root_dir, csv_path=train_output_file)
    #train_dataset.plot_image_sample()
