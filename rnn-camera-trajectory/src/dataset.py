import torch
from torch.utils.data import Dataset


class CameraPoseDataset(Dataset):
    def __init__(self, data, seq_len):
        self.data = data
        self.seq_len = seq_len

    def __len__(self):
        return len(self.data) - self.seq_len

    def __getitem__(self, idx):
        input_seq = torch.tensor(self.data[idx: idx + self.seq_len], dtype=torch.float32)
        target = torch.tensor(self.data[idx + self.seq_len], dtype=torch.float32)
        return input_seq, target
