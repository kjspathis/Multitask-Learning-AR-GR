import torch
import torch.nn as nn
from torch.utils.data import Dataset, Subset, DataLoader
from typing import List

import torch
from torch.utils.data import Dataset
from itertools import accumulate

class CrossDataDataset(Dataset):
    def __init__(self, datasets):
        self.datasets = datasets
        self.num_classes_per_dataset = [len(dataset) for dataset in datasets]
        self.num_combined_classes = sum(self.num_classes_per_dataset)
        
        self.class_offsets = [0] + list(accumulate(self.num_classes_per_dataset))

    def __len__(self):
        return self.num_combined_classes

    def __getitem__(self, idx):
        for dataset_idx, class_offset in enumerate(self.class_offsets):
            if idx < class_offset + self.num_classes_per_dataset[dataset_idx]:
                data, label = self.datasets[dataset_idx][idx - class_offset]
                label += class_offset
                return data, label

class UCF101DropAudio(Dataset):
    """ Class      : Drop the audio off the UCF101 videos

        Arguments  : subset    (torch.utils.data.Subset)
                     transform (boolean)
    
        Attributes : __len__     (define the dataset's length)
                     __getitem__ (define the dataset's sample)
    """
    def __init__(self, dataset, transform=True):
        self.dataset = dataset
        self.transform = transform
        
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, index):
        sample = self.dataset[index]
        if self.transform:            
            inputs = sample[0]
            labels = sample[2]
            new_sample = (inputs,labels)
            return new_sample
        else:
            return sample