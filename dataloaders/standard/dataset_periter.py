import torch
from torch.utils.data import IterableDataset


class PermutationProvider:
    def __init__(self, n):
        self.n = n
        self.idx = n

    def __iter__(self):
        return self

    def __next__(self):
        if self.idx >= self.n:
            self.perm = torch.randperm(self.n)
            self.idx = 0
        val = self.perm[self.idx]
        self.idx += 1
        return val


class DatasetPerIter(IterableDataset):
    def __init__(self, dataset):
        super().__init__()
        self.dataset = dataset
        permutations = PermutationProvider(len(dataset))
        self.permutations = iter(permutations)
        
    def __iter__(self):
        return self

    def __next__(self):
        return self.dataset[next(self.permutations)]
