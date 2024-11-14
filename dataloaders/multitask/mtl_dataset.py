import bisect
import torch
from torch.utils.data import Dataset, IterableDataset
from torch.utils.data._utils.collate import default_collate


class RepeatedPermutationProvider:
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
    
    def __len__(self):
        return len(self.perm)

class SinglePermutationProvider:
    def __init__(self, n):
        self.n = n
        self.idx = 0
        self.perm = torch.randperm(self.n)

    def __iter__(self):
        return self

    def __next__(self):
        val = self.perm[self.idx]
        self.idx += 1
        return val
    
    def __len__(self):
        return len(self.perm)

class MultitaskProductDataset(IterableDataset):
    def __init__(self, datasets):
        super().__init__()
        self.datasets = datasets
        self.max_length = self.get_max_length()
        self.permutations = self.get_permutations()
        self.calls = 0  

    def __iter__(self):
        return self

    def __next__(self):
        if self.calls == self.max_length:
            raise StopIteration
        multi_sample = {ds_idx: ds[next(perm)] for ds_idx, (ds, perm) in enumerate(zip(self.datasets, self.permutations))}
        self.calls += 1
        return multi_sample
    
    def __len__(self):
        return self.max_length
    
    def get_max_length(self):
        max_length = 0
        for dataset in self.datasets:
            if len(dataset) > max_length:
                max_length = len(dataset)
        return max_length
    
    def get_permutations(self):
        permutations = []
        for dataset in self.datasets:
            if len(dataset) == self.max_length:
                permutations.append(SinglePermutationProvider(len(dataset)))
            else:
                permutations.append(RepeatedPermutationProvider(len(dataset)))
        return permutations
    
# class PermutationProvider:
    
#     """ Class      : Create a random permutation sequence to iter through the dataset

#         Arguments  : n
    
#         Attributes : __iter__
#                      __next__    
#     """
#     def __init__(self, n):
#         self.n = n
#         self.idx = n

#     def __iter__(self):
        
#         """ Function   : Make the class' object iterable 
#                          (the iterable way is defined in __next__)

#             Parameters : -
    
#             Return     : -
#         """
#         return self

#     def __next__(self):
#         """ Function   : Get the index to the dataset in order to 
#                          iter through it according to a custom permutation sequence

#             Parameters : -
    
#             Return     : val
#         """
#         if self.idx >= self.n:
#             self.perm = torch.randperm(self.n)
#             self.idx = 0
#         val = self.perm[self.idx]
#         self.idx += 1
#         return val


# class MultitaskProductDataset(IterableDataset):
#     """ Class      : This class is creates the multitask train set
#                      (Inherits from class torch.utils.data.IterableDataset)

#         Arguments  : datasets (list of datasets(object of class torchvision.datasets))
    
#         Attributes : __iter__
#                      __next__    
#     """
#     def __init__(self, datasets):
#         super().__init__()
#         self.datasets = datasets
#         self.permutations = [PermutationProvider(len(ds)) for ds in self.datasets] #list of object of class PermutationProvider

#     def __iter__(self):
#         """ Function   : Make the class' object iterable (how defined in __next__)

#             Parameters : -
    
#             Return     : -
#         """
#         return self

#     def __next__(self):
#         """ Function   : Enumerate the tensors of dataset chosen 
#                          according to the permutation sequence
#                          (0 : tensor, 1 : tensor, ...)

#             Parameters : -
    
#             Return     : (dictionary (keys:int , values:tensors))
#         """
#         return {ds_idx: ds[next(perm)] for ds_idx, (ds, perm) in enumerate(zip(self.datasets, self.permutations))}

def heterogeneous_dict_collate(batch):
    """ Function   : Create a new dictionary from a list of dictionaries 
                     (keys:common_dicts_key , values:tensors[dict_value_1, dict_value_2, ...])

        Parameters : batch (list of dict)
    
        Return     : (dictionary (keys:common_dicts_key() , values:tensors))
    """
    if isinstance(batch[0], dict):
        keys = sum((list(dic.keys()) for dic in batch), [])
        return {key: default_collate([d[key] for d in batch if key in d]) for key in keys}
    raise TypeError
    
class MultitaskSequentialDataset(Dataset):
    """ Class      : This class creates the multitask test set 
                     (Inherits from class torch.utils.data.Dataset)

        Arguments  : datasets (list of datasets(object of class torchvision.datasets))
    
        Attributes : __len__
                     __getitem__ 
                     cumsum   
    """
    def __init__(self, datasets):
        super().__init__()
        self.datasets = datasets
        self.cumulative_sizes = self.cumsum(self.datasets)

    def __len__(self):
        """ Function   : Get the length of the dataset
                         (len(dataset) returns the size of the dataset)

            Parameters : -
    
            Return     : out(tensor)
        """
        return self.cumulative_sizes[-1]

    def __getitem__(self, idx):
        """ Function   : Get the indexing of the dataset
                         (dataset[i] returns the i-th sample)

            Parameters : idx (int)
    
            Return     : (dictionary (keys:int , values:tensors))
        """
        if idx < 0:
            if -idx > len(self):
                raise ValueError("absolute value of index should not exceed dataset length")
            # reverse indexing 
            # etc. len_iterable=100 idx=-12 ==> idx_iterable = len_iterable - idx
            idx = len(self) + idx
        # find the idx 
        dataset_idx = bisect.bisect_right(self.cumulative_sizes, idx)
        if dataset_idx == 0:
            sample_idx = idx
        else:
            sample_idx = idx - self.cumulative_sizes[dataset_idx - 1]
        return {dataset_idx: self.datasets[dataset_idx][sample_idx]}

    @staticmethod
    def cumsum(sequence):
        """ Function   : Calculate the cumulative sum of the sequence

            Parameters : sequence (iterable object)
                         (here - list of tensors)
    
            Return     : r (list of tensors)
        """
        r, s = [], 0
        for e in sequence:
            l = len(e)
            r.append(l + s)
            s += l
        return r

