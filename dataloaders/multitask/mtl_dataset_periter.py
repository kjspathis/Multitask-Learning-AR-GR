import bisect
import torch
import torch.nn as nn
from torch.utils.data import Dataset, IterableDataset, ConcatDataset
from torch.utils.data._utils.collate import default_collate

    
class PermutationProvider:
    
    """ Class      : Create a random permutation sequence to iter through the dataset

        Arguments  : n
    
        Attributes : __iter__
                     __next__    
    """
    def __init__(self, n):
        self.n = n
        self.idx = n

    def __iter__(self):
        
        """ Function   : Make the class' object iterable 
                         (the iterable way is defined in __next__)

            Parameters : -
    
            Return     : -
        """
        return self

    def __next__(self):
        """ Function   : Get the index to the dataset in order to 
                         iter through it according to a custom permutation sequence

            Parameters : -
    
            Return     : val
        """
        if self.idx >= self.n:
            self.perm = torch.randperm(self.n)
            self.idx = 0
        val = self.perm[self.idx]
        self.idx += 1
        return val


class MultitaskProductDatasetPerIter(IterableDataset):
    """ Class      : This class is creates the multitask train set
                     (Inherits from class torch.utils.data.IterableDataset)

        Arguments  : datasets (list of datasets(object of class torchvision.datasets))
    
        Attributes : __iter__
                     __next__    
    """
    def __init__(self, datasets):
        super().__init__()
        self.datasets = datasets
        self.permutations = [PermutationProvider(len(ds)) for ds in self.datasets] #list of object of class PermutationProvider

    def __iter__(self):
        """ Function   : Make the class' object iterable (how defined in __next__)

            Parameters : -
    
            Return     : -
        """
        return self

    def __next__(self):
        """ Function   : Enumerate the tensors of dataset chosen 
                         according to the permutation sequence
                         (0 : tensor, 1 : tensor, ...)

            Parameters : -
    
            Return     : (dictionary (keys:int , values:tensors))
        """
        return {ds_idx: ds[next(perm)] for ds_idx, (ds, perm) in enumerate(zip(self.datasets, self.permutations))}

###############################################################################################################################################################

class DatasetRepeater:
    def __init__(self, dataset_len) -> None:
        self.dataset_len = dataset_len
        self.index = -1

    def __iter__(self):
        return self
    
    def __next__(self):
        if self.index < self.dataset_len:
            self.index += 1
        else:
            self.index = 0
        return self.index

class MultitaskTrainDatasetPerIter(IterableDataset):
    """ Class      : This class is creates the multitask train set
                     (Inherits from class torch.utils.data.IterableDataset)

        Arguments  : datasets (list of datasets(object of class torchvision.datasets))
    
        Attributes : __iter__
                     __next__    
    """
    def __init__(self, datasets):
        super().__init__()
        self.datasets = datasets
        self.iterations = [DatasetRepeater(len(ds)) for ds in self.datasets] 

    def __iter__(self):
        """ Function   : Make the class' object iterable (how defined in __next__)

            Parameters : -
    
            Return     : -
        """
        return self

    def __next__(self):
        """ Function   : Enumerate the tensors of dataset chosen 
                         according to the permutation sequence
                         (0 : tensor, 1 : tensor, ...)

            Parameters : -
    
            Return     : (dictionary (keys:int , values:tensors))
        """
        return {ds_idx: ds[next(iteration)] for ds_idx, (ds, iteration) in enumerate(zip(self.datasets, self.iterations))}

###########################################################################################################################################################################
    
# class MultitaskEvaluationDatasetPerIter(Dataset):
#     def __init__(self, datasets):
#         super().__init__()
#         self.datasets = datasets
#         self.total_dataset = self.get_total_dataset(self.datasets)
#         self.datasets_lengths = self.get_datasets_lengths(self.datasets)
#         self.dataset_chooser = 0
    
#     def get_total_dataset(self, datasets):
#         total_dataset = ConcatDataset(datasets)
#         return total_dataset
    
#     def get_datasets_lengths(self, datasets):
#         dataset_step = 0
#         datasets_lengths = []
#         for dataset in datasets:
#             dataset_step += len(dataset)
#             datasets_lengths.append(dataset_step)
#         return datasets_lengths
    
#     def __len__(self):
#         return len(self.total_dataset)

#     def __getitem__(self, idx):
#         sample = {}
#         if idx < self.datasets_lengths[self.dataset_chooser]:
#             sample[self.dataset_chooser] = self.total_dataset[idx]
#         else:
#             self.dataset_chooser += 1
#             sample[self.dataset_chooser] = self.total_dataset[idx]
#         return sample

class MultitaskEvaluationDatasetPerIter(Dataset):
    def __init__(self, datasets):
        super().__init__()
        self.datasets = datasets
        self.total_dataset = self.get_total_dataset(self.datasets)
        self.datasets_lengths = self.get_datasets_lengths(self.datasets)
        self.dataset_chooser = 0
    
    def get_total_dataset(self, datasets):
        total_dataset = ConcatDataset(datasets)
        return total_dataset
    
    def get_datasets_lengths(self, datasets):
        dataset_step = 0
        datasets_lengths = []
        for dataset in datasets:
            dataset_step += len(dataset)
            datasets_lengths.append(dataset_step)
        return datasets_lengths
    
    def __len__(self):
        """ Function   : Get the length of the dataset
                         (len(dataset) returns the size of the dataset)

            Parameters : -
    
            Return     : out(tensor)
        """
        # datasets_length = 0
        # for dataset in self.datasets:
        #     datasets_length += len(dataset)
        # return datasets_length
        return len(self.total_dataset)

    def __getitem__(self, idx):
        """ Function   : Get the indexing of the dataset
                         (dataset[i] returns the i-th sample)

            Parameters : idx (int)
    
            Return     : (dictionary (keys:int , values:tensors))
        """
        # sample = {}
        # if idx < self.datasets_lengths[self.dataset_chooser]:
        #     sample[self.dataset_chooser] = self.datasets[self.dataset_chooser][idx]
        # else:
        #     self.dataset_chooser += 1
        #     sample[self.dataset_chooser] = self.datasets[self.dataset_chooser][idx - self.datasets_lengths[self.dataset_chooser - 1]]
        # return sample
        sample = {}
        if idx < self.datasets_lengths[self.dataset_chooser]:
            sample[self.dataset_chooser] = self.total_dataset[idx]
        else:
            self.dataset_chooser += 1
            sample[self.dataset_chooser] = self.total_dataset[idx]
        
        if idx == len(self.total_dataset) - 1:
            self.dataset_chooser = 0
        return sample

def multidicts_collate_fn(batch):
    # The batch is a list of dictionaries, where each dictionary corresponds to a sample
    same_key = list(batch[0].keys())[0]
    new_batch_info = []
    for sample in batch:
        key, value = list(sample.items())[0]
        if key == same_key:
            new_batch_info.append(value)
    new_batch = {same_key: default_collate(new_batch_info)}
    return new_batch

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
    
class MultitaskSequentialDatasetPerIter(Dataset):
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
