import numpy as np
from torch.utils.data import Dataset, Subset, DataLoader
from tqdm import tqdm
from typing import List, Tuple, Dict

from utils.utils import save_something_pickle, get_something_pickle


def seperate_UCF101_in_tasks()-> Tuple[List[List[int]], List[int], Dict[int, int]]:
    """Custom Seperation of UCF101 dataset to the following tasks

    Returns:
        Tuple[List[List[int]], List[int], Dict[int, int]]: the seperated tasks, the number of outputs for each task, the mapping of the classes
    """
    ucf101_task_face = [0,1,12,13,33,38,77]
    ucf101_task_hands = [19,20,24,26,27,30,34,35,44,45,*range(55,67),70,92,94,99,100]
    ucf101_task_feet = [46,47,50,79,83,84,93]
    ucf101_task_fullbody = [*range(2,12),*range(14,19),21,22,23,25,28,29,31,32,36,37,*range(39,44),48,49,*range(51,55),67,68,69,*range(71,77),78,80,81,82,*range(85,92),*range(95,99)]
    ucf101_task_seperation_helper = [ucf101_task_face, ucf101_task_hands, ucf101_task_feet, ucf101_task_fullbody]
    ucf101_task_outputs_helper = [len(ucf101_task_face), len(ucf101_task_hands), len(ucf101_task_feet), len(ucf101_task_fullbody)]
    ucf101_mapped_classes_helper = {}
    for i in range(0,101):
        if(i in ucf101_task_face):
            ucf101_mapped_classes_helper[i] = ucf101_task_face.index(i)
        if(i in ucf101_task_hands):
            ucf101_mapped_classes_helper[i] = ucf101_task_hands.index(i)
        if(i in ucf101_task_feet):
            ucf101_mapped_classes_helper[i] = ucf101_task_feet.index(i)
        if(i in ucf101_task_fullbody):
            ucf101_mapped_classes_helper[i] = ucf101_task_fullbody.index(i)
    return ucf101_task_seperation_helper, ucf101_task_outputs_helper, ucf101_mapped_classes_helper

def ucf101_get_class_changer(dataset_set, file_name, load_or_store):
    """ Get the id where the class type changes in the dataset

    Args:
        dataset_set (_type_): _description_
        file_name (_type_): _description_
        load_or_store (_type_): _description_

    Returns:
        _type_: _description_
    """
        
    if(load_or_store=="load"):
        class_changer = get_something_pickle(file_name)

    if(load_or_store=="store"):
        class_changer_helper = []
        class_checker = dataset_set[0][2]
        for i, (video, audio, label) in enumerate(tqdm(dataset_set)):
            if(label != class_checker):
                class_changer_helper.append(i)
                class_checker = label

        class_changer = [0]+class_changer_helper+[len(dataset_set)]
        save_something_pickle(class_changer, file_name)
    return class_changer

def ucf101_get_class_indices(class_changer, dataset_set, simple_or_double):
    """ Function   : Get the indices for each class of the dataset

        Parameters : class_changer (iterable object)
                     dataset_set (here - list of tensors)
    
        Return     : class_indices (list of ints)
    """
    # 1. Get the classes distribution
    # 2. Create indices to make the Subsets 
    if(simple_or_double=="simple"):
        class_indices = []
        for i in range(0,len(class_changer)-1):
            begging = class_changer[i]
            ending = class_changer[i+1]
            class_indices.append(np.arange(begging,ending, 1))
    elif(simple_or_double=="double"):
        class_indices, head_indices = [], []
        for i in range(0,len(class_changer)-1):
            begging = class_changer[i]
            ending = class_changer[i+1]
            if(i<101):
                head_indices.append(np.arange(begging,ending, 1))
            else:
                tail_indices = np.arange(begging,ending, 1)
                indices = np.concatenate((head_indices[i-101],tail_indices),axis=0)
                class_indices.append(indices.tolist())
    return class_indices

def ucf101_random_train_val_test_split(total_class_indices):
    """ Function   : Get the indices for each class of the dataset

        Parameters : class_changer (iterable object)
                     dataset_set (here - list of tensors)
    
        Return     : class_indices (list of ints)
    """
    train_class_indices, val_class_indices, test_class_indices= [], [], []
    for class_indices in total_class_indices:
        class_size = len(class_indices)
        train_split = np.random.uniform(0.59, 0.75)
        val_split = np.random.uniform(0.09, 0.20)
        train_size = int(train_split * class_size)
        val_size = int(val_split * class_size)
        test_size = class_size - train_size - val_size
        
        shuffled_indices = np.random.permutation(class_indices)
        train_class_indices.append(shuffled_indices[:train_size])
        val_class_indices.append(shuffled_indices[train_size:train_size+val_size])
        test_class_indices.append(shuffled_indices[train_size+val_size:])
    return train_class_indices, val_class_indices, test_class_indices

def ucf101_create_subsets_per_class(dataset_set, total_class_indices):
    """ Function   : Get the indices for each class of the dataset

        Parameters : class_changer (iterable object)
                     dataset_set (here - list of tensors)
    
        Return     : class_indices (list of ints)
    """
    ucf101_subsets_per_class = []
    for class_indices in total_class_indices:
        ucf101_subsets_per_class.append(Subset(dataset_set, class_indices))
    return ucf101_subsets_per_class

def ucf101_get_subsets_per_task(dataset_set, class_indices, task_seperation):
    """ Function   : Get the indices for each class of the dataset

        Parameters : class_changer (iterable object)
                     dataset_set (here - list of tensors)
    
        Return     : class_indices (list of ints)
    """
    subsets_per_task = []
    for task in task_seperation:
        task_indices = []
        for class_idx in task:
            for sample_idx in class_indices[class_idx]:
                task_indices.append(sample_idx)
        subsets_per_task.append(Subset(dataset_set, task_indices))
    return subsets_per_task

def ucf101_filter_datasets(subsets_per_task, mapped_classes):
    """ Function   : Get the indices for each class of the dataset

        Parameters : class_changer (iterable object)
                     dataset_set (here - list of tensors)
    
        Return     : class_indices (list of ints)
    """
    filtered_sets_per_task = []
    for subset in subsets_per_task:
        filtered_sets_per_task.append(UCF101FilteredDataset(subset, mapped_classes))
    return filtered_sets_per_task

def ucf101_get_dataloaders_per_task(datasets_per_task, batch_size):
    dataloaders_per_task = []
    for task_dataset in datasets_per_task:
        dataloaders_per_task.append(DataLoader(task_dataset,batch_size=batch_size,shuffle=True))
    return dataloaders_per_task

class UCF101FilteredDataset(Dataset):
    """ Class      : Drop the audio off the UCF101 videos

        Arguments  : subset    (torch.utils.data.Subset)
                     transform (boolean)
    
        Attributes : __len__     (define the dataset's length)
                     __getitem__ (define the dataset's sample)
    """
    def __init__(self, subset, ucf101_classes_dict, transform=True):
        
        self.subset = subset
        self.ucf101_classes_dict = ucf101_classes_dict
        self.transform = transform
        #self.map_of_classes = self.map_classes_to_indices()
        
    def __len__(self):
        return len(self.subset)
    
    def __getitem__(self, index):
        sample = self.subset[index]
        if self.transform:            
            inputs = sample[0]
            #labels = self.map_old_to_new_class(self.map_of_classes, sample[2])
            labels = self.ucf101_classes_dict[sample[2]]
            new_sample = (inputs,labels)
            return new_sample
        else:
            return sample
