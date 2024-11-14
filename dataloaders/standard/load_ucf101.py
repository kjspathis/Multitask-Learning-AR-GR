import torch
import torch.nn as nn
from torch.utils.data import Dataset, ConcatDataset, random_split 
from torchvision import transforms
from torchvision.datasets import UCF101
from typing import Any, Callable, List, Optional, Sequence, Tuple, Type, Union, Dict


def ucf101_custom_collate(batch: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Drop the audio from the batch

    Args:
        batch (List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]): sample of the dataset

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: batch without the audio
    """
    filtered_batch = []
    for video, _, label in batch:
        filtered_batch.append((video, label))
    return torch.utils.data.dataloader.default_collate(filtered_batch)

def ucf101_custom_train_test_split(
        root: str, 
        annotation: str, 
        frames: int, 
        steps: int
    ) -> Tuple[Dataset, Dataset]:
    """ Function   : Split the UCF101 dataset in train, validation and test set

        Parameters : root (str)
                     annotation (str)
                     frames (int)
                     steps (int)
                     train_split (float)
                     val_split (float)
                     test_split (float)
    
        Return     : ucf101_totalset_0 ()
                     ucf101_trainset_0 ()
                     ucf101_valset_0 ()
                     ucf101_testset_0 ()
    """
    tfs = transforms.Compose([
        transforms.Lambda(lambda x: x / 255.),
        #transforms.Lambda(lambda x: x.permute(0, 3, 1, 2)),
        transforms.Lambda(lambda x: x.permute(3, 0, 1, 2)),
        transforms.Lambda(lambda x: nn.functional.interpolate(x, (256, 256)))
    ])
    
    ucf101_trainset = UCF101(
        root=root, 
        annotation_path=annotation, 
        frames_per_clip=frames, 
        step_between_clips=steps, 
        train=True, 
        transform=tfs
    )

    ucf101_testset = UCF101(
        root=root, 
        annotation_path=annotation, 
        frames_per_clip=frames, 
        step_between_clips=steps, 
        train=False, 
        transform=tfs
    )
    
    return ucf101_trainset, ucf101_testset

def ucf101_custom_train_val_test_split(
        root: str, 
        annotation: str, 
        frames: int, 
        steps: int, 
        train_split: float, 
        val_split: float, 
        test_split: float
    ) -> Tuple[Dataset, Dataset, Dataset, Dataset]:
    """ Function   : Split the UCF101 dataset in train, validation and test set

        Parameters : root (str)
                     annotation (str)
                     frames (int)
                     steps (int)
                     train_split (float)
                     val_split (float)
                     test_split (float)
    
        Return     : ucf101_totalset_0 ()
                     ucf101_trainset_0 ()
                     ucf101_valset_0 ()
                     ucf101_testset_0 ()
    """
    tfs = transforms.Compose([
        transforms.Lambda(lambda x: x / 255.),
        transforms.Lambda(lambda x: x.permute(0, 3, 1, 2)),
        transforms.Lambda(lambda x: nn.functional.interpolate(x, (256, 256)))
    ])

    ucf101_trainset_helper = UCF101(
        root=root, 
        annotation_path=annotation, 
        frames_per_clip=frames, 
        step_between_clips=steps, 
        train=True, 
        transform=tfs
    )
    
    ucf101_testset_helper = UCF101(
        root=root, 
        annotation_path=annotation, 
        frames_per_clip=frames, 
        step_between_clips=steps, 
        train=False, 
        transform=tfs
    )
    
    ucf101_totalset_0 = ConcatDataset([ucf101_trainset_helper, ucf101_testset_helper])
    
    dataset_size = len(ucf101_totalset_0)
    train_size = int(train_split * dataset_size)
    val_size = int(val_split * dataset_size)
    test_size = dataset_size - train_size - val_size
    
    ucf101_trainset_0, ucf101_valset_0, ucf101_testset_0 = random_split(ucf101_totalset_0, [train_size, val_size, test_size])
    
    return ucf101_totalset_0, ucf101_trainset_0, ucf101_valset_0, ucf101_testset_0


# workspace_path = "/media/user/My Passport/NTUA/datasets/UCF101_2/"
# ucf101_root_path = workspace_path+"root"
# ucf101_annotation_path = workspace_path+"train_test_list"
# ucf101_frames = 25
# uc101_steps = 25

# tfs = transforms.Compose([
#     transforms.Lambda(lambda x: x / 255.),
#     transforms.Lambda(lambda x: x.permute(0, 3, 1, 2)),
#     transforms.Lambda(lambda x: nn.functional.interpolate(x, (256, 256)))
# ])

# ucf101_trainset = UCF101(
#     root=ucf101_root_path, 
#     annotation_path=ucf101_annotation_path, 
#     frames_per_clip=ucf101_frames, 
#     step_between_clips=uc101_steps, 
#     train=True, 
#     transform=tfs
# )

# sample = ucf101_trainset[0]
# video, label = sample[0], sample[1]
# print("The video shape is:", video.shape)
# print("type video:", type(video))
# print("type video frame:", type(video[0]))
# #print("The label is:", label)

# from torch.utils.data import DataLoader

# ucf101_batch_size = 32
# ucf101_total_trainloader = DataLoader(ucf101_trainset, batch_size=ucf101_batch_size, shuffle=True, collate_fn=ucf101_custom_collate)

# batch_0 = next(iter(ucf101_total_trainloader))
# print("type batch_0:", type(batch_0))
# print("type batch_0[0]:", type(batch_0[0]), "shape", batch_0[0].shape)
# print("type batch_0[0][0]:", type(batch_0[0][0]), "shape", batch_0[0][0].shape)


# import matplotlib.pyplot as plt
# import cv2
# plt.imshow(video[0].permute(1, 2, 0))
# plt.show()

# ucf101_totalset, ucf101_trainset, ucf101_valset, ucf101_testset = ucf101_custom_train_val_test_split(
#     root=ucf101_root_path, 
#     annotation=ucf101_annotation_path,
#     frames=ucf101_frames, 
#     steps=uc101_steps, 
#     train_split=0.6, 
#     val_split=0.2, 
#     test_split=0.2
# )

# for i in range(0, len(ucf101_valset)):
#     sample = ucf101_valset[i]
#     #video, label = sample[0], sample[1]
#     label = sample[2]
#     print(f"idx {i} label {label}")
#     print(f"idx {i} type label {type(label)}")
#     print(100*"-")
# print(f"length of ucf101_validset is {len(ucf101_valset)}")