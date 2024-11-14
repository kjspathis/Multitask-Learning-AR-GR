import cv2
import numpy as np
import os
import random
import re
import sys
import torch
import torch.nn as nn
from torch.utils.data import Dataset, IterableDataset
from typing import List, Tuple


#####################################################################################################################################################################
###                                                            Multimodal Multitask Datasets                                                                      ###
#####################################################################################################################################################################

# class DatasetShuffler:
#     def __init__(self, dataset_len) -> None:
#         self.dataset_len = dataset_len
#         self.permutations = torch.randperm(self.dataset_len)
#         self.idx = 0

#     def __iter__(self):
#         return self

#     def __next__(self):
#         new_idx = self.permutations[self.idx]
#         self.idx += 1
#         return new_idx

# class MultiModalDatasetPerIter(IterableDataset):
#     def __init__(self, dataset):
#         super().__init__()
#         self.dataset = dataset
#         self.dataset_len = len(dataset)
#         self.permutations = PermutationProvider(self.dataset_len)

#     def __iter__(self):
#         return self

#     def __next__(self):
#         return self.dataset[next(self.permutations)]

# class MultiModalDatasetPerIter(Dataset):
#     def __init__(self, dataset):
#         self.dataset = dataset
#         self.dataset_len = len(dataset)
#         self.indices = list(range(self.dataset_len))
#         self.shuffle_indices()

#     def shuffle_indices(self):
#         random.shuffle(self.indices)

#     def __len__(self):
#         return self.dataset_len

#     def __getitem__(self, index):
#         if index < self.dataset_len:
#             index = self.indices[index]
#         else:
#             # If we've reached the end of the dataset, reshuffle indices and start over
#             self.shuffle_indices()
#             index = self.indices[0]

#         # Get the corresponding data item from the dataset
#         data_item = self.dataset[index]

#         return data_item

class MultiModalDatasetPerIter(IterableDataset):
    def __init__(self, dataset):
        self.dataset = dataset
        self.dataset_len = len(dataset)
        self.indices = list(range(self.dataset_len))
        self.shuffle_indices()

    def shuffle_indices(self):
        random.shuffle(self.indices)

    def __len__(self):
        return self.dataset_len

    def __iter__(self):
        return self

    def __next__(self):
        return self.get_next_data_item()

    def get_next_data_item(self):
        if self.indices:
            index = self.indices.pop(0)
            data_item = self.dataset[index]
            return data_item
        else:
            # If we've reached the end of the dataset, reshuffle indices and start over
            self.indices = list(range(self.dataset_len))
            self.shuffle_indices()
            index = self.indices.pop(0)
            data_item = self.dataset[index]
            return data_item

    def __getitem__(self, index):
        return self.get_next_data_item()

    
class MultimodalRGBD(Dataset):
    def __init__(
            self,
            path_to_dataset_rgb: str,
            path_to_dataset_depth: str,
            frames_per_clip: int = 32,
            pretrained_or_simple: str = "pretrained"
        ) -> None:
        """ Constructor of the MultimodalRGBD dataset class
            Note: The dataset must have the following structure and naming convention ("class_<class_id>_uid_<uid>_<rgb_or_depth>.avi"):
            |--- rgb
            |    |--- train
            |    |    |--- class_1
            |    |    |    |--- class_1_uid_<random_int>_rgb.avi
            |    |    |    |--- ...
            |    |    |--- class_2
            |    |    |    |--- class_2_uid_<random_int>_rgb.avi
            |    |    |    |--- ...
            |    |    |--- ...
            |    |--- valid
            |    |    |--- class_1
            |    |    |    |--- class_1_uid_<random_int>_rgb.avi
            |    |    |    |--- ...
            |    |    |--- class_2
            |    |    |    |--- class_2_uid_<random_int>_rgb.avi
            |    |    |    |--- ...
            |    |    |--- ...  
            |    |--- test
            |    |    |--- class_1
            |    |    |    |--- class_1_uid_<random_int>_rgb.avi
            |    |    |    |--- ...
            |    |    |--- class_2
            |    |    |    |--- class_2_uid_<random_int>_rgb.avi
            |    |    |    |--- ...
            |    |    |--- ...
            |--- depth
            |    |--- train
            |    |    |--- class_1
            |    |    |    |--- class_1_uid_<random_int>_depth.avi
            |    |    |    |--- ...
            |    |    |--- class_2
            |    |    |    |--- class_2_uid_<random_int>_depth.avi
            |    |    |    |--- ...
            |    |    |--- ...
            |    |--- valid
            |    |    |--- class_1
            |    |    |    |--- class_1_uid_<random_int>_depth.avi
            |    |    |    |--- ...
            |    |    |--- class_2
            |    |    |    |--- class_2_uid_<random_int>_depth.avi
            |    |    |    |--- ...
            |    |    |--- ...  
            |    |--- test
            |    |    |--- class_1
            |    |    |    |--- class_1_uid_<random_int>_depth.avi
            |    |    |    |--- ...
            |    |    |--- class_2
            |    |    |    |--- class_2_uid_<random_int>_depth.avi
            |    |    |    |--- ...
            |    |    |--- ...
        """
        super().__init__()
        self.path_to_dataset_rgb = path_to_dataset_rgb
        self.path_to_dataset_depth = path_to_dataset_depth
        self.frames_per_clip = frames_per_clip
        self.pretrained_or_simple = pretrained_or_simple
        self.videopaths_labels_samples_rgb, self.videopaths_labels_samples_depth = self.make_dataset(
            path_to_videos_rgb=self.path_to_dataset_rgb,
            path_to_videos_depth=self.path_to_dataset_depth
        )
        #self.index = -1
        rgb_ds_len = len(self.videopaths_labels_samples_rgb)
        depth_ds_len = len(self.videopaths_labels_samples_depth)
        assert rgb_ds_len == depth_ds_len, "The rgb and depth datasets are not the same length"
        self.dataset_len = rgb_ds_len
        #self.permutations = DatasetShuffler(dataset_len=self.dataset_len)
        self.permutations = list(range(self.dataset_len))
        random.shuffle(self.permutations)
    
    def get_video_label(self, video_filename: str) -> int:
        """ Get the label of the video

        Args:
            video_filename (str): path to the video

        Returns:
            int: label of the video
        """
        match = re.search(r'class_(\d+)', video_filename)
        if match:
            # DONT FORGET TO SUBSTRACT 1 FROM THE CLASS ID
            class_id = int(match.group(1))
        else:
            print("No class ID found in the input string.")
        return class_id
    
    def get_video_uid(self, video_filename: str) -> int:
        """ Get the uid of the video

        Args:
            video_filename (str): path to the video

        Returns:
            int: uid of the video
        """
        match = re.search(r'uid_(\d+)', video_filename)
        if match:
            uid = int(match.group(1))
        else:
            print("No uid found in the input string.")
        return uid
    
    def get_video_label_and_uid(self, filename) -> Tuple[int, int]:
        """ Get the label and uid of the video

        Args:
            filename (str): path to the video

        Returns:
            Tuple[int, int]: label and uid of the video
        """
        label = self.get_video_label(video_filename=filename)
        uid = self.get_video_uid(video_filename=filename)
        return label, uid
    
    def get_max_label(self) -> int:
        """ Get the maximum label of the dataset

        Returns:
            int: the maximum label of the dataset
        """
        max_label_rgb = 0
        for video_path, label in self.videopaths_labels_samples_rgb:
            if label > max_label_rgb:
                max_label_rgb = label
        max_label_depth = 0
        for video_path, label in self.videopaths_labels_samples_depth:
            if label > max_label_depth:
                max_label_depth = label
        
        assert max_label_rgb == max_label_depth, "The max label of the rgb dataset is different from the max label of the depth dataset"
        max_label = max_label_rgb
        return max_label
    
    def make_dataset(self, path_to_videos_rgb: str, path_to_videos_depth: str) -> Tuple[List[str], List[int]]:
        """ Get the paths of the videos

        Args:
            path_to_videos (str): path to the videos

        Returns:
            Tuple[List[str], List[int]]: list of video paths, list of video labels
        """
        rgb_video_paths = []
        for root, _, files_or_folders in os.walk(path_to_videos_rgb):
            for file_or_folder in files_or_folders:
                if ".avi" in file_or_folder:
                    video_avi_file_path = os.path.join(root, file_or_folder)
                    rgb_video_paths.append(video_avi_file_path)
        sorted_rgb_video_paths = sorted(rgb_video_paths, key=lambda filename: self.get_video_label_and_uid(filename=filename))

        depth_video_paths = []
        for root, _, files_or_folders in os.walk(path_to_videos_depth):
            for file_or_folder in files_or_folders:
                if ".avi" in file_or_folder:
                    video_avi_file_path = os.path.join(root, file_or_folder)
                    depth_video_paths.append(video_avi_file_path)
        sorted_depth_video_paths = sorted(depth_video_paths, key=lambda filename: self.get_video_label_and_uid(filename=filename))
        
        rgb_samples, depth_samples = [], []
        for i in range(len(sorted_rgb_video_paths)):
            rgb_test_ = sorted_rgb_video_paths[i].replace("rgb.avi","")
            rgb_test = rgb_test_.split("/")[-1]
            depth_test_ = sorted_depth_video_paths[i].replace("depth.avi","")
            depth_test = depth_test_.split("/")[-1]
            assert rgb_test == depth_test, f"The rgb and depth videos are not the same! \n rgb: {rgb_test} \n depth: {depth_test}"
            video_label = self.get_video_label(video_filename=sorted_rgb_video_paths[i])
            rgb_samples.append((sorted_rgb_video_paths[i], video_label))
            depth_samples.append((sorted_depth_video_paths[i], video_label))
        return rgb_samples, depth_samples
        
    def get_new_video_indices(
            self,
            video_total_frames: int, 
            number_of_frames: int               
        ) -> List[np.ndarray]:
        """ Get the indices of the frames to keep

        Args:
            video_total_frames (int): the total number of frames of the video
            number_of_frames (int): the number of frames to keep for each video

        Returns:
            List[np.ndarray]: list of arrays of the indices of the frames to keep
        """
        video_frames_indices = []
        number_of_steps = video_total_frames // number_of_frames # for example 101 // 25 = 4
        video_median = video_total_frames // 2
        half_number_of_frames = (number_of_steps * number_of_frames) // 2
        video_start = video_median - half_number_of_frames
        video_end = video_median + half_number_of_frames
        for step in range(0, number_of_steps):
            video_frames_indices_step = np.arange(video_start + step, video_end + step, number_of_steps).tolist()
            video_frames_indices.append(video_frames_indices_step)
        return video_frames_indices
    
    def transform_frame(self, frame: np.ndarray) -> torch.Tensor:
        """ Transform a frame

        Args:
            frame (np.ndarray): a frame

        Returns:
            torch.Tensor: the transformed frame
        """
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # Rescale values to [0.0, 1.0]
        frame = frame.astype(np.float32) / 255.0

        # Normalize using mean and std
        mean = [0.43216, 0.394666, 0.37645]
        std = [0.22803, 0.22145, 0.216989]
        frame = (frame - mean) / std

        frame = torch.tensor(frame, dtype=torch.float32)
        frame = frame.permute(2, 0, 1)
        
        return frame
    
    def get_video_frames(self, video_path: str) -> torch.Tensor:
        """ Get the frames of a video

        Args:
            video_path (str): path to the video

        Returns:
            torch.Tensor: the frames of the video
        """
        try:
            frame_list = []
            video_capture = cv2.VideoCapture(video_path)
            
            if not video_capture.isOpened():
                print("Error opening video stream or file")

            while video_capture.isOpened():
                another_frame, frame = video_capture.read()
                if not another_frame:
                    break
                frame = self.transform_frame(frame)
                # Ensure that all frames have the same shape (H, W, C)
                if len(frame_list) > 0 and frame.shape != frame_list[0].shape:
                    print("WTF BRO"*10)
                    raise ValueError("Frames have inconsistent shapes")
                frame_list.append(frame)
                del frame  

            num_frames = len(frame_list)
            video_capture.release()
            cv2.destroyAllWindows()

            assert num_frames == self.frames_per_clip, "frames of a video are NOT equal to the frames per clip selected"

        except Exception as e:
            raise ValueError("An exception occurred while loading video: %s", str(e))

        return frame_list
    
    def get_video(self, video_path: str) -> torch.Tensor:
        """ Convert the video path to a tensor of shape (C, T, H, W)

        Args:
            video_path (str): path to the video

        Returns:
            torch.Tensor: video sample
        """
        frames = self.get_video_frames(video_path=video_path)
        video = torch.stack(frames)
        video = video.permute(1, 0, 2, 3)
        del frames
        return video
    
    def __len__(self):
        """ Get the length of the dataset

        Returns:
            int: the length of the dataset
        """
        return self.dataset_len
    
    def __getitem__(self, idx):
        """ Get an item from the dataset

        Args:
            idx (int): index of the item

        Returns:
            Tuple[torch.Tensor, torch.Tensor] : video, label
        """ 
        index = self.permutations[idx]
        rgb_video_path, rgb_label = self.videopaths_labels_samples_rgb[index]
        depth_video_path, depth_label = self.videopaths_labels_samples_depth[index]
        assert rgb_label == depth_label, "The depth and rgb labels are not the same"
        label = rgb_label
        rgb_video = self.get_video(video_path=rgb_video_path)
        depth_video = self.get_video(video_path=depth_video_path)
        item = [(rgb_video, depth_video), label]
        return item

def rgbd_custom_train_val_test_split(path_to_dataset: str, split_chooser: str) -> Tuple[MultimodalRGBD, MultimodalRGBD, MultimodalRGBD]:
    """ Split the IsoGD dataset into train, validation and test sets

    Args:
        path_to_dataset (str): path to the dataset
        rgb_or_depth (str): choose between "rgb", "depth" or "rgb_n_depth"
        number_of_frames (int): choose the number of frames to keep
        number_of_steps (int): choose the number of steps to skip

    Returns:
        Tuple[IsoGD, IsoGD, IsoGD]: datasets for train, validation and test for the IsoGD dataset
    """
    if (split_chooser == "train_val_test"):
        train_path_to_dataset_rgb = path_to_dataset + "rgb/train/"
        train_path_to_dataset_depth = path_to_dataset + "depth/train/"
        rgbd_trainset = MultimodalRGBD(
            path_to_dataset_rgb=train_path_to_dataset_rgb,
            path_to_dataset_depth=train_path_to_dataset_depth
        )
        
        valid_path_to_dataset_rgb = path_to_dataset + "rgb/valid/"
        valid_path_to_dataset_depth = path_to_dataset + "depth/valid/"
        rgbd_validset = MultimodalRGBD(
            path_to_dataset_rgb=valid_path_to_dataset_rgb,
            path_to_dataset_depth=valid_path_to_dataset_depth
        )

        test_path_to_dataset_rgb = path_to_dataset + "rgb/test/"
        test_path_to_dataset_depth = path_to_dataset + "depth/test/"
        rgbd_testset = MultimodalRGBD(
            path_to_dataset_rgb=test_path_to_dataset_rgb,
            path_to_dataset_depth=test_path_to_dataset_depth
        )
    elif (split_chooser == "train_test"):
        train_path_to_dataset_rgb = path_to_dataset + "rgb/train/"
        train_path_to_dataset_depth = path_to_dataset + "depth/train/"
        rgbd_trainset = MultimodalRGBD(
            path_to_dataset_rgb=train_path_to_dataset_rgb,
            path_to_dataset_depth=train_path_to_dataset_depth
        )
        
        valid_path_to_dataset_rgb = path_to_dataset + "rgb/test/"
        valid_path_to_dataset_depth = path_to_dataset + "depth/test/"
        rgbd_validset = MultimodalRGBD(
            path_to_dataset_rgb=valid_path_to_dataset_rgb,
            path_to_dataset_depth=valid_path_to_dataset_depth
        )

        test_path_to_dataset_rgb = path_to_dataset + "rgb/test/"
        test_path_to_dataset_depth = path_to_dataset + "depth/test/"
        rgbd_testset = MultimodalRGBD(
            path_to_dataset_rgb=test_path_to_dataset_rgb,
            path_to_dataset_depth=test_path_to_dataset_depth
        )
    else: 
        raise ValueError("The split chooser is not valid. Choose between 'train_val_test' or 'train_test'")
        # print("The split chooser is not valid. Choose between 'train_val_test' or 'train_test'")
        # sys.exit()
    return rgbd_trainset, rgbd_validset, rgbd_testset