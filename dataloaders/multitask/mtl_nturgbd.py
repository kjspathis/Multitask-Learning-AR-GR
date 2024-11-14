from collections import OrderedDict
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import re
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from typing import Dict, List, Tuple


def seperate_NTURGBD_in_argr_tasks():
    # task 0 --> action recognition
    # task 1 --> gesture recognition
    nturgbd_actions = [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 
        16, 17, 18, 19, 20, 21, 23, 24, 25, 26, 27, 28, 29, 
        31, 32, 34, 35, 36, 37, 40, 41, 42, 43, 44, 45, 46, 
        47, 48, 49, 50, 51, 52, 54, 55, 56, 58, 59, 60, 61, 
        62, 63, 64, 65, 67, 72, 73, 74, 75, 77, 78, 79, 80, 
        81, 82, 84, 86, 87, 88, 89, 90, 91, 93, 98, 99, 100, 
        101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 112, 
        113, 114, 115, 116, 117, 118
    ]
    nturgbd_gestures = [
        9, 22, 30, 33, 38, 39, 53, 57, 66, 68, 69, 70, 71, 
        76, 83, 85, 92, 94, 95, 96, 97, 111, 119
    ]

    nturgbd_task_seperation = OrderedDict()
    nturgbd_task_seperation[0] = nturgbd_actions
    nturgbd_task_seperation[1] = nturgbd_gestures

    nturgbd_task_outputs = OrderedDict()
    nturgbd_task_outputs[0] = len(nturgbd_actions)
    nturgbd_task_outputs[1] = len(nturgbd_gestures)

    nturgbd_actions_mapped = OrderedDict()
    for i in range(0, len(nturgbd_actions)):
        nturgbd_actions_mapped[nturgbd_actions[i]] = i

    nturgbd_gestures_mapped = OrderedDict()
    for i in range(0, len(nturgbd_gestures)):
        nturgbd_gestures_mapped[nturgbd_gestures[i]] = i
    
    nturgbd_mapped_classes = OrderedDict()
    nturgbd_mapped_classes.update(nturgbd_actions_mapped)
    nturgbd_mapped_classes.update(nturgbd_gestures_mapped)
    nturgbd_mapped_classes_sort = OrderedDict(sorted(nturgbd_mapped_classes.items(), key=lambda x: x[0]))

    return nturgbd_task_seperation, nturgbd_task_outputs, nturgbd_mapped_classes_sort

def seperate_NTURGBD_in_ar_subtasks():
    # task 0 --> action recognition
    # task 1 --> gesture recognition
    nturgbd_daily_actions = [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
        16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
        30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 60, 61, 62, 63,
        64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77,
        78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 
        92, 93, 94, 95, 96, 97, 98, 99, 100, 101
    ]
    nturgbd_medical_conditions = [
        40, 41, 42, 43, 44, 45, 46, 47, 48, 102, 103, 104
    ]
    nturgbd_mutual_actions = [
        49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 105, 106, 
        107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117,
        118, 119 
    ]

    nturgbd_task_seperation = OrderedDict()
    nturgbd_task_seperation[0] = nturgbd_daily_actions
    nturgbd_task_seperation[1] = nturgbd_medical_conditions
    nturgbd_task_seperation[2] = nturgbd_mutual_actions

    nturgbd_task_outputs = OrderedDict()
    nturgbd_task_outputs[0] = len(nturgbd_daily_actions)
    nturgbd_task_outputs[1] = len(nturgbd_medical_conditions)
    nturgbd_task_outputs[2] = len(nturgbd_mutual_actions)

    nturgbd_daily_actions_mapped = OrderedDict()
    for i in range(0, len(nturgbd_daily_actions)):
        nturgbd_daily_actions_mapped[nturgbd_daily_actions[i]] = i

    nturgbd_medical_conditions_mapped = OrderedDict()
    for i in range(0, len(nturgbd_medical_conditions)):
        nturgbd_medical_conditions_mapped[nturgbd_medical_conditions[i]] = i
    
    nturgbd_mutual_actions_mapped = OrderedDict()
    for i in range(0, len(nturgbd_mutual_actions)):
        nturgbd_mutual_actions_mapped[nturgbd_mutual_actions[i]] = i
    
    nturgbd_mapped_classes = OrderedDict()
    nturgbd_mapped_classes.update(nturgbd_daily_actions_mapped)
    nturgbd_mapped_classes.update(nturgbd_medical_conditions_mapped)
    nturgbd_mapped_classes.update(nturgbd_mutual_actions_mapped)
    nturgbd_mapped_classes_sort = OrderedDict(sorted(nturgbd_mapped_classes.items(), key=lambda x: x[0]))

    return nturgbd_task_seperation, nturgbd_task_outputs, nturgbd_mapped_classes_sort

class NTURGBDTasks(Dataset):
    def __init__(
            self,
            path_to_dataset: str,
            classes_of_task: List[int],
            mapped_classes: Dict[int, int],
            frames_per_clip: int = 32,
            height: int = 112,
            width: int = 112,
            pretrained_or_simple: str = "pretrained",
            map_class: bool = True
        ) -> None:
        super().__init__()

        self.frames_per_clip = frames_per_clip
        self.height = height
        self.width = width
        self.pretrained_or_simple = pretrained_or_simple
        self.path_to_dataset = path_to_dataset
        
        self.classes_of_task = classes_of_task
        print(f"The number of classes: {len(self.classes_of_task)}, with the classes of task: {self.classes_of_task}")
        self.mapped_classes = mapped_classes
        self.map_class = map_class
    
        self.videopaths_labels_samples = self.make_dataset(path_to_videos=path_to_dataset)

    def get_max_label(self) -> int:
        """ Get the maximum label of the dataset

        Returns:
            int: the maximum label of the dataset
        """
        max_label = 0
        for video_path, label in self.videopaths_labels_samples:
            if label > max_label:
                max_label = label
        return max_label
        
    def get_video_label(self, video_filename: str) -> int:
        """ Get the label of the video

        Args:
            video_filename (str): path to the video

        Returns:
            int: label of the video
        """
        match = re.search(r'class_(\d+)', video_filename)
        if match:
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

    def make_dataset(self, path_to_videos: str) -> Tuple[List[str], List[int]]:
        """ Get the paths of the videos

        Args:
            path_to_videos (str): path to the videos

        Returns:
            Tuple[List[str], List[int]]: list of video paths, list of video labels
        """
        classes_to_keep = []
        for class_id in self.classes_of_task:
            classes_to_keep.append("class_" + str(class_id) + "_uid_")  
        video_paths = []
        for class_to_keep in classes_to_keep:
            for root, _, files_or_folders in os.walk(path_to_videos):
                for file_or_folder in files_or_folders:
                    if((class_to_keep in file_or_folder) and (file_or_folder.endswith(".avi"))):
                        video_avi_file_path = os.path.join(root, file_or_folder)
                        video_paths.append(video_avi_file_path)
        sorted_video_paths = sorted(video_paths, key=lambda filename: self.get_video_label_and_uid(filename=filename))
        samples = []
        for video_path in sorted_video_paths:
            video_label = self.get_video_label(video_filename=video_path)
            samples.append((video_path, video_label))
        return samples
                    
    def transform_frame(self, frame: np.ndarray) -> torch.Tensor:
        """ Transform a frame

        Args:
            frame (np.ndarray): a frame

        Returns:
            torch.Tensor: the transformed frame
        """
        # frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # # Resize the frame to resize_size=[128, 171]
        # frame = cv2.resize(frame, (171, 128), interpolation=cv2.INTER_LINEAR)

        # # Central crop of crop_size=[112, 112]
        # crop_x = (171 - 112) // 2
        # crop_y = (128 - 112) // 2
        # frame = frame[crop_y:crop_y+112, crop_x:crop_x+112]
        
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Convert the image to floating-point format
        frame = frame.astype(np.float32)

        frame_max = np.max(frame)
        frame_min = np.min(frame)

        num = frame - frame_min
        denum = frame_max - frame_min
        
        if denum != 0 :
            # Rescale values to [0.0, 1.0] according to min-max
            #frame = (frame - np.min(frame)) / (np.max(frame) - np.min(frame))
            frame = num / denum
        else:
            if frame_max != 0 :
                frame = frame / frame_max
            else:
                frame = frame / 255.0

        # # mean=[0.485, 0.456, 0.406] and std=[0.229, 0.224, 0.225]

        # # pytorch r3d_18
        # mean = [0.43216, 0.394666, 0.37645]
        # std = [0.22803, 0.22145, 0.216989]
        
        # # pretrained from https://github.com/reetikaag/human-activity-recognition/tree/main/Resnet3D
        # # mean = [0.4345, 0.4051, 0.3775]
        # # std = [0.2768, 0.2713, 0.2737]

        # NTU-RGB+D mean and std
        if "train" in self.path_to_dataset:
            mean = [0.4879, 0.5143, 0.4825]
            std = [0.2615, 0.2602, 0.2752]
        elif "test" in self.path_to_dataset:
            mean = [0.4844, 0.5098, 0.4826]
            std = [0.2550, 0.2545, 0.2641]
        else:
            print("Something is not alright")
                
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
        return len(self.videopaths_labels_samples)
    
    def __getitem__(self, idx):
        """ Get an item from the dataset

        Args:
            idx (int): index of the item

        Returns:
            Tuple[torch.Tensor, torch.Tensor] : video, label
        """   
        video_path, label = self.videopaths_labels_samples[idx]
        video = self.get_video(video_path=video_path)
        if self.map_class:
            label = self.mapped_classes[label]
        return video, label

def nturgbd_get_all_task_sets(
        num_tasks: int,
        path_to_dataset:str,
        train_test: str, 
        classes_of_task: Dict[int, List[int]],
        mapped_classes: Dict[int, int],
        frames_per_clip: int = 32,
        height: int = 112,
        width: int = 112,
        pretrained_or_simple: str = "pretrained",
        map_class: bool = True
    ):
    """ Split the UCF101 dataset into train, validation and test sets

    Args:
        path_to_dataset (str): path to the dataset
        rgb_or_depth (str): choose between "rgb", "depth" or "rgb_n_depth"
        number_of_frames (int): choose the number of frames to keep
        number_of_steps (int): choose the number of steps to skip

    Returns:
        Tuple[UCF101custom, UCF101custom, UCF101custom]: datasets for train, validation and test for the IsoGD dataset
    """
    path_to_set = path_to_dataset + train_test + "/"
    all_task_sets = []
    for task in range(num_tasks):
        task_classes = classes_of_task[task]
        task_set = NTURGBDTasks(
            path_to_dataset=path_to_set,
            classes_of_task=task_classes, 
            mapped_classes=mapped_classes, 
            frames_per_clip=frames_per_clip, 
            height=height,
            width=width,
            pretrained_or_simple=pretrained_or_simple,
            map_class=map_class
        )
        all_task_sets.append(task_set)
    return all_task_sets
