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

def seperate_UCF101_in_tasks_custom()-> Tuple[List[List[int]], List[int], Dict[int, int]]:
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

def seperate_UCF101_in_tasks_paper()-> Tuple[List[List[int]], List[int], Dict[int, int]]:
    """Custom Seperation of UCF101 dataset to the following tasks

    Returns:
        Tuple[List[List[int]], List[int], Dict[int, int]]: the seperated tasks, the number of outputs for each task, the mapping of the classes
    """
    human_object_interaction = [0,1,12,19,24,34,42,45,47,49,53,54,55,57,77,79,83,94,99,100] # number of classes 20
    body_motion_only = [3,13,14,36,37,46,51,69,71,73,74,88,90,93,97,98] # number of classes 16
    human_human_interaction = [5,33,38,52,76] # number of classes 5
    playing_musical_instruments = [26,58,59,60,61,62,63,64,65,66] # number of classes 10
    sports = [2,4,6,7,8,9,10,11,15,16,17,18,20,21,22,23,25,27,28,29,30,31,32,35,39,40,41,43,44,48,50,56,67,68,70,72,75,78,80,81,82,84,85,86,87,89,91,92,95,96] # number of classes 50

    ucf101_task_seperation_helper_sort = OrderedDict()
    ucf101_task_seperation_helper_sort[0] = human_object_interaction
    ucf101_task_seperation_helper_sort[1] = body_motion_only
    ucf101_task_seperation_helper_sort[2] = human_human_interaction
    ucf101_task_seperation_helper_sort[3] = playing_musical_instruments
    ucf101_task_seperation_helper_sort[4] = sports

    ucf101_task_outputs_helper_sort = OrderedDict()
    ucf101_task_outputs_helper_sort[0] = len(human_object_interaction)
    ucf101_task_outputs_helper_sort[1] = len(body_motion_only)
    ucf101_task_outputs_helper_sort[2] = len(human_human_interaction)
    ucf101_task_outputs_helper_sort[3] = len(playing_musical_instruments)
    ucf101_task_outputs_helper_sort[4] = len(sports)

    human_object_interaction_mapped = OrderedDict()
    for i in range(0, len(human_object_interaction)):
        human_object_interaction_mapped[human_object_interaction[i]] = i

    body_motion_only_mapped = OrderedDict()
    for i in range(0, len(body_motion_only)):
        body_motion_only_mapped[body_motion_only[i]] = i
    
    human_human_interaction_mapped = OrderedDict()
    for i in range(0, len(human_human_interaction)):
        human_human_interaction_mapped[human_human_interaction[i]] = i
    
    playing_musical_instruments_mapped = OrderedDict()
    for i in range(0, len(playing_musical_instruments)):
        playing_musical_instruments_mapped[playing_musical_instruments[i]] = i
    
    sports_mapped = OrderedDict()
    for i in range(0, len(sports)):
        sports_mapped[sports[i]] = i
    
    ucf101_mapped_classes_helper = OrderedDict()
    ucf101_mapped_classes_helper.update(human_object_interaction_mapped)
    ucf101_mapped_classes_helper.update(body_motion_only_mapped)
    ucf101_mapped_classes_helper.update(human_human_interaction_mapped)
    ucf101_mapped_classes_helper.update(playing_musical_instruments_mapped)
    ucf101_mapped_classes_helper.update(sports_mapped)

    ucf101_mapped_classes_helper_sort = OrderedDict(sorted(ucf101_mapped_classes_helper.items(), key=lambda x: x[0]))

    return ucf101_task_seperation_helper_sort, ucf101_task_outputs_helper_sort, ucf101_mapped_classes_helper_sort

def barplot_distribution(a_dict, title=" "):
    names = list(a_dict.keys())
    values = list(a_dict.values())
    height = 8
    width = 30
    plt.figure(figsize = (width,height))
    #plt.bar(range(len(a_dict)), values, tick_label=names)
    plt.bar(names, values)
    plt.title(title)
    plt.show()
    return None

def ucf101_get_classes_distribution(path_to_videos: str) -> OrderedDict:
    """ Get the classes distribution of the UCF101 dataset

    Args:
        path_to_videos (str): path to the videos

    Returns:
        OrderedDict[int, int]: classes distribution of the IsoGD dataset
    """
    # create a list of all the classes names 
    classes_names = []
    for i in range(0, 101):
        classes_names.append("class_" + str(i) + "_uid_")
        
    # read all the videopaths and put them in a list 
    videopaths_list = []
    for root, _, files_or_folders in os.walk(path_to_videos):
        for file_or_folder in files_or_folders:
            if ("class" in file_or_folder) and ("uid" in file_or_folder) and (file_or_folder.endswith(".avi")):
                videopaths_list.append(os.path.join(root, file_or_folder))
    
    # create a dictionary with the classes as keys and the number of samples as values
    classes_to_num_samples = {}
    for class_name in classes_names:
        class_num_samples = 0
        for videopath in videopaths_list:
            if class_name in videopath:
                class_num_samples += 1
        classes_to_num_samples[class_name] = class_num_samples

    # sort the dictionary by key (class) and store them in an ordered dictionary
    classes_to_num_samples_sorted = OrderedDict()
    for i in range(0,101):
        key = "class_" + str(i)
        classes_to_num_samples_sorted[key] = classes_to_num_samples[key]
    
    return classes_to_num_samples_sorted

class UCF101Tasks(Dataset):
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
            if self.map_class:
                label = self.mapped_classes[label]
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

def ucf101_get_all_task_sets(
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
    path_to_set = path_to_dataset + train_test + "/"
    all_task_sets = []
    for task in range(num_tasks):
        task_s_classes = classes_of_task[task]
        task_set = UCF101Tasks(
            path_to_dataset=path_to_set,
            classes_of_task=task_s_classes, 
            mapped_classes=mapped_classes, 
            frames_per_clip=frames_per_clip, 
            height=height,
            width=width,
            pretrained_or_simple=pretrained_or_simple,
            map_class=map_class
        )
        all_task_sets.append(task_set)
    return all_task_sets


