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


def barplot_distribution(a_dict, title):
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

def isogd_get_classes_distribution(path_to_videos: str) -> OrderedDict:
    """ Get the classes distribution of the UCF101 dataset

    Args:
        path_to_videos (str): path to the videos

    Returns:
        OrderedDict[int, int]: classes distribution of the IsoGD dataset
    """
    # create a list of all the classes names 
    classes_names = []
    for i in range(0, 249):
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
    for i in range(0, 249):
        key = "class_" + str(i)
        classes_to_num_samples_sorted[key] = classes_to_num_samples[key]
    
    return classes_to_num_samples_sorted

def isogd_seperate_in_tasks_custom()-> Tuple[List[List[int]], List[int], Dict[int, int]]:
    """Custom Seperation of UCF101 dataset to the following tasks

    Returns:
        Tuple[List[List[int]], List[int], Dict[int, int]]: the seperated tasks, the number of outputs for each task, the mapping of the classes
    """
    task_0 = [*range(0,50)] # number of classes 50
    task_1 = [*range(50,100)] # number of classes 50
    task_2 = [*range(100,150)] # number of classes 50
    task_3 = [*range(150,200)] # number of classes 50
    task_4 = [*range(200,249)] # number of classes 49

    isogd_task_seperation_helper_sort = OrderedDict()
    isogd_task_seperation_helper_sort[0] = task_0
    isogd_task_seperation_helper_sort[1] = task_1
    isogd_task_seperation_helper_sort[2] = task_2
    isogd_task_seperation_helper_sort[3] = task_3
    isogd_task_seperation_helper_sort[4] = task_4

    isogd_task_outputs_helper_sort = OrderedDict()
    isogd_task_outputs_helper_sort[0] = len(task_0)
    isogd_task_outputs_helper_sort[1] = len(task_1)
    isogd_task_outputs_helper_sort[2] = len(task_2)
    isogd_task_outputs_helper_sort[3] = len(task_3)
    isogd_task_outputs_helper_sort[4] = len(task_4)

    task_0_mapped = OrderedDict()
    for i in range(0, len(task_0)):
        task_0_mapped[task_0[i]] = i

    task_1_mapped = OrderedDict()
    for i in range(0, len(task_1)):
        task_1_mapped[task_1[i]] = i
    
    task_2_mapped = OrderedDict()
    for i in range(0, len(task_2)):
        task_2_mapped[task_2[i]] = i
    
    task_3_mapped = OrderedDict()
    for i in range(0, len(task_3)):
        task_3_mapped[task_3[i]] = i
    
    task_4_mapped = OrderedDict()
    for i in range(0, len(task_4)):
        task_4_mapped[task_4[i]] = i
    
    isogd_mapped_classes_helper = OrderedDict()
    isogd_mapped_classes_helper.update(task_0_mapped)
    isogd_mapped_classes_helper.update(task_1_mapped)
    isogd_mapped_classes_helper.update(task_2_mapped)
    isogd_mapped_classes_helper.update(task_3_mapped)
    isogd_mapped_classes_helper.update(task_4_mapped)

    isogd_mapped_classes_helper_sort = OrderedDict(sorted(isogd_mapped_classes_helper.items(), key=lambda x: x[0]))

    return isogd_task_seperation_helper_sort, isogd_task_outputs_helper_sort, isogd_mapped_classes_helper_sort

class IsoGDTasks(Dataset):
    def __init__(
            self,
            path_to_dataset: str,
            classes_of_task: List[int],
            mapped_classes: Dict[int, int],
            frames_per_clip: int = 64,
            map_class: bool = True
        ) -> None:
        super().__init__()

        self.frames_per_clip = frames_per_clip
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
            # DONT FORGET TO SUBSTRACT 1 FROM THE CLASS ID
            class_id = int(match.group(1))
        else:
            print("No class ID found in the input string.")
        return class_id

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
        
        video_paths, video_labels = [], []
        for class_to_keep in classes_to_keep:
            for root, _, files_or_folders in os.walk(path_to_videos):
                for file_or_folder in files_or_folders:
                    if((class_to_keep in file_or_folder) and (file_or_folder.endswith(".avi"))):
                        video_avi_file_path = os.path.join(root, file_or_folder)
                        video_paths.append(video_avi_file_path)
                        video_label = self.get_video_label(video_filename=file_or_folder)
                        video_labels.append(video_label)

        video_paths_n_labels = dict(zip(video_paths, video_labels))
        video_paths_n_labels_sorted = OrderedDict(sorted(video_paths_n_labels.items(), key=lambda x: x[1]))

        samples = []
        for video_path, label in video_paths_n_labels_sorted.items():
            samples.append((video_path, label))
            #print(f"Video path: {video_path}, label: {label}")
        
        return samples
        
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
        frame = frame / 255.
        frame = torch.tensor(frame, dtype=torch.float32)
        frame = frame.permute(2, 0, 1)
        frame = frame.unsqueeze(0)
        #frame = nn.functional.interpolate(frame, (256, 256))
        frame = nn.functional.interpolate(frame, (196, 196))
        frame = frame.squeeze(0)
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

        except Exception as e:
            raise ValueError("An exception occurred while loading video: %s", str(e))

        return frame_list, num_frames
    
    def get_video(self, video_path: str) -> torch.Tensor:
        """ Convert the video path to a tensor of shape (C, T, H, W)

        Args:
            video_path (str): path to the video

        Returns:
            torch.Tensor: video sample
        """
        frames, num_of_frames = self.get_video_frames(video_path=video_path)
        #print(f"Video has {num_of_frames} frames")
        if num_of_frames >= self.frames_per_clip : 
            new_video_indices = self.get_new_video_indices(video_total_frames=num_of_frames, number_of_frames=self.frames_per_clip)
            new_video_indices_median_choice = len(new_video_indices) // 2
            new_video_indices_to_keep = new_video_indices[new_video_indices_median_choice]
            new_video_list = []
            for indices in new_video_indices_to_keep:
                new_video_list.append(frames[indices])
        else:
            frames_to_append = self.frames_per_clip - num_of_frames
            new_video_list = []
            for i in range(num_of_frames):
                new_video_list.append(frames[i])
            for j in range(frames_to_append):
                new_video_list.append(frames[-1])
        
        video = torch.stack(new_video_list)
        video = video.permute(1, 0, 2, 3)
        del frames
        del new_video_list
        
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

def isogd_get_all_task_sets(
        num_tasks: int,
        path_to_dataset:str,
        train_test: str, 
        classes_of_task: Dict[int, List[int]],
        mapped_classes: Dict[int, int],
        frames_per_clip: int = 64,
        map_class: bool = True
    ):
    path_to_set = path_to_dataset + train_test + "/"
    all_task_sets = []
    for task in range(num_tasks):
        task_s_classes = classes_of_task[task]
        task_set = IsoGDTasks(
            path_to_dataset=path_to_set,
            classes_of_task=task_s_classes, 
            mapped_classes=mapped_classes, 
            frames_per_clip=frames_per_clip, 
            map_class=map_class
        )
        all_task_sets.append(task_set)
    return all_task_sets
