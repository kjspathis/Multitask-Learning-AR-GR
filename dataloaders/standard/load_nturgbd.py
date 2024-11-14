from collections import OrderedDict
import cv2
import numpy as np
import os
import re
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from typing import List, Tuple

####################################################################################################################################
###   Fixed Frames Method : UNDER/OVER sampling but it was done with ffmpeg so ONLY frame transformations are needed   ### start ###
####################################################################################################################################

class NTURGBD(Dataset):
    def __init__(
            self,
            path_to_dataset: str,
            frames_per_clip: int = 32,
            height: int = 112,
            width: int = 112,
            pretrained_or_simple: str = "pretrained"
        ) -> None:
        super().__init__()

        self.frames_per_clip = frames_per_clip
        self.height = height
        self.width = width
        self.pretrained_or_simple = pretrained_or_simple
        self.path_to_dataset = path_to_dataset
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
        video_paths = []
        for root, _, files_or_folders in os.walk(path_to_videos):
            for file_or_folder in files_or_folders:
                if ".avi" in file_or_folder:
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
        return video, label

def nturgbd_train_test_load(
        path_to_dataset: str,
        frames_per_clip: int = 32,
        height: int = 112,
        width: int = 112,
        pretrained_or_simple: str = "pretrained"
    ) -> Tuple[NTURGBD, NTURGBD, NTURGBD]:
    """ Split the UCF101 dataset into train, validation and test sets

    Args:
        path_to_dataset (str): path to the dataset
        rgb_or_depth (str): choose between "rgb", "depth" or "rgb_n_depth"
        number_of_frames (int): choose the number of frames to keep
        number_of_steps (int): choose the number of steps to skip

    Returns:
        Tuple[UCF101custom, UCF101custom, UCF101custom]: datasets for train, validation and test for the IsoGD dataset
    """
    train_path_to_dataset = path_to_dataset + "train/"
    nturgbd_trainset = NTURGBD(
        path_to_dataset=train_path_to_dataset,
        frames_per_clip=frames_per_clip,
        height=height,
        width=width,
        pretrained_or_simple=pretrained_or_simple        
    )
    
    test_path_to_dataset = path_to_dataset + "test/"
    nturgbd_testset = NTURGBD(
        path_to_dataset=test_path_to_dataset,
        frames_per_clip=frames_per_clip,
        height=height,
        width=width,
        pretrained_or_simple=pretrained_or_simple
    )

    return nturgbd_trainset, nturgbd_testset

####################################################################################################################################
###    Fixed Frames Method : UNDER/OVER sampling but it was done with ffmpeg so ONLY frame transformations are needed    ### end ###
####################################################################################################################################

####################################################################################################################################

# def transform_frame(self, frame: np.ndarray) -> torch.Tensor:
#     """ Transform a frame

#     Args:
#         frame (np.ndarray): a frame

#     Returns:
#         torch.Tensor: the transformed frame
#     """
#     if self.pretrained_or_simple == "simple":
#         ###########################################################################
#         ###                              Option 1                               ###
#         ###########################################################################
#         # frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#         # frame = frame / 255.
#         # frame = torch.tensor(frame, dtype=torch.float32)
#         # frame = frame.permute(2, 0, 1)
#         # frame = frame.unsqueeze(0)
#         # #frame = nn.functional.interpolate(frame, (256, 256))
#         # frame = nn.functional.interpolate(frame, (196, 196))
#         # frame = frame.squeeze(0)
#         ###########################################################################
#         ###                              Option 2                               ###
#         ###########################################################################
#         # Resize the frame while maintaining the aspect ratio
#         f_height, f_width, f_channels = frame.shape
        
#         new_width = int(max(self.width, f_width))
#         new_height = int(max(self.height, f_height))

#         frame = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_LINEAR)

#         # Calculate crop start position for the central crop
#         crop_x = (new_width - self.width) // 2
#         crop_y = (new_height - self.height) // 2

#         # Perform central crop
#         frame = frame[crop_y:crop_y + self.height, crop_x:crop_x + self.width]

#         # Rescale values to [0.0, 1.0]
#         frame = frame.astype(np.float32) / 255.0

#         # Normalize using mean and std
#         mean = [0.43216, 0.394666, 0.37645]
#         std = [0.22803, 0.22145, 0.216989]
#         frame = (frame - mean) / std

#         # Convert to PyTorch tensor
#         frame = torch.tensor(frame, dtype=torch.float32)
#         frame = frame.permute(2, 0, 1)

#     elif "pretrained" in self.pretrained_or_simple:
#         # frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#         # # Resize the frame to resize_size=[128, 171]
#         # frame = cv2.resize(frame, (171, 128), interpolation=cv2.INTER_LINEAR)

#         # # Central crop of crop_size=[112, 112]
#         # crop_x = (171 - 112) // 2
#         # crop_y = (128 - 112) // 2
#         # frame = frame[crop_y:crop_y+112, crop_x:crop_x+112]

#         frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#         # Rescale values to [0.0, 1.0]
#         frame = frame.astype(np.float32) / 255.0

#         # Normalize using mean and std
#         mean = [0.43216, 0.394666, 0.37645]
#         std = [0.22803, 0.22145, 0.216989]
#         frame = (frame - mean) / std

#         frame = torch.tensor(frame, dtype=torch.float32)
#         frame = frame.permute(2, 0, 1)
        
#         # Change dimensions to (..., C, T, H, W)
#         #frame = np.transpose(frame, (2, 0, 1))  # (C, H, W) to (C, H, W)

#     else:
#         print("Choose between pretrained or simple")
#     return frame
