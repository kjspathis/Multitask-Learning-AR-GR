from collections import OrderedDict
import cv2
import numpy as np
import os
import re 
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from typing import List, Tuple, Dict
from concurrent.futures import ThreadPoolExecutor
import multiprocessing
from time import sleep
from tqdm import tqdm

####################################################################################################################################
###   Fixed Frames Method : UNDER/OVER sampling but it was done with ffmpeg so ONLY frame transformations are needed   ### start ###
####################################################################################################################################

class ToTensor(object):
    """Convert a ``PIL.Image`` or ``numpy.ndarray`` to tensor.
    Converts a PIL.Image or numpy.ndarray (H x W x C) in the range
    [0, 255] to a torch.FloatTensor of shape (C x H x W) in the range [0.0, 1.0].
    """

    def __init__(self, norm_value=255):
        self.norm_value = norm_value

    def __call__(self, pic):
        """
        Args:
            pic (PIL.Image or numpy.ndarray): Image to be converted to tensor.
        Returns:
            Tensor: Converted image.
        """
        if isinstance(pic, np.ndarray):
            # handle numpy array
            img = torch.from_numpy(pic.transpose((2, 0, 1)))
            # backward compatibility
            return img.float().div(self.norm_value)

        if accimage is not None and isinstance(pic, accimage.Image):
            nppic = np.zeros(
                [pic.channels, pic.height, pic.width], dtype=np.float32)
            pic.copyto(nppic)
            return torch.from_numpy(nppic)

        # handle PIL Image
        if pic.mode == 'I':
            img = torch.from_numpy(np.array(pic, np.int32, copy=False))
        elif pic.mode == 'I;16':
            img = torch.from_numpy(np.array(pic, np.int16, copy=False))
        else:
            img = torch.ByteTensor(torch.ByteStorage.from_buffer(pic.tobytes()))
        # PIL image mode: 1, L, P, I, F, RGB, YCbCr, RGBA, CMYK
        if pic.mode == 'YCbCr':
            nchannel = 3
        elif pic.mode == 'I;16':
            nchannel = 1
        else:
            nchannel = len(pic.mode)
        img = img.view(pic.size[1], pic.size[0], nchannel)
        # put it from HWC to CHW format
        # yikes, this transpose takes 80% of the loading time/CPU
        img = img.transpose(0, 1).transpose(0, 2).contiguous()
        if isinstance(img, torch.ByteTensor):
            return img.float().div(self.norm_value)
        else:
            return img

    def randomize_parameters(self):
        pass

class Normalize(object):
    """Normalize an tensor image with mean and standard deviation.
    Given mean: (R, G, B) and std: (R, G, B),
    will normalize each channel of the torch.*Tensor, i.e.
    channel = (channel - mean) / std
    Args:
        mean (sequence): Sequence of means for R, G, B channels respecitvely.
        std (sequence): Sequence of standard deviations for R, G, B channels
            respecitvely.
    """

    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, tensor):
        """
        Args:
            tensor (Tensor): Tensor image of size (C, H, W) to be normalized.
        Returns:
            Tensor: Normalized image.
        """
        # TODO: make efficient
        for t, m, s in zip(tensor, self.mean, self.std):
            t.sub_(m).div_(s)
        return tensor

    def randomize_parameters(self):
        pass

class IsoGD(Dataset):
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
        
    def transform_frame_OG_MTL_ARGR(self, frame: np.ndarray) -> torch.Tensor:
        """ Transform a frame

        Args:
            frame (np.ndarray): a frame

        Returns:
            torch.Tensor: the transformed frame
        """
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Convert the image to floating-point format
        frame = frame.astype(np.float32)

        # Rescale values to [0.0, 1.0] according to max 
        #frame = frame / np.max(frame)
        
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
        mean = [0.4345, 0.4051, 0.3775]
        std = [0.2768, 0.2713, 0.2737]

        # # IsoGD mean and std
        # if "train" in self.path_to_dataset:
        #     mean = [0.4754, 0.4053, 0.4303]
        #     std = [0.2652, 0.2561, 0.2547]
        # elif "valid" in self.path_to_dataset:
        #     mean = [0.4294, 0.3660, 0.3934]
        #     std = [0.2340, 0.2184, 0.2128]
        # elif "test" in self.path_to_dataset:
        #     mean = [0.4540, 0.3941, 0.4502]
        #     std = [0.2888, 0.2703, 0.2602]
        # else:
        #     print("Something is not alright")
                
        frame = (frame - mean) / std
        
        frame = torch.tensor(frame, dtype=torch.float32)
        frame = frame.permute(2, 0, 1)
        
        return frame
    
    def get_mean_std(self, norm_value=255):
        kinetics_mean = [
            110.63666788 / norm_value, 103.16065604 / norm_value,
            96.29023126 / norm_value
        ]
        kinetics_std = [
            38.7568578 / norm_value, 37.88248729 / norm_value,
            40.02898126 / norm_value
        ]
        # norm_method = Normalize([0, 0, 0], [1, 1, 1])
        return kinetics_mean, kinetics_std
        
    def transform_frame(self, frame: np.ndarray) -> torch.Tensor:
        """ Transform a frame

        Args:
            frame (np.ndarray): a frame

        Returns:
            torch.Tensor: the transformed frame
        """
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = frame.astype(np.float32)

        convert_to_tensor = ToTensor(norm_value=255)
        frame = convert_to_tensor(frame)

        mean, std = self.get_mean_std(norm_value=255)
        norm_method = Normalize(mean, std)
        frame = norm_method(frame)
        
        return frame
        
    def updown_sample_frames(self, num_frames, frames_list):
        if self.frames_per_clip > num_frames:
            # Add frames to reach the desired count
            up_diff = self.frames_per_clip - num_frames
            for _ in range(up_diff):
                frames_list.append(frames_list[-1])  # Append the last frame repeatedly
            return frames_list

        elif self.frames_per_clip < num_frames:
            # Uniformly drop frames to reach the desired count
            down_diff = num_frames - self.frames_per_clip
            # Calculate the step size for dropping frames
            drop_step = num_frames / down_diff
            drop_indices = set(int(i * drop_step) for i in range(down_diff))
            
            # Keep only the frames not in drop_indices
            frames_list = [frame for idx, frame in enumerate(frames_list) if idx not in drop_indices]
            return frames_list

        else:
            return frames_list
    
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

            # assert num_frames == self.frames_per_clip, "frames of a video are NOT equal to the frames per clip selected"
            frame_list = self.updown_sample_frames(num_frames=num_frames, frames_list=frame_list)
            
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

def isogd_custom_train_val_test_split(
        path_to_dataset: str,
        frames_per_clip: int = 32,
        height: int = 112,
        width: int = 112,
        pretrained_or_simple: str = "pretrained"
    ) -> Tuple[IsoGD, IsoGD, IsoGD]:
    """ Split the IsoGD dataset into train, validation and test sets

    Args:
        path_to_dataset (str): path to the dataset
        rgb_or_depth (str): choose between "rgb", "depth" or "rgb_n_depth"
        number_of_frames (int): choose the number of frames to keep
        number_of_steps (int): choose the number of steps to skip

    Returns:
        Tuple[IsoGD, IsoGD, IsoGD]: datasets for train, validation and test for the IsoGD dataset
    """
    train_path_to_dataset = path_to_dataset + "train/"
    isogd_trainset = IsoGD(
        path_to_dataset=train_path_to_dataset,
        frames_per_clip=frames_per_clip,
        height=height,
        width=width,
        pretrained_or_simple=pretrained_or_simple
    )
    
    valid_path_to_dataset = path_to_dataset + "valid/"
    isogd_validset = IsoGD(
        path_to_dataset=valid_path_to_dataset,
        frames_per_clip=frames_per_clip,
        height=height,
        width=width,
        pretrained_or_simple=pretrained_or_simple
    )

    test_path_to_dataset = path_to_dataset + "test/"
    isogd_testset = IsoGD(
        test_path_to_dataset,
        frames_per_clip=frames_per_clip,
        height=height,
        width=width,
        pretrained_or_simple=pretrained_or_simple
    )

    return isogd_trainset, isogd_validset, isogd_testset


####################################################################################################################################
###    Fixed Frames Method : UNDER/OVER sampling but it was done with ffmpeg so ONLY frame transformations are needed    ### end ###
####################################################################################################################################

"""------------------------------------------------------------------------------------------------------------------------------"""

####################################################################################################################################
###                                  Fixed Frames Method : UNDER/OVER sampling                                         ### start ###
####################################################################################################################################

# class IsoGD(Dataset):
#     def __init__(
#             self,
#             path_to_dataset: str,
#             frames_per_clip: int = 32,
#             height: int = 112,
#             width: int = 112,
#             pretrained_or_simple: str = "pretrained"
#         ) -> None:
#         super().__init__()
#         self.frames_per_clip = frames_per_clip
#         self.height = height
#         self.width = width
#         self.pretrained_or_simple = pretrained_or_simple
#         self.videopaths_labels_samples = self.make_dataset(path_to_videos=path_to_dataset)
    
#     def get_video_label(self, video_filename: str) -> int:
#         """ Get the label of the video

#         Args:
#             video_filename (str): path to the video

#         Returns:
#             int: label of the video
#         """
#         match = re.search(r'class_(\d+)', video_filename)
#         if match:
#             # DONT FORGET TO SUBSTRACT 1 FROM THE CLASS ID
#             class_id = int(match.group(1))
#         else:
#             print("No class ID found in the input string.")
#         return class_id
    
#     def get_video_uid(self, video_filename: str) -> int:
#         """ Get the uid of the video

#         Args:
#             video_filename (str): path to the video

#         Returns:
#             int: uid of the video
#         """
#         match = re.search(r'uid_(\d+)', video_filename)
#         if match:
#             uid = int(match.group(1))
#         else:
#             print("No uid found in the input string.")
#         return uid
    
#     def get_video_label_and_uid(self, filename) -> Tuple[int, int]:
#         """ Get the label and uid of the video

#         Args:
#             filename (str): path to the video

#         Returns:
#             Tuple[int, int]: label and uid of the video
#         """
#         label = self.get_video_label(video_filename=filename)
#         uid = self.get_video_uid(video_filename=filename)
#         return label, uid
    
#     def get_max_label(self) -> int:
#         """ Get the maximum label of the dataset

#         Returns:
#             int: the maximum label of the dataset
#         """
#         max_label = 0
#         for video_path, label in self.videopaths_labels_samples:
#             if label > max_label:
#                 max_label = label
#         return max_label
    
#     def make_dataset(self, path_to_videos: str) -> Tuple[List[str], List[int]]:
#         """ Get the paths of the videos

#         Args:
#             path_to_videos (str): path to the videos

#         Returns:
#             Tuple[List[str], List[int]]: list of video paths, list of video labels
#         """
#         video_paths = []
#         for root, _, files_or_folders in os.walk(path_to_videos):
#             for file_or_folder in files_or_folders:
#                 if ".avi" in file_or_folder:
#                     video_avi_file_path = os.path.join(root, file_or_folder)
#                     video_paths.append(video_avi_file_path)
#         sorted_video_paths = sorted(video_paths, key=lambda filename: self.get_video_label_and_uid(filename=filename))
#         samples = []
#         for video_path in sorted_video_paths:
#             video_label = self.get_video_label(video_filename=video_path)
#             samples.append((video_path, video_label))
#         return samples
        
#     def get_new_video_indices(
#             self,
#             video_total_frames: int, 
#             number_of_frames: int               
#         ) -> List[np.ndarray]:
#         """ Get the indices of the frames to keep

#         Args:
#             video_total_frames (int): the total number of frames of the video
#             number_of_frames (int): the number of frames to keep for each video

#         Returns:
#             List[np.ndarray]: list of arrays of the indices of the frames to keep
#         """
#         #TODO: Fix the case when the number of frames is odd
#         # video_frames_indices = []
#         # number_of_steps = video_total_frames // number_of_frames # for example 101 // 25 = 4
#         # if video_total_frames % 2 == 0:
#         #     video_median = video_total_frames // 2
#         # else:
#         #     video_median = (video_total_frames // 2) + 1
#         # half_number_of_frames = (number_of_steps * number_of_frames) // 2
#         # video_start = video_median - half_number_of_frames
#         # video_end = video_median + half_number_of_frames
#         # for step in range(0, number_of_steps):
#         #     video_frames_indices_step = np.arange(video_start + step, video_end + step, number_of_steps).tolist()
#         #     video_frames_indices.append(video_frames_indices_step)
#         # return video_frames_indices
#         video_frames_indices = []
#         number_of_steps = video_total_frames // number_of_frames # for example 101 // 25 = 4
#         video_median = video_total_frames // 2
#         half_number_of_frames = (number_of_steps * number_of_frames) // 2
#         video_start = video_median - half_number_of_frames
#         video_end = video_median + half_number_of_frames
#         for step in range(0, number_of_steps):
#             video_frames_indices_step = np.arange(video_start + step, video_end + step, number_of_steps).tolist()
#             video_frames_indices.append(video_frames_indices_step)
#         return video_frames_indices
    
#     def transform_frame(self, frame: np.ndarray) -> torch.Tensor:
#         """ Transform a frame

#         Args:
#             frame (np.ndarray): a frame

#         Returns:
#             torch.Tensor: the transformed frame
#         """
#         if self.pretrained_or_simple == "simple":
#             ###########################################################################
#             ###                              Option 1                               ###
#             ###########################################################################
#             # frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#             # frame = frame / 255.
#             # frame = torch.tensor(frame, dtype=torch.float32)
#             # frame = frame.permute(2, 0, 1)
#             # frame = frame.unsqueeze(0)
#             # #frame = nn.functional.interpolate(frame, (256, 256))
#             # frame = nn.functional.interpolate(frame, (196, 196))
#             # frame = frame.squeeze(0)
#             ###########################################################################
#             ###                              Option 2                               ###
#             ###########################################################################
#             # Resize the frame while maintaining the aspect ratio
#             f_height, f_width, f_channels = frame.shape
            
#             new_width = int(max(self.width, f_width))
#             new_height = int(max(self.height, f_height))

#             frame = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_LINEAR)

#             # Calculate crop start position for the central crop
#             crop_x = (new_width - self.width) // 2
#             crop_y = (new_height - self.height) // 2

#             # Perform central crop
#             frame = frame[crop_y:crop_y + self.height, crop_x:crop_x + self.width]

#             # Rescale values to [0.0, 1.0]
#             frame = frame.astype(np.float32) / 255.0

#             # Normalize using mean and std
#             mean = [0.43216, 0.394666, 0.37645]
#             std = [0.22803, 0.22145, 0.216989]
#             frame = (frame - mean) / std

#             # Convert to PyTorch tensor
#             frame = torch.tensor(frame, dtype=torch.float32)
#             frame = frame.permute(2, 0, 1)

#         elif "pretrained" in self.pretrained_or_simple:
#             #_____________________________ Old Way _________________________________#
#             # frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#             # # Resize the frame to resize_size=[128, 171]
#             # frame = cv2.resize(frame, (171, 128), interpolation=cv2.INTER_LINEAR)

#             # # Central crop of crop_size=[112, 112]
#             # crop_x = (171 - 112) // 2
#             # crop_y = (128 - 112) // 2
#             # frame = frame[crop_y:crop_y+112, crop_x:crop_x+112]

#             #_____________________________ New Way _________________________________#
#             frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
#             # Rescale values to [0.0, 1.0]
#             frame = frame.astype(np.float32) / 255.0

#             # Normalize using mean and std
#             mean = [0.43216, 0.394666, 0.37645]
#             std = [0.22803, 0.22145, 0.216989]
#             frame = (frame - mean) / std

#             frame = torch.tensor(frame, dtype=torch.float32)
#             frame = frame.permute(2, 0, 1)
            
#             # Change dimensions to (..., C, T, H, W)
#             #frame = np.transpose(frame, (2, 0, 1))  # (C, H, W) to (C, H, W)

#         else:
#             print("Choose between pretrained or simple")
#         return frame
    
#     def get_video_frames(self, video_path: str) -> torch.Tensor:
#         """ Get the frames of a video

#         Args:
#             video_path (str): path to the video

#         Returns:
#             torch.Tensor: the frames of the video
#         """
#         try:
#             frame_list = []
#             video_capture = cv2.VideoCapture(video_path)
            
#             if not video_capture.isOpened():
#                 print("Error opening video stream or file")

#             while video_capture.isOpened():
#                 another_frame, frame = video_capture.read()
#                 if not another_frame:
#                     break
#                 frame = self.transform_frame(frame)
#                 # Ensure that all frames have the same shape (H, W, C)
#                 if len(frame_list) > 0 and frame.shape != frame_list[0].shape:
#                     print("WTF BRO"*10)
#                     raise ValueError("Frames have inconsistent shapes")
#                 frame_list.append(frame)
#                 del frame  

#             num_frames = len(frame_list)
#             video_capture.release()
#             cv2.destroyAllWindows()

#         except Exception as e:
#             raise ValueError("An exception occurred while loading video: %s", str(e))

#         return frame_list, num_frames
    
#     def get_video(self, video_path: str) -> torch.Tensor:
#         """ Convert the video path to a tensor of shape (C, T, H, W)

#         Args:
#             video_path (str): path to the video

#         Returns:
#             torch.Tensor: video sample
#         """
#         frames, num_of_frames = self.get_video_frames(video_path=video_path)
#         #print(f"Video has {num_of_frames} frames")
#         if num_of_frames >= self.frames_per_clip : 
#             new_video_indices = self.get_new_video_indices(video_total_frames=num_of_frames, number_of_frames=self.frames_per_clip)
#             new_video_indices_median_choice = len(new_video_indices) // 2
#             new_video_indices_to_keep = new_video_indices[new_video_indices_median_choice]
#             new_video_list = []
#             for indices in new_video_indices_to_keep:
#                 new_video_list.append(frames[indices])
#         else:
#             frames_to_append = self.frames_per_clip - num_of_frames
#             new_video_list = []
#             for i in range(num_of_frames):
#                 new_video_list.append(frames[i])
#             for j in range(frames_to_append):
#                 new_video_list.append(frames[-1])
        
#         video = torch.stack(new_video_list)
#         video = video.permute(1, 0, 2, 3)
#         del frames
#         del new_video_list
        
#         return video
    
#     def __len__(self):
#         """ Get the length of the dataset

#         Returns:
#             int: the length of the dataset
#         """
#         return len(self.videopaths_labels_samples)
    
#     def __getitem__(self, idx):
#         """ Get an item from the dataset

#         Args:
#             idx (int): index of the item

#         Returns:
#             Tuple[torch.Tensor, torch.Tensor] : video, label
#         """   
#         video_path, label = self.videopaths_labels_samples[idx]
#         video = self.get_video(video_path=video_path)
#         return video, label

# def isogd_custom_train_val_test_split(
#         path_to_dataset: str,
#         frames_per_clip: int = 32,
#         height: int = 112,
#         width: int = 112,
#         pretrained_or_simple: str = "pretrained"
#     ) -> Tuple[IsoGD, IsoGD, IsoGD]:
#     """ Split the IsoGD dataset into train, validation and test sets

#     Args:
#         path_to_dataset (str): path to the dataset
#         rgb_or_depth (str): choose between "rgb", "depth" or "rgb_n_depth"
#         number_of_frames (int): choose the number of frames to keep
#         number_of_steps (int): choose the number of steps to skip

#     Returns:
#         Tuple[IsoGD, IsoGD, IsoGD]: datasets for train, validation and test for the IsoGD dataset
#     """
#     train_path_to_dataset = path_to_dataset + "train/"
#     isogd_trainset = IsoGD(
#         path_to_dataset=train_path_to_dataset,
#         frames_per_clip=frames_per_clip,
#         height=height,
#         width=width,
#         pretrained_or_simple=pretrained_or_simple
#     )
    
#     valid_path_to_dataset = path_to_dataset + "valid/"
#     isogd_validset = IsoGD(
#         path_to_dataset=valid_path_to_dataset,
#         frames_per_clip=frames_per_clip,
#         height=height,
#         width=width,
#         pretrained_or_simple=pretrained_or_simple
#     )

#     test_path_to_dataset = path_to_dataset + "test/"
#     isogd_testset = IsoGD(
#         test_path_to_dataset,
#         frames_per_clip=frames_per_clip,
#         height=height,
#         width=width,
#         pretrained_or_simple=pretrained_or_simple
#     )

#     return isogd_trainset, isogd_validset, isogd_testset

##################################################################################################################################
###                                  Fixed Frames Method : UNDER/OVER sampling                                         ### end ###
##################################################################################################################################

####################################################################################################################################
###                         Fixed Frames Method : Sliding Window Manner / Video Pulling                                ### start ###
####################################################################################################################################



##################################################################################################################################
###                         Fixed Frames Method : Sliding Window Manner / Video Pulling                                ### end ###
##################################################################################################################################

if __name__ == "__main__":
    isogd_trainset, isogd_validset, isogd_testset = isogd_custom_train_val_test_split(path_to_dataset="/media/user/My Passport/NTUA/datasets/IsoGD_sort_4sure/")
    print(f"The length of UCF101 trainset is {len(isogd_trainset)}")
    print(f"The length of UCF101 testset is {len(isogd_validset)}")
    print(f"The length of UCF101 testset is {len(isogd_testset)}")

    train_video, train_label = isogd_trainset[0]
    print(f"The shape of the train video 0 is {train_video.shape}")
    print(f"The label of the train video 0 is {train_label} and type {type(train_label)}")

    train_video2, train_label2 = isogd_trainset[-1]
    print(f"The shape of the train video -1 is {train_video2.shape}")
    print(f"The label of the train video -1 is {train_label2} and type {type(train_label2)}")