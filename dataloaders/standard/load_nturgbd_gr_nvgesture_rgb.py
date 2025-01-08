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

class NTURGBDGR_NVGestureRGB(Dataset):
    def __init__(
            self,
            path_to_ds_nturgbd: str,
            path_to_ds_nvgesture: str,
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
        
        self.classes_of_nturgbd_gr = [
            9, 22, 30, 33, 38, 39, 53, 57, 66, 68, 69, 70, 71, 
            76, 83, 85, 92, 94, 95, 96, 97, 111, 119
        ]
                
        self.nturgbd_gestures_mapped = OrderedDict()
        for i in range(0, len(self.classes_of_nturgbd_gr)):
            self.nturgbd_gestures_mapped[self.classes_of_nturgbd_gr[i]] = i + 25
        
        self.videopaths_labels_samples = self.make_dataset(path_to_nturgbd=path_to_ds_nturgbd, path_to_nvgesture=path_to_ds_nvgesture)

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

    def make_dataset(self, path_to_nturgbd: str, path_to_nvgesture: str) -> Tuple[List[str], List[int]]:
        """ Get the paths of the videos

        Args:
            path_to_videos (str): path to the videos

        Returns:
            Tuple[List[str], List[int]]: list of video paths, list of video labels
        """
        nvgesture_video_paths = []
        for root, _, files_or_folders in os.walk(path_to_nvgesture):
            for file_or_folder in files_or_folders:
                if ".avi" in file_or_folder:
                    video_avi_file_path = os.path.join(root, file_or_folder)
                    nvgesture_video_paths.append(video_avi_file_path)
        sorted_video_paths = sorted(nvgesture_video_paths, key=lambda filename: self.get_video_label_and_uid(filename=filename))
        
        samples = []
        for nvgesture_video_path in sorted_video_paths:
            nvgesture_video_label = self.get_video_label(video_filename=nvgesture_video_path)
            samples.append((nvgesture_video_path, nvgesture_video_label))

        nturgbd_classes_to_keep = []
        for class_id in self.classes_of_nturgbd_gr:
            nturgbd_classes_to_keep.append("class_" + str(class_id) + "_uid_")  
        
        nturgbd_video_paths = []
        for class_to_keep in nturgbd_classes_to_keep:
            for root, _, files_or_folders in os.walk(path_to_nturgbd):
                for file_or_folder in files_or_folders:
                    if((class_to_keep in file_or_folder) and (file_or_folder.endswith(".avi"))):
                        video_avi_file_path = os.path.join(root, file_or_folder)
                        nturgbd_video_paths.append(video_avi_file_path)
        nturgbd_sorted_video_paths = sorted(nturgbd_video_paths, key=lambda filename: self.get_video_label_and_uid(filename=filename))
        
        for nturgbd_video_path in nturgbd_sorted_video_paths:
            nturgbd_video_label = self.get_video_label(video_filename=nturgbd_video_path)
            nturgbd_video_label_new = self.nturgbd_gestures_mapped[nturgbd_video_label]
            samples.append((nturgbd_video_path, nturgbd_video_label_new))
        
        return samples
                    
    def transform_frame_OG_MTL_ARGR(self, frame: np.ndarray) -> torch.Tensor:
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

        # Rescale values to [0.0, 1.0] according to max 
        #frame = frame / np.max(frame)

        # Rescale values to [0.0, 1.0] according to min-max
        frame = (frame - np.min(frame)) / (np.max(frame) - np.min(frame))

        # mean=[0.485, 0.456, 0.406] and std=[0.229, 0.224, 0.225]

        # pytorch r3d_18
        # mean = [0.43216, 0.394666, 0.37645]
        # std = [0.22803, 0.22145, 0.216989]
        
        # pretrained from https://github.com/reetikaag/human-activity-recognition/tree/main/Resnet3D
        mean = [0.4345, 0.4051, 0.3775]
        std = [0.2768, 0.2713, 0.2737]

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

def nturgbd_gr_nvgesture_rgb_custom_train_val_test_split(
        path_to_ds_nturgbd: str,
        path_to_ds_nvgesture: str,
        frames_per_clip: int = 32,
        height: int = 112,
        width: int = 112,
        pretrained_or_simple: str = "pretrained"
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
    nturgbd_train_path_to_dataset = path_to_ds_nturgbd + "train/"
    nvgesture_train_path_to_dataset = path_to_ds_nvgesture + "train/"
    cross_trainset = NTURGBDGR_NVGestureRGB(
        path_to_ds_nturgbd=nturgbd_train_path_to_dataset,
        path_to_ds_nvgesture=nvgesture_train_path_to_dataset,
        frames_per_clip=frames_per_clip,
        height=height,
        width=width,
        pretrained_or_simple=pretrained_or_simple
    )
    
    nturgbd_valid_path_to_dataset = path_to_ds_nturgbd + "test/"
    nvgesture_valid_path_to_dataset = path_to_ds_nvgesture + "test/"
    cross_validset = NTURGBDGR_NVGestureRGB(
        path_to_ds_nturgbd=nturgbd_valid_path_to_dataset,
        path_to_ds_nvgesture=nvgesture_valid_path_to_dataset,
        frames_per_clip=frames_per_clip,
        height=height,
        width=width,
        pretrained_or_simple=pretrained_or_simple
    )

    nturgbd_test_path_to_dataset = path_to_ds_nturgbd + "test/"
    nvgesture_test_path_to_dataset = path_to_ds_nvgesture + "test/"
    cross_testset = NTURGBDGR_NVGestureRGB(
        path_to_ds_nturgbd=nturgbd_test_path_to_dataset,
        path_to_ds_nvgesture=nvgesture_test_path_to_dataset,
        frames_per_clip=frames_per_clip,
        height=height,
        width=width,
        pretrained_or_simple=pretrained_or_simple
    )

    return cross_trainset, cross_validset, cross_testset

#################################################################################################################################
#################################################################################################################################

class NTURGBDGR_NVGestureRGB_Overlap(Dataset):
    def __init__(
            self,
            path_to_ds_nturgbd: str,
            path_to_ds_nvgesture: str,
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
        
        self.classes_of_nturgbd_gr = [
            9, 22, 30, 33, 38, 39, 53, 57, 66, 68, 69, 70, 71, 
            76, 83, 85, 92, 94, 95, 96, 97, 111, 119
        ]
                
        self.nturgbd_gestures_mapped = OrderedDict()
        # Dummiest way to map the classes of NTURGBD-Gesture to the classes of IsoGD
        # but it is a visible way to understand the mapping and NOT make mistakes
        
        # Classes of NTURGBD that overalp with IsoGD
        self.nturgbd_gestures_mapped[68] = 258          # A69 thump up
        self.nturgbd_gestures_mapped[70] = 260          # A71 make ok sign --> 
        
        # Classes of NTURGBD that do NOT overalp with IsoGD
        self.nturgbd_gestures_mapped[9] = 25            # A10 clapping
        self.nturgbd_gestures_mapped[22] = 26           # A23 hand waving
        self.nturgbd_gestures_mapped[30] = 27           # A31 pointing to something with finger
        self.nturgbd_gestures_mapped[33] = 28           # A34 rub two hands together
        self.nturgbd_gestures_mapped[38] = 29           # A39 put the palms together
        self.nturgbd_gestures_mapped[39] = 30           # A40 cross hands in front (say stop)
        self.nturgbd_gestures_mapped[53] = 31           # A54 point finger at other person
        self.nturgbd_gestures_mapped[57] = 32           # A58 hand shaking
        self.nturgbd_gestures_mapped[66] = 33           # A67 hush (quite)
        self.nturgbd_gestures_mapped[69] = 34           # A70 thumbs down
        self.nturgbd_gestures_mapped[71] = 35           # A72 make victory sign
        self.nturgbd_gestures_mapped[76] = 36           # A77 snapping fingers
        self.nturgbd_gestures_mapped[83] = 37           # A84 play magic cube
        self.nturgbd_gestures_mapped[85] = 38           # A86 apply cream on hand back 
        self.nturgbd_gestures_mapped[92] = 39           # A93 shake fist
        self.nturgbd_gestures_mapped[94] = 40           # A95 hands up (both hands)
        self.nturgbd_gestures_mapped[95] = 41           # A96 cross arms
        self.nturgbd_gestures_mapped[96] = 42           # A97 arm circles
        self.nturgbd_gestures_mapped[97] = 43           # A98 arm swings
        self.nturgbd_gestures_mapped[111] = 44          # A112 high-five
        self.nturgbd_gestures_mapped[119] = 45          # A120 finger-guessing game (playing rock, paper, scissors)
        
        self.videopaths_labels_samples = self.make_dataset(path_to_nturgbd=path_to_ds_nturgbd, path_to_nvgesture=path_to_ds_nvgesture)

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

    def make_dataset(self, path_to_nturgbd: str, path_to_nvgesture: str) -> Tuple[List[str], List[int]]:
        """ Get the paths of the videos

        Args:
            path_to_videos (str): path to the videos

        Returns:
            Tuple[List[str], List[int]]: list of video paths, list of video labels
        """
        nvgesture_video_paths = []
        for root, _, files_or_folders in os.walk(path_to_nvgesture):
            for file_or_folder in files_or_folders:
                if ".avi" in file_or_folder:
                    video_avi_file_path = os.path.join(root, file_or_folder)
                    nvgesture_video_paths.append(video_avi_file_path)
        sorted_video_paths = sorted(nvgesture_video_paths, key=lambda filename: self.get_video_label_and_uid(filename=filename))
        
        samples = []
        for nvgesture_video_path in sorted_video_paths:
            nvgesture_video_label = self.get_video_label(video_filename=nvgesture_video_path)
            samples.append((nvgesture_video_path, nvgesture_video_label))

        nturgbd_classes_to_keep = []
        for class_id in self.classes_of_nturgbd_gr:
            nturgbd_classes_to_keep.append("class_" + str(class_id) + "_uid_")  
        
        nturgbd_video_paths = []
        for class_to_keep in nturgbd_classes_to_keep:
            for root, _, files_or_folders in os.walk(path_to_nturgbd):
                for file_or_folder in files_or_folders:
                    if((class_to_keep in file_or_folder) and (file_or_folder.endswith(".avi"))):
                        video_avi_file_path = os.path.join(root, file_or_folder)
                        nturgbd_video_paths.append(video_avi_file_path)
        nturgbd_sorted_video_paths = sorted(nturgbd_video_paths, key=lambda filename: self.get_video_label_and_uid(filename=filename))
        
        for nturgbd_video_path in nturgbd_sorted_video_paths:
            nturgbd_video_label = self.get_video_label(video_filename=nturgbd_video_path)
            nturgbd_video_label_new = self.nturgbd_gestures_mapped[nturgbd_video_label]
            samples.append((nturgbd_video_path, nturgbd_video_label_new))
        
        sorted_samples = sorted(samples, key=lambda x: x[1])
        return sorted_samples
                    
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

        # Rescale values to [0.0, 1.0] according to max 
        #frame = frame / np.max(frame)

        # Rescale values to [0.0, 1.0] according to min-max
        frame = (frame - np.min(frame)) / (np.max(frame) - np.min(frame))

        # mean=[0.485, 0.456, 0.406] and std=[0.229, 0.224, 0.225]

        # pytorch r3d_18
        mean = [0.43216, 0.394666, 0.37645]
        std = [0.22803, 0.22145, 0.216989]
        
        # pretrained from https://github.com/reetikaag/human-activity-recognition/tree/main/Resnet3D
        # mean = [0.4345, 0.4051, 0.3775]
        # std = [0.2768, 0.2713, 0.2737]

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

def nturgbd_gr_nvgesture_rgb_custom_train_val_test_split_overlap(
        path_to_ds_nturgbd: str,
        path_to_ds_nvgesture: str,
        frames_per_clip: int = 32,
        height: int = 112,
        width: int = 112,
        pretrained_or_simple: str = "pretrained"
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
    nturgbd_train_path_to_dataset = path_to_ds_nturgbd + "train/"
    nvgesture_train_path_to_dataset = path_to_ds_nvgesture + "train/"
    cross_trainset = NTURGBDGR_NVGestureRGB_Overlap(
        path_to_ds_nturgbd=nturgbd_train_path_to_dataset,
        path_to_ds_nvgesture=nvgesture_train_path_to_dataset,
        frames_per_clip=frames_per_clip,
        height=height,
        width=width,
        pretrained_or_simple=pretrained_or_simple
    )
    
    nturgbd_valid_path_to_dataset = path_to_ds_nturgbd + "test/"
    nvgesture_valid_path_to_dataset = path_to_ds_nvgesture + "test/"
    cross_validset = NTURGBDGR_NVGestureRGB_Overlap(
        path_to_ds_nturgbd=nturgbd_valid_path_to_dataset,
        path_to_ds_nvgesture=nvgesture_valid_path_to_dataset,
        frames_per_clip=frames_per_clip,
        height=height,
        width=width,
        pretrained_or_simple=pretrained_or_simple
    )

    nturgbd_test_path_to_dataset = path_to_ds_nturgbd + "test/"
    nvgesture_test_path_to_dataset = path_to_ds_nvgesture + "test/"
    cross_testset = NTURGBDGR_NVGestureRGB_Overlap(
        path_to_ds_nturgbd=nturgbd_test_path_to_dataset,
        path_to_ds_nvgesture=nvgesture_test_path_to_dataset,
        frames_per_clip=frames_per_clip,
        height=height,
        width=width,
        pretrained_or_simple=pretrained_or_simple
    )

    return cross_trainset, cross_validset, cross_testset