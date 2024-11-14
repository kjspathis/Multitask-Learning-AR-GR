import numpy as np
import os
import shutil
from tqdm import tqdm
from typing import Dict, List, Tuple
import sys

# Evaluations == Cross Subject (cs) + Cross View (cv)

# Cross Subject Evaluation
#eval_set = [1, 2, 4, 5, 8, 9, 13, 14, 15, 16, 17, 18, 19, 25, 27, 28, 31, 34, 35, 38, 45, 46, 47, 49, 50, 52, 53, 54, 55, 56, 57, 58, 59, 70, 74, 78, 80, 81, 82, 83, 84, 85, 86, 89, 91, 92, 93, 94, 95, 97, 98, 100, 103]

def get_a0_id(video_filename: str) -> int:
    if video_filename.endswith("_rgb.avi"):
        dropped_suffix = video_filename[:-8] 
        a0 = int(dropped_suffix[-3:])
    return a0

def get_s0_id(video_filename: str) -> int:
    if video_filename.endswith("_rgb.avi"):
        dropped_suffix = video_filename[:-8] 
        dropped_thrash = dropped_suffix[:-16]
        s0 = int(dropped_thrash[-3:])
    return s0

def get_p0_id(video_filename: str) -> int:
    if video_filename.endswith("_rgb.avi"):
        dropped_suffix = video_filename[:-8] 
        dropped_thrash = dropped_suffix[:-8]
        p0 = int(dropped_thrash[-3:])
    return p0

def get_c0_id(video_filename: str) -> int:
    if video_filename.endswith("_rgb.avi"):
        dropped_suffix = video_filename[:-8] 
        dropped_thrash = dropped_suffix[:-12]
        c0 = int(dropped_thrash[-3:])
    return c0

def get_r0_id(video_filename: str) -> int:
    if video_filename.endswith("_rgb.avi"):
        dropped_suffix = video_filename[:-8] 
        dropped_thrash = dropped_suffix[:-4]
        r0 = int(dropped_thrash[-3:])
    return r0

def get_video_info(filename) -> Tuple[int, int]:
    s0 = get_s0_id(video_filename=filename)
    a0 = get_a0_id(video_filename=filename)
    p0 = get_p0_id(video_filename=filename)
    c0 = get_c0_id(video_filename=filename)
    r0 = get_r0_id(video_filename=filename)
    return s0, a0, c0, p0, r0

def nturgbd_get_video_paths_n_labels(
        train_test: str, 
        path_to_videos: str
    ) -> Tuple[List[str], List[int]]:
    """ Get the paths of the videos

    Args:
        path_to_videos (str): path to the videos

    Returns:
        Tuple[List[str], List[int]]: list of video paths, list of video labels
    """

    # "A1, A7, A13, A19, A25, A31, A37, A43, A49, A55, A61, A67, A73, A79, A85, A91, A97, A103, A109, A115"
    # eval_set = [1, 7, 13, 19, 25, 31, 37, 43, 49, 55, 61, 67, 73, 79, 85, 91, 97, 103, 109, 115]

    # Cross Subject Evaluation
    eval_set = [1, 2, 4, 5, 8, 9, 13, 14, 15, 16, 17, 18, 19, 25, 27, 28, 31, 34, 35, 38, 45, 46, 47, 49, 50, 52, 53, 54, 55, 56, 57, 58, 59, 70, 74, 78, 80, 81, 82, 83, 84, 85, 86, 89, 91, 92, 93, 94, 95, 97, 98, 100, 103]
    eval_set = np.array(eval_set)

    video_paths = []
    for root, _, files_or_folders in tqdm(os.walk(path_to_videos), desc="Read and sort all the RGB avi files"):
        for file_or_folder in files_or_folders:
            if "_rgb.avi" in file_or_folder:
                video_avi_file_path = os.path.join(root, file_or_folder)
                video_paths.append(video_avi_file_path)
    sorted_video_paths = sorted(video_paths, key=lambda filename: get_video_info(filename=filename))
    
    sorted_video_paths_per_set, sorted_video_labels_per_set = [], []
    for video_path in tqdm(sorted_video_paths, desc="Choose only the " + train_test + "set"):
        action_id = get_a0_id(video_path)
        subject_id = get_p0_id(video_path)
        if train_test == "train":
            if subject_id in eval_set:
                sorted_video_paths_per_set.append(video_path)
                sorted_video_labels_per_set.append(action_id)
        elif train_test == "test":
            if subject_id not in eval_set:
                sorted_video_paths_per_set.append(video_path)
                sorted_video_labels_per_set.append(action_id)
        else:
            print("Wrong train_test input!")

    return sorted_video_paths_per_set, sorted_video_labels_per_set

def nturgbd_change_all_videos_location(
        train_test: str,
        video_filepaths: List[str], 
        path_to_new_dataset: str,
        video_filepaths_to_labels: Dict[str, int]
    ) -> None:
    """ Change all videos location

    Args:
        train_val_test (str): _description_
        video_filepaths (List[str]): _description_
        path_to_new_dataset (str): _description_
        video_filepaths_to_labels (Dict[str, int]): _description_

    Returns:
        None: -
    """
    video_unique_id = 0
    for video_input_path in tqdm(video_filepaths, desc="Get videos labels match of " + train_test + "set"):
        video_label = video_filepaths_to_labels[video_input_path]
        video_output_dir = path_to_new_dataset + train_test + "/class_" +  str(video_label-1)
        if not os.path.exists(video_output_dir):
            os.makedirs(video_output_dir)
        video_output_path = video_output_dir + "/class_" + str(video_label-1) + "_uid_" + str(video_unique_id) + ".avi"
        shutil.copy(video_input_path, video_output_path)
        video_unique_id += 1
    return None

def nturgbd_sort_dataset(
        train_test: str,
        path_to_dataset: str, 
        path_to_new_dataset: str
    ) -> None :
    """ Generate the IsoGD dataset to have format np.array of videos (frames, channels, height, width) and np.array of labels

    Args:
        train_val_test (str): choose between "train", "valid" or "test" set
        path_to_dataset (str): path to the dataset
        path_to_new_dataset (str): path to the new dataset
        number_of_frames (int): number of frames to keep
        width (int): width of the frames
        height (int): height of the frames

    Returns:
        None: -
    """
    
    video_filepaths, video_labels = nturgbd_get_video_paths_n_labels(
        train_test=train_test,
        path_to_videos=path_to_dataset
    )

    video_filepaths_to_labels = dict(zip(video_filepaths, video_labels))

    nturgbd_change_all_videos_location(
        train_test=train_test,
        video_filepaths=video_filepaths, 
        path_to_new_dataset=path_to_new_dataset,
        video_filepaths_to_labels=video_filepaths_to_labels
    )

    return None

path_to_videos_in = "/media/user/My Passport/NTUA/datasets/NTURGBD_all/"
path_to_videos_out = "/media/user/One Touch/konstantinos/NTURGBD_sorted/"

nturgbd_sort_dataset(
    train_test="train",
    path_to_dataset=path_to_videos_in, 
    path_to_new_dataset=path_to_videos_out
)

nturgbd_sort_dataset(
    train_test="test",
    path_to_dataset=path_to_videos_in, 
    path_to_new_dataset=path_to_videos_out
)
