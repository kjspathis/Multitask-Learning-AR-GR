import os
import shutil
from tqdm import tqdm
from typing import Dict, List, Tuple
import sys


def isogd_get_video_paths(
        train_val_test: str,
        path_to_videos: str, 
        file_extension: str
    ) -> Tuple[List[str], List[str]]:
    """ Get the paths of the RGB or Depth videos

    Args:
        train_val_test (str): choose between "train", "valid" or "test" set
        path_to_videos (str): path to the videos
        file_extension (str): file extension of the videos (e.g. ".avi")

    Returns:
        Tuple[List[str], List[str]]: list of RGB video paths, list of Depth video paths
    """
    if train_val_test == "train":
        path_to_videos = path_to_videos + "IsoGD_phase_1/train/"
    elif train_val_test == "valid":
        path_to_videos = path_to_videos + "IsoGD_phase_1/valid/"
    elif train_val_test == "test":
        path_to_videos = path_to_videos + "IsoGD_phase_2/test/"
    else:
        print("Error: train_val_test must be 'train', 'valid' or 'test'.")
    rgb_avi_files, depth_avi_files = [], []
    for root, _, files_or_folders in os.walk(path_to_videos):
        for file_or_folder in files_or_folders:
            if "M" in file_or_folder and file_or_folder.endswith(file_extension) :
                rgb_avi_file_path = os.path.join(root, file_or_folder)
                rgb_avi_files.append(rgb_avi_file_path)
            elif "K" in file_or_folder and file_or_folder.endswith(file_extension) :
                depth_avi_file_path = os.path.join(root, file_or_folder)
                depth_avi_files.append(depth_avi_file_path)
            else:
                print("Error: RGB and depth file paths do not match.")
    
    rgb_avi_files.sort()
    depth_avi_files.sort()
    return rgb_avi_files, depth_avi_files

def isogd_get_labels(
        train_val_test: str,
        path_to_labels: str
    ) -> Tuple[Dict[str, int], Dict[str, int]]:
    """ Get the labels of the RGB or Depth videos

    Args:
        train_val_test (str): choose between "train", "valid" or "test" set
        path_to_labels (str): path to the labels

    Returns:
        Tuple[Dict[str, int], Dict[str, int]]: dictionary of RGB video paths to labels, dictionary of Depth video paths to labels
    """
    path_to_labels = path_to_labels + "IsoGD_labels/" + train_val_test + ".txt"
    rgbs_to_labels, depths_to_labels = {}, {}
    with open(path_to_labels, 'r') as labels_file:
        for line in tqdm(labels_file, desc="Get labels"):
            rgb_file_path, depth_file_path, label = line.split(" ")
            rgb_file_path = rgb_file_path.split("/")[-1]
            depth_file_path = depth_file_path.split("/")[-1]
            label = int(label)
            if "M" in rgb_file_path and "K" in depth_file_path:
                rgbs_to_labels[rgb_file_path] = label
                depths_to_labels[depth_file_path] = label
            elif "K" in rgb_file_path and "M" in depth_file_path:
                rgbs_to_labels[depth_file_path] = label
                depths_to_labels[rgb_file_path] = label
            else:
                print("Error: RGB and depth file paths do not match.")
    return rgbs_to_labels, depths_to_labels

def isogd_change_all_videos_location(
        train_val_test: str,
        path_to_new_dataset: str,
        rgb_video_filepaths: List[str],
        depth_video_filepaths: List[str], 
        rgb_video_filepaths_to_labels: Dict[str, int],
        depth_video_filepaths_to_labels: Dict[str, int]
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
    assert len(rgb_video_filepaths) == len(depth_video_filepaths), "Error: RGB and depth file paths do not match."
    video_unique_id = 0
    for i in tqdm(range(len(rgb_video_filepaths)), desc="Get videos labels match of " + train_val_test + "set"):
        # for the rgb videos
        rgb_video_input_path = rgb_video_filepaths[i]
        rgb_video_label = rgb_video_filepaths_to_labels[rgb_video_input_path.split("/")[-1]]
        rgb_video_output_dir = path_to_new_dataset + "/rgb/" + train_val_test + "/class_" +  str(rgb_video_label-1)
        if not os.path.exists(rgb_video_output_dir):
            os.makedirs(rgb_video_output_dir)
        rgb_video_output_path = rgb_video_output_dir + "/class_" + str(rgb_video_label-1) + "_uid_" + str(video_unique_id) + "_rgb.avi"
        shutil.copy(rgb_video_input_path, rgb_video_output_path)

        # for the depth videos
        depth_video_input_path = depth_video_filepaths[i]
        depth_video_label = depth_video_filepaths_to_labels[depth_video_input_path.split("/")[-1]]
        depth_video_output_dir = path_to_new_dataset + "/depth/" + train_val_test + "/class_" +  str(depth_video_label-1)
        if not os.path.exists(depth_video_output_dir):
            os.makedirs(depth_video_output_dir)
        depth_video_output_path = depth_video_output_dir + "/class_" + str(depth_video_label-1) + "_uid_" + str(video_unique_id) + "_depth.avi"
        shutil.copy(depth_video_input_path, depth_video_output_path)

        video_unique_id += 1
    return None

def isogd_sort_dataset(
        train_val_test: str,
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
    
    rgb_avi_files, depth_avi_files = isogd_get_video_paths(
        train_val_test=train_val_test,
        path_to_videos=path_to_dataset, 
        file_extension=".avi"
    )
    print("len rgb avi files :",len(rgb_avi_files))
    rgb_videos_paths_to_labels, depth_videos_paths_to_labels = isogd_get_labels(
        train_val_test=train_val_test,
        path_to_labels=path_to_dataset
    )
    print("len rgb_videos_paths_to_labels :",len(rgb_videos_paths_to_labels))
    isogd_change_all_videos_location(
        train_val_test=train_val_test,
        path_to_new_dataset=path_to_new_dataset,
        rgb_video_filepaths=rgb_avi_files,
        depth_video_filepaths=depth_avi_files, 
        rgb_video_filepaths_to_labels=rgb_videos_paths_to_labels,
        depth_video_filepaths_to_labels=depth_videos_paths_to_labels
    )
    print("RGB and Depth Dataset Created!")
    return None

path_to_videos_in = "/media/user/DATA/NTUA/LESSONS/VScode_base/learned-weight-sharing/datasets/IsoGD_2/"
path_to_videos_out = "/media/user/My Passport/NTUA/datasets_2/IsoGD_sort_rgb_n_depth/"

isogd_sort_dataset(
    train_val_test="train",
    path_to_dataset=path_to_videos_in, 
    path_to_new_dataset=path_to_videos_out
)

isogd_sort_dataset(
    train_val_test="valid",
    path_to_dataset=path_to_videos_in, 
    path_to_new_dataset=path_to_videos_out
)

isogd_sort_dataset(
    train_val_test="test",
    path_to_dataset=path_to_videos_in, 
    path_to_new_dataset=path_to_videos_out
)