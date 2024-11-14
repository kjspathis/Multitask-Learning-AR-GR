from collections import OrderedDict
import os
import re
import shutil
from tqdm import tqdm
from typing import Dict, List, Tuple
import sys

def get_video_label(video_filename: str) -> int:
    match = re.search(r'class_(\d+)', video_filename)
    if match:
        class_id = int(match.group(1))
    else:
        print("No class ID found in the input string.")
    return class_id

def get_video_subject(video_filename: str) -> int:
    match = re.search(r'subject(\d+)', video_filename)
    if match:
        class_id = int(match.group(1))
    else:
        print("No class ID found in the input string.")
    return class_id

def get_video_r(video_filename: str) -> int:
    path = video_filename.split("/")[-2]
    if "subject" in path:
        r = int(path.split("r")[1])
    else:
        print("No class ID found in the input string.")
        sys.exit()
    return r

def get_video_info(filename) -> Tuple[int, int]:
    label = get_video_label(video_filename=filename)
    subject = get_video_subject(video_filename=filename)
    r = get_video_r(video_filename=filename)
    return label, subject, r

def nvgesture_get_video_paths_n_labels(
        train_test: str,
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
    path_to_video_data = path_to_videos + "Video_data/"
    rgb_avi_files, depth_avi_files = [], []
    for root, _, files_or_folders in os.walk(path_to_video_data):
        for file_or_folder in files_or_folders:
            if "color" in file_or_folder and file_or_folder.endswith(file_extension) :
                rgb_avi_file_path = os.path.join(root, file_or_folder)
                rgb_avi_files.append(rgb_avi_file_path)
            elif "depth" in file_or_folder and file_or_folder.endswith(file_extension) :
                depth_avi_file_path = os.path.join(root, file_or_folder)
                depth_avi_files.append(depth_avi_file_path)
            else:
                continue
    
    rgb_sorted_video_paths = sorted(rgb_avi_files, key=lambda filename: get_video_info(filename=filename))
    depth_sorted_video_paths = sorted(depth_avi_files, key=lambda filename: get_video_info(filename=filename))

    rgb_to_depth_map = OrderedDict()
    for rgb_path in rgb_sorted_video_paths:
        rgb_base_path = rgb_path.replace("sk_color.avi", "")
        for depth_path in depth_sorted_video_paths:
            depth_base_path = depth_path.replace("sk_depth.avi", "")
            if rgb_base_path == depth_base_path:
                rgb_to_depth_map[rgb_path] = depth_path
                break
    
    # nvgesture_train_correct_cvpr2016.lst    nvgesture_test_correct_cvpr2016.lst
    train_or_test_labels_file = path_to_videos + "nvgesture_" + train_test + "_correct_cvpr2016.lst"
    train_or_test_samples = []
    with open(train_or_test_labels_file, 'r') as labels_file:
        labels_lines = labels_file.readlines()
        for line in labels_lines:
            path_to_sample = line.split(" ")[0]
            train_or_test_sample = path_to_sample.replace("path:.","")
            train_or_test_samples.append(train_or_test_sample)

    train_or_test_rgb_to_depth_map = OrderedDict()
    for train_or_test_sample in train_or_test_samples:
        for rgb_path, depth_path in rgb_to_depth_map.items():
            if train_or_test_sample in rgb_path and train_or_test_sample in depth_path:
                train_or_test_rgb_to_depth_map[rgb_path] = depth_path
                break

    rgb_train_or_test_samples, rgb_train_or_test_labels = [], []
    depth_train_or_test_samples, depth_train_or_test_labels = [], []
    for rgb_path, depth_path in train_or_test_rgb_to_depth_map.items():
        rgb_train_or_test_samples.append(rgb_path)
        depth_train_or_test_samples.append(depth_path)
        rgb_train_or_test_labels.append(get_video_label(rgb_path))
        depth_train_or_test_labels.append(get_video_label(depth_path))  
    
    return rgb_train_or_test_samples, rgb_train_or_test_labels, depth_train_or_test_samples, depth_train_or_test_labels

def nvgesture_change_all_videos_location(
        train_test: str,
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
    for i in tqdm(range(len(rgb_video_filepaths)), desc="Get videos labels match of " + train_test + "set"):
        # for the rgb videos
        rgb_video_input_path = rgb_video_filepaths[i]
        rgb_video_label = rgb_video_filepaths_to_labels[rgb_video_input_path]
        rgb_video_output_dir = path_to_new_dataset + "rgb/" + train_test + "/class_" +  str(rgb_video_label-1)
        if not os.path.exists(rgb_video_output_dir):
            os.makedirs(rgb_video_output_dir)
        rgb_video_output_path = rgb_video_output_dir + "/class_" + str(rgb_video_label-1) + "_uid_" + str(video_unique_id) + "_rgb.avi"
        shutil.copy(rgb_video_input_path, rgb_video_output_path)

        # for the depth videos
        depth_video_input_path = depth_video_filepaths[i]
        depth_video_label = depth_video_filepaths_to_labels[depth_video_input_path]
        depth_video_output_dir = path_to_new_dataset + "depth/" + train_test + "/class_" +  str(depth_video_label-1)
        if not os.path.exists(depth_video_output_dir):
            os.makedirs(depth_video_output_dir)
        depth_video_output_path = depth_video_output_dir + "/class_" + str(depth_video_label-1) + "_uid_" + str(video_unique_id) + "_depth.avi"
        shutil.copy(depth_video_input_path, depth_video_output_path)

        video_unique_id += 1
    return None

def nvgesture_sort_dataset(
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

    rgb_train_or_test_samples, rgb_train_or_test_labels, depth_train_or_test_samples, depth_train_or_test_labels = nvgesture_get_video_paths_n_labels(
        train_test=train_test,
        path_to_videos=path_to_dataset, 
        file_extension=".avi"
    )
    
    rgb_video_filepaths_to_labels = dict(zip(rgb_train_or_test_samples, rgb_train_or_test_labels))
    depth_video_filepaths_to_labels = dict(zip(depth_train_or_test_samples, depth_train_or_test_labels))

    nvgesture_change_all_videos_location(
        train_test=train_test,
        path_to_new_dataset=path_to_new_dataset,
        rgb_video_filepaths=rgb_train_or_test_samples,
        depth_video_filepaths=depth_train_or_test_samples, 
        rgb_video_filepaths_to_labels=rgb_video_filepaths_to_labels,
        depth_video_filepaths_to_labels=depth_video_filepaths_to_labels
    )
    print("RGB and Depth Dataset Created!")
    return None

path_to_videos_in = "/media/user/One Touch/konstantinos/NVGesture_2/"
path_to_videos_out = "/media/user/One Touch/konstantinos/NVGesture_sort_rgb_n_depth/"

nvgesture_sort_dataset(
    train_test="train",
    path_to_dataset=path_to_videos_in, 
    path_to_new_dataset=path_to_videos_out
)

nvgesture_sort_dataset(
    train_test="test",
    path_to_dataset=path_to_videos_in, 
    path_to_new_dataset=path_to_videos_out
)

