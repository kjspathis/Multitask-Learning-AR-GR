import os
import shutil
from tqdm import tqdm
from typing import Dict, List, Tuple
from collections import OrderedDict


#####################################################################
###___________________  This is for train  _______________________###
#####################################################################

# def ucf101_get_video_paths_n_labels(
#         train_test: str,
#         path_to_videos: str, 
#         path_to_labels: str,
#         file_extension: str
#     ) -> Tuple[List[str], List[str]]:
#     """ Get the paths of the RGB or Depth videos

#     Args:
#         path_to_videos (str): path to the videos
#         file_extension (str): file extension of the videos (e.g. ".avi")
#         rgb_or_depth (str): choose between "rgb", "depth" or "rgb_n_depth"

#     Returns:
#         Tuple[List[str], List[str]]: list of RGB video paths, list of Depth video paths
#     """

#     # read the labels file
#     with open(path_to_labels+train_test+"list01.txt", "r") as labels_file:
#         lines = labels_file.readlines()
#         video_names = [line.split(" ")[0].split("/")[1] for line in lines]
#         video_labels_mid = [int(line.split(" ")[1].strip()) for line in lines]
    
#     video_labels_dict = dict(zip(video_names, video_labels_mid))
    
#     video_filepaths, video_labels  = [], []
#     for root, _, files_or_folders in os.walk(path_to_videos):
#         for file_or_folder in files_or_folders:
#             if file_or_folder in video_names and file_or_folder.endswith(file_extension) :
#             #if file_or_folder.endswith(file_extension) :
#                 video_filepath = os.path.join(root, file_or_folder)
#                 video_filepaths.append(video_filepath)
#                 video_labels.append(video_labels_dict[file_or_folder])
    
#     return video_filepaths, video_labels


####################################################################
###___________________  This is for test  _______________________###
####################################################################

def ucf101_get_video_paths_n_labels(
        train_test: str,
        path_to_videos: str, 
        path_to_labels: str,
        file_extension: str
    ) -> Tuple[List[str], List[str]]:
    """ Get the paths of the RGB or Depth videos

    Args:
        path_to_videos (str): path to the videos
        file_extension (str): file extension of the videos (e.g. ".avi")
        rgb_or_depth (str): choose between "rgb", "depth" or "rgb_n_depth"

    Returns:
        Tuple[List[str], List[str]]: list of RGB video paths, list of Depth video paths
    """
    all_videos_to_labels = OrderedDict()
    with open(path_to_labels+"all_labels.txt", "r") as labels_file:
        lines = labels_file.readlines()
        for line in lines:
            video_name = line.split(" ")[0].split("/")[1].strip()
            video_label = int(line.split(" ")[1].strip())
            all_videos_to_labels[video_name] = video_label

    # read the labels file
    with open(path_to_labels+train_test+"list01.txt", "r") as labels_file:
        lines = labels_file.readlines()
        video_names, video_labels_mid = [], []
        for line in lines:
            video_name = line.split(" ")[0].split("/")[1].strip()
            video_names.append(video_name)
            video_label = all_videos_to_labels[video_name]
            video_labels_mid.append(video_label)
            
        # video_names = [line.split(" ")[0].split("/")[1] for line in lines]
        # video_labels_mid = [int(line.split(" ")[1].strip()) for line in lines]
    
    video_labels_dict = dict(zip(video_names, video_labels_mid))
    
    video_filepaths, video_labels  = [], []
    for root, _, files_or_folders in os.walk(path_to_videos):
        for file_or_folder in files_or_folders:
            if file_or_folder in video_names and file_or_folder.endswith(file_extension) :
            #if file_or_folder.endswith(file_extension) :
                video_filepath = os.path.join(root, file_or_folder)
                video_filepaths.append(video_filepath)
                video_labels.append(video_labels_dict[file_or_folder])
    
    return video_filepaths, video_labels

def ucf101_change_all_videos_location(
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

def ucf101_sort_dataset(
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
    
    path_to_videos = path_to_dataset + "root/"
    path_to_labels = path_to_dataset + "train_test_list/"
    
    video_filepaths, video_labels = ucf101_get_video_paths_n_labels(
        train_test=train_test,
        path_to_videos=path_to_videos, 
        path_to_labels=path_to_labels,
        file_extension=".avi"
    )

    video_filepaths_to_labels = dict(zip(video_filepaths, video_labels))

    ucf101_change_all_videos_location(
        train_test=train_test,
        video_filepaths=video_filepaths, 
        path_to_new_dataset=path_to_new_dataset,
        video_filepaths_to_labels=video_filepaths_to_labels
    )

    return None


path_to_videos_in = "/media/user/DATA/NTUA/LESSONS/VScode_base/learned-weight-sharing/datasets/UCF101/"
path_to_videos_out = "/media/user/My Passport/NTUA/datasets/UCF101_sort_edited/"

###___________________  This is for train  _______________________###

# ucf101_sort_dataset(
#     train_test="train",
#     path_to_dataset=path_to_videos_in, 
#     path_to_new_dataset=path_to_videos_out
# )

###___________________  This is for test  _______________________###

ucf101_sort_dataset(
    train_test="test",
    path_to_dataset=path_to_videos_in, 
    path_to_new_dataset=path_to_videos_out
)
