import numpy as np
import os
from tqdm import tqdm
from typing import Dict, List, Tuple
from collections import OrderedDict
import subprocess
import sys
import traceback


total_videos_dropped = 0

def ucf101_get_video_paths_n_labels(
        train_test: str,
        path_to_videos: str, 
        path_to_labels: str,
        file_extension: str
    ) -> Tuple[List[str], List[str]]:
    """ Get the paths of the RGB videos of UCF-101 dataset

    Args:
        train_test (str): choose between "train" or "test" set
        path_to_videos (str): path to the videos
        path_to_labels (str): path to the labels txt file
        file_extension (str): file extension of the videos (e.g. ".avi")

    Returns:
        Tuple[List[str], List[str]]: list of RGB video paths, list of video labels (respectively)
    """

    all_videos_to_labels = OrderedDict()
    with open(path_to_labels+"all_labels.txt", "r") as labels_file:
        lines = labels_file.readlines()
        for line in lines:
            video_name = line.split(" ")[0].split("/")[1].strip()
            video_label = int(line.split(" ")[1].strip())
            all_videos_to_labels[video_name] = video_label

    with open(path_to_labels+train_test+"list01.txt", "r") as labels_file:
        lines = labels_file.readlines()
        video_names, video_labels_mid = [], []
        video_labels_dict = OrderedDict()
        for line in lines:
            video_name = line.split(" ")[0].split("/")[1].strip()
            video_names.append(video_name)
            video_label = all_videos_to_labels[video_name]
            video_labels_mid.append(video_label)
            video_labels_dict[video_name] = video_label
    
    video_filepaths, video_labels  = [], []
    for root, _, files_or_folders in os.walk(path_to_videos):
        for file_or_folder in files_or_folders:
            if file_or_folder in video_names and file_or_folder.endswith(file_extension) :
                video_filepath = os.path.join(root, file_or_folder)
                video_filepaths.append(video_filepath)
                video_labels.append(video_labels_dict[file_or_folder])
    
    return video_filepaths, video_labels


def ucf101_get_total_frames(video_input_path) -> int:
    """ Get the total number of frames of a video

    Args:
        video_input_path (_type_): path to the video

    Raises:
        ValueError: error if the video cannot be loaded or the frames cannot be counted

    Returns:
        int: total number of frames of the video
    """
    try:
        ffprobe_command = [
            'ffprobe',
            '-v', 'error',
            '-count_frames',
            '-select_streams', 'v:0',
            '-show_entries', 'stream=nb_read_frames',
            '-of', 'default=nokey=1:noprint_wrappers=1',
            video_input_path
        ]
        output = subprocess.check_output(
            ffprobe_command,
            stderr=subprocess.STDOUT
        )
        total_frames = int(output)
    except Exception as e:
        raise ValueError("An exception occurred while loading video: %s", str(e))
    return total_frames

def ucf101_get_new_video_frames_indices(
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
    #TODO: Fix the case when the number of frames is odd
    if video_total_frames >= number_of_frames:
        video_frames_indices_mid = []
        number_of_steps = video_total_frames // number_of_frames                                                    # for example 101 // 25 = 4
        video_median = video_total_frames // 2                                                                      # for example 101 // 2 = 50                                                   
        half_number_of_frames = (number_of_steps * number_of_frames) // 2                                           # for example 101 //
        video_start = video_median - half_number_of_frames
        video_end = video_median + half_number_of_frames
        for step in range(0, number_of_steps):
            video_frames_indices_step = np.arange(video_start + step, video_end + step, number_of_steps).tolist()
            video_frames_indices_mid.append(video_frames_indices_step)
        video_frames_indices_median = len(video_frames_indices_mid)//2
        video_frames_indices = video_frames_indices_mid[video_frames_indices_median]
    else:
        print(100*"~")
        print(100*"~")
        print(100*"E")
        print(100*"~")
        print(100*"~")
        num_frames_to_append = number_of_frames - video_total_frames
        video_frames_indices = np.arange(0, video_total_frames, 1).tolist()
        for _ in range(num_frames_to_append):
            frame_to_append = video_total_frames - 1
            video_frames_indices.append(frame_to_append)
    assert len(video_frames_indices) == number_of_frames, "Something went wrong! The number of video frames indices is NOT equal to the number of frames"
    return video_frames_indices

def ucf101_convert_video(
        train_test: str,
        video_input_path: str,
        video_output_path: str,
        number_of_frames: int,
        videos_paths_labels_match: Dict[str, int],
        video_unique_id: int
    ) -> None:
    """ Convert the video to videos of number_of_frames frames

    Args:
        train_val_test (str): choose between "train", "valid" or "test" set
        video_input_path (str): path to the video
        video_output_path (str): path to the output videos
        number_of_frames (int): number of frames to keep
        width (int): width of the frames
        height (int): height of the frames
        videos_paths_labels_match (Dict[str, int]): a map of video paths to labels
        video_unique_id (int): unique id of the video

    Raises:
        ValueError: error if the video cannot be converted to the new format

    Returns:
        None: -
    """
    global total_videos_dropped  # Declare the variable as global

    # assuming there will be no overlap in the frames the number of steps is equal to the number of frames 
    video_label = videos_paths_labels_match[video_input_path]
    
    videos_output_path = video_output_path + train_test + "/class_" +  str(video_label-1)
    if not os.path.exists(videos_output_path):
        os.makedirs(videos_output_path)
    
    total_video_frames = ucf101_get_total_frames(video_input_path=video_input_path)
    
    video_frames_indices = ucf101_get_new_video_frames_indices(
        video_total_frames=total_video_frames, 
        number_of_frames=number_of_frames               
    )
        
    try:
        if video_input_path.endswith(".avi"):
            crop_x = (171 - 112) // 2
            crop_y = (128 - 112) // 2
            video_output_path_final = videos_output_path + "/class_" + str(video_label-1) + "_uid_" + str(video_unique_id) + ".avi"
            #filter_expression = f'select=eq(n\,{frame_indices_str}),setpts=PTS-STARTPTS,scale={width}:{height}'
            frame_indices_str = ')+eq(n\,'.join(map(str, video_frames_indices))
            filter_expression = f'select=eq(n\,{frame_indices_str}),setpts=PTS-STARTPTS,scale=171:128,crop=112:112:{crop_x}:{crop_y}'
                        
            ffmpeg_command = [
                'ffmpeg',
                '-i', video_input_path,
                '-vf', filter_expression,  
                '-sws_flags', 'bilinear',
                '-y', video_output_path_final
            ]
            
            # subprocess.call(ffmpeg_command)
            subprocess.run(ffmpeg_command)

    except Exception as e:
        #raise ValueError("An exception occurred while processing video: %s" % str(e))
        # Handle the exception differently
        print(f"An exception occurred while processing video: {str(e)}")
        # Optionally, print the traceback for more details
        traceback.print_exc()

        total_videos_dropped += 1
        
    return None

def ucf101_get_videos_labels_match(
        train_test: str,
        videos_paths_input: str, 
        videos_paths_output: str,
        number_of_frames: int, 
        videos_paths_labels_match: Dict[str, int]
    ) -> Dict[np.ndarray, int]:
    """ Get the videos and labels that match

    Args:
        train_val_test (str): choose between "train", "valid" or "test" set
        videos_paths_input (str): path to the videos
        videos_paths_output (str): path to the output videos
        number_of_frames (int): number of frames to keep
        width (int): width of the frames
        height (int): height of the frames
        rgb_or_depth (str): choose between "rgb", "depth" or "rgb_n_depth" videos
        videos_paths_labels_match (Dict[str, int]): a map of video paths to labels

    Returns:
        Dict[np.ndarray, int]: dictionary of videos to labels
    """
    video_unique_id = 0
    for video_path in tqdm(videos_paths_input, desc="Get videos labels match of " + train_test + "set"):
        ucf101_convert_video(
            train_test=train_test,
            video_input_path=video_path,
            video_output_path=videos_paths_output,
            number_of_frames=number_of_frames,
            videos_paths_labels_match=videos_paths_labels_match,
            video_unique_id=video_unique_id
        )
        video_unique_id += 1
    return None

def ucf101_datagenerator(
        train_test: str,
        path_to_dataset: str, 
        path_to_new_dataset: str,
        number_of_frames: int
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

    for video_path, video_label in video_filepaths_to_labels.items():
        print(f"{video_path} - {video_label}\n")
    sys.exit()
    ucf101_get_videos_labels_match(
        train_test=train_test,
        videos_paths_input=video_filepaths, 
        videos_paths_output=path_to_new_dataset,
        number_of_frames=number_of_frames,
        videos_paths_labels_match=video_filepaths_to_labels
    )

    print(f"UCF101 {train_test} dataset created successfully!")
    
    return None

path_to_videos_in = "/media/user/DATA/NTUA/LESSONS/VScode_base/learned-weight-sharing/datasets/UCF101/"
path_to_videos_out = "/media/user/My Passport/NTUA/datasets_2/UCF101_sort_edited/"

ucf101_datagenerator(
    train_test="train",
    path_to_dataset=path_to_videos_in, 
    path_to_new_dataset=path_to_videos_out,
    number_of_frames=32
)

ucf101_datagenerator(
    train_test="test",
    path_to_dataset=path_to_videos_in, 
    path_to_new_dataset=path_to_videos_out,
    number_of_frames=32
)