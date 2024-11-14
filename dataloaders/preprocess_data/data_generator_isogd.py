import numpy as np
import os
from tqdm import tqdm
from typing import List, Tuple, Dict
import subprocess
import sys

total_videos_dropped = 0

def isogd_get_video_paths(
        train_val_test: str,
        path_to_videos: str, 
        file_extension: str,
        rgb_or_depth: str
    ) -> Tuple[List[str], List[str]]:
    """ Get the paths of the RGB or Depth videos

    Args:
        path_to_videos (str): path to the videos
        file_extension (str): file extension of the videos (e.g. ".avi")
        rgb_or_depth (str): choose between "rgb", "depth" or "rgb_n_depth"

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
            if rgb_or_depth == "rgb":
                if "M" in file_or_folder and file_or_folder.endswith(file_extension) :
                    rgb_avi_file_path = os.path.join(root, file_or_folder)
                    rgb_avi_files.append(rgb_avi_file_path)
            elif rgb_or_depth == "depth":
                if "K" in file_or_folder and file_or_folder.endswith(file_extension) :
                    depth_avi_file_path = os.path.join(root, file_or_folder)
                    depth_avi_files.append(depth_avi_file_path)
            elif rgb_or_depth == "rgb_n_depth":
                if "M" in file_or_folder and file_or_folder.endswith(file_extension) :
                    rgb_avi_file_path = os.path.join(root, file_or_folder)
                    rgb_avi_files.append(rgb_avi_file_path)
                elif "K" in file_or_folder and file_or_folder.endswith(file_extension) :
                    depth_avi_file_path = os.path.join(root, file_or_folder)
                    depth_avi_files.append(depth_avi_file_path)
                else:
                    print("Error: RGB and depth file paths do not match.")
            else:
                print("Error: rgb_or_depth must be 'rgb', 'depth' or 'rgb_n_depth'.")
    return rgb_avi_files, depth_avi_files

def isogd_get_labels(
        train_val_test: str,
        path_to_labels: str, 
        rgb_or_depth: str
    ) -> Tuple[Dict[str, int], Dict[str, int]]:
    """ Get the labels of the RGB or Depth videos

    Args:
        path_to_labels (str): path to the labels
        rgb_or_depth (str): choose between "rgb", "depth" or "rgb_n_depth"

    Returns:
        Tuple[Dict[str, int], Dict[str, int]]: dictionary of RGB video paths to labels, dictionary of Depth video paths to labels
    """
    #index = path_to_labels.find("IsoGD_phase")
    #path_to_labels = path_to_labels[:index] + "/IsoGD_labels/" + train_val_test + ".txt"
    path_to_labels = path_to_labels + "IsoGD_labels/" + train_val_test + ".txt"
    rgbs_to_labels, depths_to_labels = {}, {}
    with open(path_to_labels, 'r') as labels_file:
        for line in tqdm(labels_file, desc="Get labels"):
            rgb_file_path, depth_file_path, label = line.split(" ")
            rgb_file_path = rgb_file_path.split("/")[-1]
            depth_file_path = depth_file_path.split("/")[-1]
            label = int(label)
            if rgb_or_depth == "rgb":
                if "M" in rgb_file_path and "K" in depth_file_path:
                    rgbs_to_labels[rgb_file_path] = label
                elif "K" in rgb_file_path and "M" in depth_file_path:
                    rgbs_to_labels[depth_file_path] = label
                else:
                    print("Error: RGB and depth file paths do not match.")
            elif rgb_or_depth == "depth":
                if "M" in rgb_file_path and "K" in depth_file_path:
                    depths_to_labels[depth_file_path] = label
                elif "K" in rgb_file_path and "M" in depth_file_path:
                    depths_to_labels[rgb_file_path] = label
                else:
                    print("Error: RGB and depth file paths do not match.")
            elif rgb_or_depth == "rgb_n_depth":
                if "M" in rgb_file_path and "K" in depth_file_path:
                    rgbs_to_labels[rgb_file_path] = label
                    depths_to_labels[depth_file_path] = label
                elif "K" in rgb_file_path and "M" in depth_file_path:
                    rgbs_to_labels[depth_file_path] = label
                    depths_to_labels[rgb_file_path] = label
                else:
                    print("Error: RGB and depth file paths do not match.")
            else:
                print("Error: rgb_or_depth must be 'rgb', 'depth' or 'rgb_n_depth'.")
                                
    return rgbs_to_labels, depths_to_labels

def isogd_get_total_frames(video_input_path) -> int:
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
            #shell=True,  
            stderr=subprocess.STDOUT
        )
        
        total_frames = int(output)
        
    except Exception as e:
        raise ValueError("An exception occurred while loading video: %s", str(e))
    return total_frames

def isogd_get_new_video_frames_indices(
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
    number_of_steps = video_total_frames // number_of_frames
    if video_total_frames < 25:
        print(f"Video has less than 25 frames! It has {video_total_frames} frames")
        small_video_indices = np.arange(0, video_total_frames, 1).tolist()
        diff = 25 - len(small_video_indices)
        for _ in range(diff):
            small_video_indices.append(small_video_indices[-1])
        video_frames_indices.append(small_video_indices)
    elif video_total_frames >= 25:
        video_median = video_total_frames // 2
        half_number_of_frames = (number_of_steps * number_of_frames) // 2
        video_start = video_median - half_number_of_frames
        video_end = video_median + half_number_of_frames
        if number_of_steps == 1:
            video_end = video_median + half_number_of_frames + 1
        for step in range(0, number_of_steps):
            video_frames_indices_step = np.arange(video_start + step, video_end + step, number_of_steps).tolist()
            video_frames_indices.append(video_frames_indices_step)  
    else:
        print("Video has more than 8*25 frames")
        
    return video_frames_indices

def isogd_convert_video(
        train_val_test: str,
        video_input_path: str,
        video_output_path: str,
        number_of_frames: int,
        width: int,
        height: int,
        rgb_or_depth: str,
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
        rgb_or_depth (str): choose between "rgb", "depth" or "rgb_n_depth" videos
        videos_paths_labels_match (Dict[str, int]): a map of video paths to labels
        video_unique_id (int): unique id of the video

    Raises:
        ValueError: error if the video cannot be converted to the new format

    Returns:
        None: -
    """
    # assuming there will be no overlap in the frames the number of steps is equal to the number of frames 
    
    video_label = videos_paths_labels_match[video_input_path.split("/")[-1]]
    
    videos_output_path = video_output_path + rgb_or_depth + "/" + train_val_test + "/class_" +  str(video_label)
    if not os.path.exists(videos_output_path):
        os.makedirs(videos_output_path)
    
    total_video_frames = isogd_get_total_frames(video_input_path=video_input_path)
    
    video_frames_indices = isogd_get_new_video_frames_indices(
        video_total_frames=total_video_frames, 
        number_of_frames=number_of_frames               
    )

    for video_counter in range(0, len(video_frames_indices)):
        rotation_angle = video_counter*30
        video_output_path_i = videos_output_path + "/class_" + str(video_label) + "_uid_" + str(video_unique_id) + "_" + rgb_or_depth + "_" + str(video_counter) + ".avi"
        try:
            frame_indices = video_frames_indices[video_counter]
            frame_indices_str = ')+eq(n\,'.join(map(str, frame_indices))
            filter_expression = f'select=eq(n\,{frame_indices_str}),setpts=PTS-STARTPTS,scale={width}:{height},rotate={rotation_angle}*PI/180'
                        
            ffmpeg_command = [
                'ffmpeg',
                '-i', video_input_path,
                '-vf', filter_expression,  
                '-y',video_output_path_i
            ]
            
            subprocess.call(ffmpeg_command)

        except Exception as e:
            raise ValueError("An exception occurred while processing video: %s" % str(e))
        
    return None

def isogd_convert_video_2(
        train_val_test: str,
        video_input_path: str,
        video_output_path: str,
        number_of_frames: int,
        width: int,
        height: int,
        rgb_or_depth: str,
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
        rgb_or_depth (str): choose between "rgb", "depth" or "rgb_n_depth" videos
        videos_paths_labels_match (Dict[str, int]): a map of video paths to labels
        video_unique_id (int): unique id of the video

    Raises:
        ValueError: error if the video cannot be converted to the new format

    Returns:
        None: -
    """
    global total_videos_dropped  # Declare the variable as global
    
    # assuming there will be no overlap in the frames the number of steps is equal to the number of frames 
    
    video_label = videos_paths_labels_match[video_input_path.split("/")[-1]]
    
    videos_output_path = video_output_path + rgb_or_depth + "/" + train_val_test + "/class_" +  str(video_label - 1)
    if not os.path.exists(videos_output_path):
        os.makedirs(videos_output_path)
    
    total_video_frames = isogd_get_total_frames(video_input_path=video_input_path)
    
    if total_video_frames >= 25:
        video_frames_indices = isogd_get_new_video_frames_indices(
            video_total_frames=total_video_frames, 
            number_of_frames=number_of_frames               
        )
        
        try:
            video_output_path_final = videos_output_path + "/class_" + str(video_label - 1) + "_uid_" + str(video_unique_id) + "_" + rgb_or_depth + ".mp4"
            frame_indices = video_frames_indices[0]
            frame_indices_str = ')+eq(n\,'.join(map(str, frame_indices))
            filter_expression = f'select=eq(n\,{frame_indices_str}),setpts=PTS-STARTPTS,scale={width}:{height}'
                        
            ffmpeg_command = [
                'ffmpeg',
                '-i', video_input_path,
                '-vf', filter_expression,  
                '-y', video_output_path_final
            ]
            
            subprocess.call(ffmpeg_command)

        except Exception as e:
            raise ValueError("An exception occurred while processing video: %s" % str(e))
    else: 
        total_videos_dropped += 1
    
    return None

def isogd_get_videos_labels_match(
        train_val_test: str,
        videos_paths_input: str, 
        videos_paths_output: str,
        number_of_frames: int, 
        width: int,
        height: int,
        rgb_or_depth: str,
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
    for video_path in tqdm(videos_paths_input, desc="Get videos labels match of " + train_val_test + "set"):
        # isogd_convert_video(
        #     train_val_test=train_val_test,
        #     video_input_path=video_path,
        #     video_output_path=videos_paths_output,
        #     number_of_frames=number_of_frames,
        #     width=width,
        #     height=height,
        #     rgb_or_depth=rgb_or_depth,
        #     videos_paths_labels_match=videos_paths_labels_match,
        #     video_unique_id=video_unique_id
        # )
        isogd_convert_video_2(
            train_val_test=train_val_test,
            video_input_path=video_path,
            video_output_path=videos_paths_output,
            number_of_frames=number_of_frames,
            width=width,
            height=height,
            rgb_or_depth=rgb_or_depth,
            videos_paths_labels_match=videos_paths_labels_match,
            video_unique_id=video_unique_id
        )
        video_unique_id += 1
    return None

def isogd_datagenerator(
        train_val_test: str,
        path_to_dataset: str, 
        path_to_new_dataset: str,
        number_of_frames: int, 
        width: int,
        height: int,
        rgb_or_depth: str
    ) -> None :
    """ Generate the IsoGD dataset to have format np.array of videos (frames, channels, height, width) and np.array of labels

    Args:
        train_val_test (str): choose between "train", "valid" or "test" set
        path_to_dataset (str): path to the dataset
        path_to_new_dataset (str): path to the new dataset
        number_of_frames (int): number of frames to keep
        width (int): width of the frames
        height (int): height of the frames
        rgb_or_depth (str): choose between "rgb", "depth" or "rgb_n_depth" videos

    Returns:
        None: -
    """
    rgb_avi_files, depth_avi_files = isogd_get_video_paths(
        train_val_test=train_val_test,
        path_to_videos=path_to_dataset, 
        file_extension=".avi",
        rgb_or_depth=rgb_or_depth
    )
    print("len rgb avi files :",len(rgb_avi_files))
    rgb_videos_paths_to_labels, depth_videos_paths_to_labels = isogd_get_labels(
        train_val_test=train_val_test,
        path_to_labels=path_to_dataset,
        rgb_or_depth=rgb_or_depth
    )
    print("len rgb_videos_paths_to_labels :",len(rgb_videos_paths_to_labels))
    if rgb_or_depth == "rgb":
        isogd_get_videos_labels_match(
            train_val_test=train_val_test,
            videos_paths_input=rgb_avi_files, 
            videos_paths_output=path_to_new_dataset,
            number_of_frames=number_of_frames, 
            width=width,
            height=height,
            rgb_or_depth=rgb_or_depth,
            videos_paths_labels_match=rgb_videos_paths_to_labels
        )
        print("RGB Dataset Created!")
    
    elif rgb_or_depth == "depth":
        isogd_get_videos_labels_match(
            train_val_test=train_val_test,
            videos_paths_input=depth_avi_files, 
            videos_paths_output=path_to_new_dataset,
            number_of_frames=number_of_frames, 
            width=width,
            height=height,
            rgb_or_depth=rgb_or_depth,
            videos_paths_labels_match=depth_videos_paths_to_labels
        )
        print("Depth Dataset Created!")
    
    elif rgb_or_depth == "rgb_n_depth":
        isogd_get_videos_labels_match(
            train_val_test=train_val_test,
            videos_paths_input=rgb_avi_files, 
            videos_paths_output=path_to_new_dataset,
            number_of_frames=number_of_frames, 
            width=width,
            height=height,
            rgb_or_depth="rgb",
            videos_paths_labels_match=rgb_videos_paths_to_labels
        )
        print("RGB Dataset Created!")

        isogd_get_videos_labels_match(
            train_val_test=train_val_test,
            videos_paths_input=depth_avi_files, 
            videos_paths_output=path_to_new_dataset,
            number_of_frames=number_of_frames, 
            width=width,
            height=height,
            rgb_or_depth="depth",
            videos_paths_labels_match=depth_videos_paths_to_labels
        )
        print("Depth Dataset Created!")

    else:
        print("Error: rgb_or_depth must be 'rgb', 'depth' or 'rgb_n_depth'!!")

    return None
    
path_to_videos_in = "/media/user/DATA/NTUA/LESSONS/VScode_base/learned-weight-sharing/datasets/IsoGD_2/"
#path_to_videos_out = "/media/user/My Passport/NTUA/datasets/IsoGD/"
path_to_videos_out = "/media/user/My Passport/NTUA/datasets/IsoGD_mp4/"

isogd_datagenerator(
    train_val_test="train",
    path_to_dataset=path_to_videos_in, 
    path_to_new_dataset=path_to_videos_out,
    number_of_frames=25, 
    width=256,
    height=256,
    rgb_or_depth="rgb"
)

train_videos_dropped = total_videos_dropped

isogd_datagenerator(
    train_val_test="valid",
    path_to_dataset=path_to_videos_in, 
    path_to_new_dataset=path_to_videos_out,
    number_of_frames=25, 
    width=256,
    height=256,
    rgb_or_depth="rgb"
)

valid_videos_dropped = total_videos_dropped - train_videos_dropped

isogd_datagenerator(
    train_val_test="test",
    path_to_dataset=path_to_videos_in, 
    path_to_new_dataset=path_to_videos_out,
    number_of_frames=25, 
    width=256,
    height=256,
    rgb_or_depth="rgb"
)

test_videos_dropped = total_videos_dropped - train_videos_dropped - valid_videos_dropped

print("Total videos dropped :", total_videos_dropped)
print("Train videos dropped :", train_videos_dropped)
print("Valid videos dropped :", valid_videos_dropped)
print("Test videos dropped :", test_videos_dropped)