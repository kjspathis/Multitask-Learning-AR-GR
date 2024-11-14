import numpy as np
import os
from tqdm import tqdm
from typing import List, Tuple, Dict
import subprocess

total_videos_dropped = 0

def ucf101_get_video_paths_n_labels(
        train_valid_test: str,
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

    # read the labels file
    with open(path_to_labels+train_valid_test+"_labels.txt", "r") as labels_file:
        lines = labels_file.readlines()
        video_names = [line.split(" ")[0].split("/")[1] for line in lines]
        video_labels_mid = [int(line.split(" ")[1].strip()) for line in lines]
    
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
        #ffprobe -v error -select_streams v:0 -show_entries stream=nb_frames -of default=nokey=1:noprint_wrappers=1 your_video.mp4
        #print(video_input_path)
        # ffprobe_command = [
        #     'ffprobe',
        #     '-v', 'error',
        #     '-select_streams', 'v:0',
        #     '-show_entries', 'stream=nb_frames',
        #     '-of', 'default=nokey=1:noprint_wrappers=1',
        #     video_input_path
        # ]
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

def ucf101_convert_video_avi_to_mp4(train_val_test: str,
        video_input_path: str,
        video_output_path: str,
        number_of_frames: int,
        width: int,
        height: int,
        videos_paths_labels_match: Dict[str, int],
        video_unique_id: int
    ) -> None:
    #global total_videos_dropped  # Declare the variable as global
    
    # assuming there will be no overlap in the frames the number of steps is equal to the number of frames 
    
    video_label = videos_paths_labels_match[video_input_path]
    
    videos_output_path = video_output_path + train_val_test + "/class_" +  str(video_label-1)
    if not os.path.exists(videos_output_path):
        os.makedirs(videos_output_path)
    
    try:
        if video_input_path.endswith(".avi"):
            video_output_path_final = videos_output_path + "/class_" + str(video_label-1) + "_uid_" + str(video_unique_id) + ".mp4"
            ffmpeg_command = [
                'ffmpeg',
                '-i', video_input_path,
                '-c:v', 'copy',  # Specify the video codec for MP4
                '-c:a', 'copy', # Specify the audio codec for MP4
                '-y', video_output_path_final
            ]
            
            subprocess.call(ffmpeg_command)

    except Exception as e:
        raise ValueError("An exception occurred while processing video: %s" % str(e))
    
    return None

def ucf101_convert_video(
        train_val_test: str,
        video_input_path: str,
        video_output_path: str,
        number_of_frames: int,
        width: int,
        height: int,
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
    
    videos_output_path = video_output_path + train_val_test + "/class_" +  str(video_label-1)
    if not os.path.exists(videos_output_path):
        os.makedirs(videos_output_path)
    
    total_video_frames = ucf101_get_total_frames(video_input_path=video_input_path)
    
    if total_video_frames >= 25:
        video_frames_indices = ucf101_get_new_video_frames_indices(
            video_total_frames=total_video_frames, 
            number_of_frames=number_of_frames               
        )
        video_frames_indices_median = len(video_frames_indices)//2
        
        try:
            if video_input_path.endswith(".avi"):
                video_output_path_final = videos_output_path + "/class_" + str(video_label-1) + "_uid_" + str(video_unique_id) + ".mp4"
                frame_indices = video_frames_indices[video_frames_indices_median]
                frame_indices_str = ')+eq(n\,'.join(map(str, frame_indices))
                filter_expression = f'select=eq(n\,{frame_indices_str}),setpts=PTS-STARTPTS,scale={width}:{height}'
                            
                ffmpeg_command = [
                    'ffmpeg',
                    '-i', video_input_path,
                    '-c:v', 'copy',  # Specify the video codec for MP4
                    '-c:a', 'copy', # Specify the audio codec for MP4
                    '-vf', filter_expression,  
                    '-y', video_output_path_final
                ]
                
                subprocess.call(ffmpeg_command)

        except Exception as e:
            raise ValueError("An exception occurred while processing video: %s" % str(e))
    else: 
        total_videos_dropped += 1
    
    return None

def ucf101_convert_video_2(
        video_input_path: str,
        video_output_path: str,
        number_of_frames: int,
        width: int,
        height: int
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
    
    dir_name = video_input_path.split("/")[-2]
    path_to_dir = video_output_path + dir_name + "/"
    if not os.path.exists(path_to_dir):
        os.makedirs(path_to_dir)

    video_filename = video_input_path.split("/")[-1]
    video_output_path_final = path_to_dir + video_filename
    
    total_video_frames = ucf101_get_total_frames(video_input_path=video_input_path)
    
    if total_video_frames >= 25:
        video_frames_indices = ucf101_get_new_video_frames_indices(
            video_total_frames=total_video_frames, 
            number_of_frames=number_of_frames               
        )
        video_frames_indices_median = len(video_frames_indices)//2
        try:
            frame_indices = video_frames_indices[video_frames_indices_median]
            frame_indices_str = ')+eq(n\,'.join(map(str, frame_indices))
            #filter_expression = f'select=eq(n\,{frame_indices_str}),setpts=PTS-STARTPTS,scale={width}:{height}'
            filter_expression = f'scale={width}:{height}'
                        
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

def ucf101_get_videos_labels_match(
        train_val_test: str,
        videos_paths_input: str, 
        videos_paths_output: str,
        number_of_frames: int, 
        width: int,
        height: int,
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
        # ucf101_convert_video_avi_to_mp4(
        #     train_val_test=train_val_test,
        #     video_input_path=video_path,
        #     video_output_path=videos_paths_output,
        #     number_of_frames=number_of_frames,
        #     width=width,
        #     height=height,
        #     videos_paths_labels_match=videos_paths_labels_match,
        #     video_unique_id=video_unique_id
        # )
        # ucf101_convert_video(
        #     train_val_test=train_val_test,
        #     video_input_path=video_path,
        #     video_output_path=videos_paths_output,
        #     number_of_frames=number_of_frames,
        #     width=width,
        #     height=height,
        #     videos_paths_labels_match=videos_paths_labels_match,
        #     video_unique_id=video_unique_id
        # )
        #print(video_path)
        ucf101_convert_video_2(
            video_input_path=video_path,
            video_output_path=videos_paths_output,
            number_of_frames=number_of_frames,
            width=width,
            height=height
        )
        video_unique_id += 1
    return None

def ucf101_datagenerator(
        train_val_test: str,
        path_to_dataset: str, 
        path_to_new_dataset: str,
        number_of_frames: int, 
        width: int,
        height: int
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
        train_valid_test=train_val_test,
        path_to_videos=path_to_videos, 
        path_to_labels=path_to_labels,
        file_extension=".avi"
    )

    video_filepaths_to_labels = dict(zip(video_filepaths, video_labels))

    ucf101_get_videos_labels_match(
        train_val_test=train_val_test,
        videos_paths_input=video_filepaths, 
        videos_paths_output=path_to_new_dataset,
        number_of_frames=number_of_frames, 
        width=width,
        height=height,
        videos_paths_labels_match=video_filepaths_to_labels
    )

    print(f"UCF101 {train_val_test} dataset created successfully!")
    
    return None

def get_filepaths_only(path_to_videos: str, file_extension: str):
    video_filepaths = []
    for root, _, files_or_folders in os.walk(path_to_videos):
        for file_or_folder in files_or_folders:
            if file_or_folder.endswith(file_extension) :
                video_filepath = os.path.join(root, file_or_folder)
                video_filepaths.append(video_filepath)
    return video_filepaths

def ucf101_datagenerator_2(
        train_val_test: str,
        path_to_dataset: str, 
        path_to_new_dataset: str,
        number_of_frames: int, 
        width: int,
        height: int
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
    
    video_set = path_to_dataset + train_val_test + "/"
    path_to_new_dataset_set = path_to_new_dataset + train_val_test + "/"

    video_filepaths = get_filepaths_only(path_to_videos=video_set, file_extension=".mp4")

    ucf101_get_videos_labels_match(
        train_val_test=train_val_test,
        videos_paths_input=video_filepaths, 
        videos_paths_output=path_to_new_dataset_set,
        number_of_frames=number_of_frames, 
        width=width,
        height=height,
        videos_paths_labels_match="dict(zip(video_filepaths, video_labels))"
    )

    print(f"UCF101 {train_val_test} dataset created successfully!")
    
    return None

######################################################################################################################

# path_to_videos_in = "/media/user/DATA/NTUA/LESSONS/VScode_base/learned-weight-sharing/datasets/UCF101/"
# path_to_videos_out = "/media/user/My Passport/NTUA/datasets/UCF101_2/"

# path_to_videos = path_to_videos_in + "root/"
# path_to_labels = path_to_videos_in + "train_test_list/"
# video_filepaths, video_labels = ucf101_get_video_paths_n_labels(
#     train_valid_test="train",
#     path_to_videos=path_to_videos, 
#     path_to_labels=path_to_labels,
#     file_extension=".avi"
# )
# print(len(video_filepaths))
# print(video_filepaths[0].split("/")[-1])
# print(video_filepaths[0].split("/")[-2])

######################################################################################################################

#path_to_videos_in = "/media/user/DATA/NTUA/LESSONS/VScode_base/learned-weight-sharing/datasets/UCF101/"
path_to_videos_in = "/media/user/My Passport/NTUA/datasets/UCF101_mp4/"
path_to_videos_out = "/media/user/My Passport/NTUA/datasets/UCF101_mp4_25f/"

ucf101_datagenerator_2(
    train_val_test="train",
    path_to_dataset=path_to_videos_in, 
    path_to_new_dataset=path_to_videos_out,
    number_of_frames=25, 
    width=256,
    height=256
)

train_videos_dropped = total_videos_dropped

ucf101_datagenerator_2(
    train_val_test="valid",
    path_to_dataset=path_to_videos_in, 
    path_to_new_dataset=path_to_videos_out,
    number_of_frames=25, 
    width=256,
    height=256
)

valid_videos_dropped = total_videos_dropped - train_videos_dropped

ucf101_datagenerator_2(
    train_val_test="test",
    path_to_dataset=path_to_videos_in, 
    path_to_new_dataset=path_to_videos_out,
    number_of_frames=25, 
    width=256,
    height=256
)

test_videos_dropped = total_videos_dropped - train_videos_dropped - valid_videos_dropped

print("Total videos dropped :", total_videos_dropped)
print("Train videos dropped :", train_videos_dropped)
print("Valid videos dropped :", valid_videos_dropped)
print("Test videos dropped :", test_videos_dropped)

###################################################################################################
#_______________ Split the labels to test(1-4) valid(5-10) train(11-25) _______________# begining #
###################################################################################################

# path_to_ucf_labels = "/media/user/DATA/NTUA/LESSONS/VScode_base/learned-weight-sharing/datasets/UCF101/train_test_list/all_labels.txt"
# path_to_ucf_labels2 = "/media/user/DATA/NTUA/LESSONS/VScode_base/learned-weight-sharing/datasets/UCF101/train_test_list/"

# test_gs = ['g01', 'g02', 'g03', 'g04']
# valid_gs = ['g05', 'g06', 'g07', 'g08', 'g09', 'g10']
# train_gs = ['g11', 'g12', 'g13', 'g14', 'g15', 'g16', 'g17', 'g18', 'g19', 'g20', 'g21', 'g22', 'g23', 'g24', 'g25']
# train_lines, valid_lines, test_lines = [], [], []
# with open(path_to_ucf_labels, "r") as labels_file:
#     lines = labels_file.readlines()
#     for line in lines:
#         for test_g in test_gs:
#             if test_g in line:
#                 test_lines.append(line)
#         for valid_g in valid_gs:
#             if valid_g in line:
#                 valid_lines.append(line)
#         for train_g in train_gs:
#             if train_g in line:
#                 train_lines.append(line)

# train_lines = sorted(train_lines)
# valid_lines = sorted(valid_lines)
# test_lines = sorted(test_lines)

# # Write the sorted lines to an output file
# output_train_file_name = path_to_ucf_labels2+"train_labels.txt"
# with open(output_train_file_name, "w") as output_train_file:
#     output_train_file.writelines(train_lines)

# output_valid_file_name = path_to_ucf_labels2+"valid_labels.txt"
# with open(output_valid_file_name, "w") as output_valid_file:
#     output_valid_file.writelines(valid_lines)

# output_test_file_name = path_to_ucf_labels2+"test_labels.txt"
# with open(output_test_file_name, "w") as output_test_file:
#     output_test_file.writelines(test_lines)

#################################################################################################
#_______________ Split the labels to test(1-4) valid(5-10) train(11-25) _______________# ending #
#################################################################################################

###################################################################################
#_______________ Find the common lines between to files _______________# begining #
###################################################################################


# # Function to read a file and return a set of its lines
# def read_lines_as_set(filename):
#     with open(filename, "r") as file:
#         return set(file.readlines())

# # File paths
# path_to_ucf_labels = "/media/user/DATA/NTUA/LESSONS/VScode_base/learned-weight-sharing/datasets/UCF101/train_test_list/"

# train_files = ["trainlist01.txt", "trainlist02.txt", "trainlist03.txt"]
# test_files = ["testlist01.txt", "testlist02.txt", "testlist03.txt"]

# # Read lines from both files into sets
# lines_set1 = read_lines_as_set(path_to_ucf_labels+"test_labels.txt")
# lines_set2 = read_lines_as_set(path_to_ucf_labels+"valid_labels.txt")

# # Find common lines by taking the intersection of the sets
# common_lines = lines_set1.intersection(lines_set2)

# # Count the number of common lines
# num_common_lines = len(common_lines)

# print(f"Number of common lines between valid_labels.txt and test_labels.txt: {num_common_lines}")


#################################################################################
#_______________ Find the common lines between to files _______________# ending #
#################################################################################


################################################################################################
#_______________ Concatenate and sort the lines of the UCF101 labels _______________# begining #
################################################################################################

# # List of input file names
# path_to_ucf_labels = "/media/user/DATA/NTUA/LESSONS/VScode_base/learned-weight-sharing/datasets/UCF101/train_test_list/"

# train_files = ["trainlist01.txt", "trainlist02.txt", "trainlist03.txt"]

# # Read and concatenate the contents of input files
# train_concatenated_lines =  set() 
# for train_file_name in train_files:
#     with open(path_to_ucf_labels+train_file_name, "r") as train_file:
#         for line in train_file:
#             train_concatenated_lines.add(line)

# # Sort the concatenated lines alphabetically
# train_concatenated_lines_sorted = sorted(train_concatenated_lines)

# # Write the sorted lines to an output file
# output_train_file_name = path_to_ucf_labels+"all_labels.txt"
# with open(output_train_file_name, "w") as output_train_file:
#     output_train_file.writelines(train_concatenated_lines_sorted)

# print(f"Concatenated and sorted lines written to {output_train_file_name}")

# test_files = ["testlist02.txt", "testlist03.txt"]

# # Read and concatenate the contents of input files
# test_concatenated_lines = set()
# for test_file_name in test_files:
#     with open(path_to_ucf_labels+test_file_name, "r") as test_file:
#         for line in test_file:
#             test_concatenated_lines.add(line)

# # Sort the concatenated lines alphabetically
# test_concatenated_lines_sorted = sorted(test_concatenated_lines)

# # Write the sorted lines to an output file
# output_test_file_name = path_to_ucf_labels+"valid_labels.txt"
# with open(output_test_file_name, "w") as output_test_file:
#     output_test_file.writelines(test_concatenated_lines_sorted)

# print(f"Concatenated and sorted lines written to {output_test_file_name}")

##############################################################################################
#_______________ Concatenate and sort the lines of the UCF101 labels _______________# ending #
##############################################################################################

