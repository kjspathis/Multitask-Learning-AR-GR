import numpy as np
import os
from tqdm import tqdm
from typing import Dict, List, Tuple
from collections import OrderedDict
import subprocess
import sys
import traceback
import re 

upsampling = 0

def get_video_label(video_filename: str) -> int:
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

def get_video_uid(video_filename: str) -> int:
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

def get_video_label_and_uid(filename) -> Tuple[int, int]:
    """ Get the label and uid of the video

    Args:
        filename (str): path to the video

    Returns:
        Tuple[int, int]: label and uid of the video
    """
    label = get_video_label(video_filename=filename)
    uid = get_video_uid(video_filename=filename)
    return label, uid

def get_input_videos_paths(path_to_videos: str) -> Tuple[List[str], List[int]]:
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
    sorted_video_paths = sorted(video_paths, key=lambda filename: get_video_label_and_uid(filename=filename))
    return sorted_video_paths

def get_frame_rate(filename):
    """ Get the frame rate of a video
        https://askubuntu.com/questions/110264/how-to-find-frames-per-second-of-any-video-file

    Args:
        filename (_type_): _description_

    Returns:
        _type_: _description_
    """
    if not os.path.exists(filename):
        sys.stderr.write("ERROR: filename %r was not found!" % (filename,))
        return -1         

    out = subprocess.check_output(["ffprobe", filename, "-v", "0", "-select_streams", "v", "-print_format", "flat", "-show_entries", "stream=r_frame_rate"])

    # Decode the bytes to a string
    out_str = out.decode('utf-8')

    rate = out_str.split('=')[1].strip()[1:-1].split('/')
    if len(rate) == 1:
        return float(rate[0])
    elif len(rate) == 2:
        return float(rate[0]) / float(rate[1])
    else:
        return -1
    
def get_total_frames(video_path) -> int:
    """ Get the total number of frames of a video
        https://stackoverflow.com/questions/2017843/fetch-frame-count-with-ffmpeg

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
            video_path
        ]
        output = subprocess.check_output(
            ffprobe_command,
            stderr=subprocess.STDOUT
        )
        total_frames = int(output)
    except Exception as e:
        raise ValueError(f"An exception occurred while loading video {video_path} : \n{str(e)}")
    return total_frames

###########################################################################################################################################################
###########################################################################################################################################################
###########################################################################################################################################################

def convert_video_OG(
        video_in_path: str,
        video_out_path: str,
        number_of_frames: int
    ) -> None:
    """ Convert the video to videos of number_of_frames frames

    Args:
        video_input_path (str): path to the video
        video_output_path (str): path to the output videos
        number_of_frames (int): number of frames to keep

    Raises:
        ValueError: error if the video cannot be converted to the new format

    Returns:
        None: -
    """
    
    total_video_frames = get_total_frames(video_path=video_in_path)
    print(100*"~")
    print(total_video_frames)
    print(100*"~")
    try:
        if video_in_path.endswith(".avi"):
            if total_video_frames >= number_of_frames:
                print("MPHKA STA OVER OVER OVER OVER OVER 32 FRAMES")
                video_frames_indices_mid = []
                number_of_steps = total_video_frames // number_of_frames                                                    # for example 101 // 25 = 4
                video_median = total_video_frames // 2                                                                      # for example 101 // 2 = 50                                                   
                half_number_of_frames = (number_of_steps * number_of_frames) // 2                                           # for example 101 //
                video_start = video_median - half_number_of_frames
                video_end = video_median + half_number_of_frames
                for step in range(0, number_of_steps):
                    video_frames_indices_step = np.arange(video_start + step, video_end + step, number_of_steps).tolist()
                    video_frames_indices_mid.append(video_frames_indices_step)
                video_frames_indices_median = len(video_frames_indices_mid)//2
                video_frames_indices = video_frames_indices_mid[video_frames_indices_median]
                assert len(video_frames_indices) == number_of_frames, f"Something went wrong! The number of video frames indices is NOT equal to the number of frames for the \n{video_in_path}"
                
                crop_x = (171 - 112) // 2
                crop_y = (128 - 112) // 2
                frame_indices_str = ')+eq(n\,'.join(map(str, video_frames_indices))
                filter_expression = f'select=eq(n\,{frame_indices_str}),setpts=PTS-STARTPTS,scale=171:128,crop=112:112:{crop_x}:{crop_y}'

            else:
                print("MPHKA STA UNDER UNDER UNDER UNDER UNDER 32 FRAMES")
                #filter_expression = f'fps={frame_rate},scale=171:128,crop=112:112:{crop_x}:{crop_y},loop={total_frames}:1,setpts=N/FRAME_RATE/TB'
                #filter_expression = f'fps={frame_rate},loop={loop_count}:1:0,setpts=PTS-STARTPTS,scale=171:128,crop=112:112:{crop_x}:{crop_y}'
                frame_rate = get_frame_rate(filename=video_in_path)
                loop_count = number_of_frames - total_video_frames
                crop_x = (171 - 112) // 2
                crop_y = (128 - 112) // 2
                filter_expression = f'fps={frame_rate},loop={loop_count}:1:0,setpts=PTS-STARTPTS,scale=171:128,crop=112:112:{crop_x}:{crop_y}'
                
                 
            ffmpeg_command = [
                'ffmpeg',
                '-i', video_in_path,
                '-vf', filter_expression,  
                '-sws_flags', 'bilinear',
                '-frames:v', f'{number_of_frames}',
                '-y', video_out_path
            ]
            
            subprocess.call(ffmpeg_command)
            # subprocess.run(ffmpeg_command)
            
    except Exception as e:
        #raise ValueError("An exception occurred while processing video: %s" % str(e))
        # Handle the exception differently
        print(f"An exception occurred while processing video: {str(e)}")
        # Optionally, print the traceback for more details
        traceback.print_exc()
    
    video_output_frames = get_total_frames(video_path=video_out_path)
    assert video_output_frames == number_of_frames, f"Something went wrong! The number of video frames indices {video_output_frames} is NOT equal to the number of frames {number_of_frames} for the \n{video_out_path}"
    
    return None

###########################################################################################################################################################

def convert_video(
        video_in_path: str,
        video_out_path: str,
        number_of_frames: int
    ) -> None:
    """ Convert the video to videos of number_of_frames frames

    Args:
        video_input_path (str): path to the video
        video_output_path (str): path to the output videos
        number_of_frames (int): number of frames to keep

    Raises:
        ValueError: error if the video cannot be converted to the new format

    Returns:
        None: -
    """
    
    global upsampling

    total_video_frames = get_total_frames(video_path=video_in_path)
    print(100*"~")
    print(total_video_frames)
    print(100*"~")
    try:
        if video_in_path.endswith(".avi"):
            if total_video_frames >= number_of_frames:
                print("MPHKA STA OVER OVER OVER OVER OVER 32 FRAMES")
                video_frames_indices_mid = []
                number_of_steps = total_video_frames // number_of_frames                                                    # for example 101 // 25 = 4
                video_median = total_video_frames // 2                                                                      # for example 101 // 2 = 50                                                   
                half_number_of_frames = (number_of_steps * number_of_frames) // 2                                           # for example 101 //
                video_start = video_median - half_number_of_frames
                video_end = video_median + half_number_of_frames
                for step in range(0, number_of_steps):
                    video_frames_indices_step = np.arange(video_start + step, video_end + step, number_of_steps).tolist()
                    video_frames_indices_mid.append(video_frames_indices_step)
                video_frames_indices_median = len(video_frames_indices_mid)//2
                video_frames_indices = video_frames_indices_mid[video_frames_indices_median]
                assert len(video_frames_indices) == number_of_frames, f"Something went wrong! The number of video frames indices is NOT equal to the number of frames for the \n{video_in_path}"
                
                crop_x = (171 - 112) // 2
                crop_y = (128 - 112) // 2
                frame_indices_str = ')+eq(n\,'.join(map(str, video_frames_indices))
                # filter_expression = f'select=eq(n\,{frame_indices_str}),setpts=PTS-STARTPTS,scale=171:128,crop=112:112:{crop_x}:{crop_y}'
                filter_expression = f'select=eq(n\,{frame_indices_str}),setpts=PTS-STARTPTS'

            else:
                print("MPHKA STA UNDER UNDER UNDER UNDER UNDER 32 FRAMES")
                upsampling += 1
                #filter_expression = f'fps={frame_rate},scale=171:128,crop=112:112:{crop_x}:{crop_y},loop={total_frames}:1,setpts=N/FRAME_RATE/TB'
                #filter_expression = f'fps={frame_rate},loop={loop_count}:1:0,setpts=PTS-STARTPTS,scale=171:128,crop=112:112:{crop_x}:{crop_y}'
                frame_rate = get_frame_rate(filename=video_in_path)
                loop_count = number_of_frames - total_video_frames
                crop_x = (171 - 112) // 2
                crop_y = (128 - 112) // 2
                # filter_expression = f'fps={frame_rate},loop={loop_count}:1:0,setpts=PTS-STARTPTS,scale=171:128,crop=112:112:{crop_x}:{crop_y}'
                filter_expression = f'fps={frame_rate},loop={loop_count}:1:0,setpts=PTS-STARTPTS'
                
                 
            # ffmpeg_command = [
            #     'ffmpeg',
            #     '-i', video_in_path,
            #     '-vf', filter_expression,  
            #     '-sws_flags', 'bilinear',
            #     '-frames:v', f'{number_of_frames}',
            #     '-y', video_out_path
            # ]
            
            ffmpeg_command = [
                'ffmpeg',
                '-i', video_in_path,
                '-vf', filter_expression,  
                '-frames:v', f'{number_of_frames}',
                '-y', video_out_path
            ]
            
            subprocess.call(ffmpeg_command)
            # subprocess.run(ffmpeg_command)
            
    except Exception as e:
        #raise ValueError("An exception occurred while processing video: %s" % str(e))
        # Handle the exception differently
        print(f"An exception occurred while processing video: {str(e)}")
        # Optionally, print the traceback for more details
        traceback.print_exc()
    
    video_output_frames = get_total_frames(video_path=video_out_path)
    assert video_output_frames == number_of_frames, f"Something went wrong! The number of video frames indices {video_output_frames} is NOT equal to the number of frames {number_of_frames} for the \n{video_out_path}"
    
    return None

###########################################################################################################################################################
###########################################################################################################################################################
###########################################################################################################################################################

def data_generator(
        train_val_test: str,
        video_input_path: str,
        video_output_path: str,
        num_classes: int, 
        number_of_frames: int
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
    # create class output folders
    for i in range(0,num_classes):
        videos_output_path = video_output_path + train_val_test + "/class_" +  str(i) + "/"
        if not os.path.exists(videos_output_path):
            os.makedirs(videos_output_path)

    input_videos_paths = get_input_videos_paths(video_input_path+train_val_test)

    for input_video_path in tqdm(input_videos_paths, desc="Get videos labels match of " + train_val_test + "set"):
        video_path_helper = input_video_path
        output_video_path = video_path_helper.replace(video_input_path,video_output_path)
        print(150*"=")
        print(150*"=")
        print(f"NEW VIDEO! \nvideo_input: {input_video_path} \nvideo_out: {output_video_path}")
        print(150*"=")
        print(150*"=")
        # convert_video(
        #     video_in_path=input_video_path,
        #     video_out_path=output_video_path,
        #     number_of_frames=number_of_frames
        # )
        convert_video_OG(
            video_in_path=input_video_path,
            video_out_path=output_video_path,
            number_of_frames=number_of_frames
        )
    return None


#####################################################################################################
###                                  For the UCF-101 Dataset                                      ###
#####################################################################################################

# path_to_videos_in = "/media/user/My Passport/NTUA/datasets/UCF101_train_test_sort/"
# # path_to_videos_out = "/media/user/My Passport/NTUA/datasets_2/UCF101_sort_edited/"
# path_to_videos_out = "/media/user/One Touch/konstantinos/UCF101_ttpre_temponly/"

# data_generator(
#     train_val_test="train",
#     video_input_path=path_to_videos_in,
#     video_output_path=path_to_videos_out,
#     num_classes=101, 
#     number_of_frames=32
# )

# data_generator(
#     train_val_test="test",
#     video_input_path=path_to_videos_in,
#     video_output_path=path_to_videos_out,
#     num_classes=101, 
#     number_of_frames=32
# )

#####################################################################################################
###                                    For the IsoGD Dataset                                      ###
#####################################################################################################

# # ###_________________________________________ RGB Data ____________________________________________###
# path_to_videos_in = "/media/user/My Passport/NTUA/datasets_2/IsoGD_sort_rgb_n_depth/"
# # path_to_videos_out = "/media/user/My Passport/NTUA/datasets_2/IsoGD_sort_edited/"
# path_to_videos_out = "/media/user/One Touch/konstantinos/IsoGD_ttpre_temponly/"

# data_generator(
#     train_val_test="rgb/train",
#     video_input_path=path_to_videos_in,
#     video_output_path=path_to_videos_out,
#     num_classes=249, 
#     number_of_frames=32
# )

# data_generator(
#     train_val_test="rgb/valid",
#     video_input_path=path_to_videos_in,
#     video_output_path=path_to_videos_out,
#     num_classes=249, 
#     number_of_frames=32
# )

# data_generator(
#     train_val_test="rgb/test",
#     video_input_path=path_to_videos_in,
#     video_output_path=path_to_videos_out,
#     num_classes=249, 
#     number_of_frames=32
# )

# # ###________________________________________ Depth Data ___________________________________________###
# path_to_videos_in = "/media/user/My Passport/NTUA/datasets_2/IsoGD_sort_rgb_n_depth/"
# # path_to_videos_out = "/media/user/My Passport/NTUA/datasets_2/IsoGD_sort_edited/"
# path_to_videos_out = "/media/user/One Touch/konstantinos/IsoGD_ttpre_temponly/"

# data_generator(
#     train_val_test="depth/train",
#     video_input_path=path_to_videos_in,
#     video_output_path=path_to_videos_out,
#     num_classes=249, 
#     number_of_frames=32
# )

# data_generator(
#     train_val_test="depth/valid",
#     video_input_path=path_to_videos_in,
#     video_output_path=path_to_videos_out,
#     num_classes=249, 
#     number_of_frames=32
# )

# data_generator(
#     train_val_test="depth/test",
#     video_input_path=path_to_videos_in,
#     video_output_path=path_to_videos_out,
#     num_classes=249, 
#     number_of_frames=32
# )

#####################################################################################################
###                               For the NTURGBD 120 Dataset                                     ###
#####################################################################################################

# path_to_videos_in = "/media/user/One Touch/konstantinos/NTURGBD_sorted/"
# path_to_videos_out = "/media/user/One Touch/konstantinos/NTURGBD_ttpre_temponly/"

# data_generator(
#     train_val_test="train",
#     video_input_path=path_to_videos_in,
#     video_output_path=path_to_videos_out,
#     num_classes=120, 
#     number_of_frames=32
# )

# data_generator(
#     train_val_test="test",
#     video_input_path=path_to_videos_in,
#     video_output_path=path_to_videos_out,
#     num_classes=120, 
#     number_of_frames=32
# )

#######################################################################################################
###                               For the NVGesture 120 Dataset                                     ###
#######################################################################################################

# ###_________________________________________ RGB Data ____________________________________________###
path_to_videos_in = "/media/user/One Touch/konstantinos/NVGesture_sort_rgb_n_depth/"
path_to_videos_out = "/media/user/One Touch/konstantinos/NVGesture_ttpre/"

data_generator(
    train_val_test="rgb/train",
    video_input_path=path_to_videos_in,
    video_output_path=path_to_videos_out,
    num_classes=25, 
    number_of_frames=32
)

data_generator(
    train_val_test="rgb/test",
    video_input_path=path_to_videos_in,
    video_output_path=path_to_videos_out,
    num_classes=25, 
    number_of_frames=32
)

# ###________________________________________ Depth Data ___________________________________________###
path_to_videos_in = "/media/user/One Touch/konstantinos/NVGesture_sort_rgb_n_depth/"
path_to_videos_out = "/media/user/One Touch/konstantinos/NVGesture_ttpre/"

data_generator(
    train_val_test="depth/train",
    video_input_path=path_to_videos_in,
    video_output_path=path_to_videos_out,
    num_classes=25, 
    number_of_frames=32
)

data_generator(
    train_val_test="depth/test",
    video_input_path=path_to_videos_in,
    video_output_path=path_to_videos_out,
    num_classes=25, 
    number_of_frames=32
)

print("Number of videos with under 32 frames :",upsampling)
