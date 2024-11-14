import subprocess

import numpy as np
from pathlib import Path
import os
from tqdm import tqdm

def video_process(video_file_path, dst_dir_path, ext, fps=-1, size=256):
    if ext != video_file_path.suffix:
        return

    ffprobe_cmd = ('ffprobe -v error -select_streams v:0 '
                   '-of default=noprint_wrappers=1:nokey=1 -show_entries '
                   'stream=width,height,avg_frame_rate,duration').split()
    ffprobe_cmd.append(str(video_file_path))

    p = subprocess.run(ffprobe_cmd, capture_output=True)
    res = p.stdout.decode('utf-8').splitlines()
    if len(res) < 4:
        return

    frame_rate = [float(r) for r in res[2].split('/')]
    frame_rate = frame_rate[0] / frame_rate[1]
    duration = float(res[3])
    n_frames = int(frame_rate * duration)

    # name = video_file_path.stem
    # dst_dir_path = dst_root_path / name
    # dst_dir_path.mkdir(exist_ok=True)
    # check if directory exists and if not create it
    dir_path_tobe_created = dst_dir_path.parent
    if not os.path.exists(dir_path_tobe_created):
        os.makedirs(dir_path_tobe_created)

    if not os.path.exists(dst_dir_path):
        os.makedirs(dst_dir_path)
    
    n_exist_frames = len([
        x for x in dst_dir_path.iterdir()
        if x.suffix == '.jpg' and x.name[0] != '.'
    ])

    if n_exist_frames >= n_frames:
        return

    width = int(res[0])
    height = int(res[1])

    # if width > height:
    #     vf_param = 'scale=-1:{}'.format(size)
    # else:
    #     vf_param = 'scale={}:-1'.format(size)
    vf_param = f'scale={size}:{size}'

    if fps > 0:
        vf_param += ',minterpolate={}'.format(fps)

    ffmpeg_cmd = ['ffmpeg', '-i', str(video_file_path), '-vf', vf_param]
    ffmpeg_cmd += ['-threads', '1', '{}/image_%05d.jpg'.format(dst_dir_path)]
    print(ffmpeg_cmd)
    subprocess.run(ffmpeg_cmd)
    print('\n')


def convert_all_videos_to_hdf5_files(path_to_videos_in, path_to_videos_out, ext=".avi"):
    
    path_to_videos_in_train = path_to_videos_in + "train/"
    path_to_videos_out_train = path_to_videos_out + "train/"
    train_videos_paths_in, train_videos_paths_out = [], []
    for root, _, files_or_folders in os.walk(path_to_videos_in_train):
        for file_or_folder in files_or_folders:
            if "class_" in file_or_folder and file_or_folder.endswith(ext):
                train_videos_paths_i = os.path.join(root, file_or_folder)
                train_videos_paths_in.append(Path(train_videos_paths_i))
                
                class_dir = root.split("/")[-1]
                video_class_n_name = class_dir + "/" + file_or_folder
                train_videos_paths_o = os.path.join(path_to_videos_out_train, video_class_n_name)
                train_videos_paths_out.append(Path(train_videos_paths_o))

    for train_counter in tqdm(range(len(train_videos_paths_in)), desc="Converting train videos to jpgs files"):
        video_process(video_file_path=train_videos_paths_in[train_counter], dst_dir_path=train_videos_paths_out[train_counter], ext=ext)
    
    path_to_videos_in_test = path_to_videos_in + "test/"
    path_to_videos_out_test = path_to_videos_out + "test/"
    test_videos_paths_in, test_videos_paths_out = [], []
    for root, _, files_or_folders in os.walk(path_to_videos_in_test):
        for file_or_folder in files_or_folders:
            if "class_" in file_or_folder and file_or_folder.endswith(ext):
                test_videos_paths_i = os.path.join(root, file_or_folder)
                test_videos_paths_in.append(Path(test_videos_paths_i))
                
                class_dir = root.split("/")[-1]
                video_class_n_name = class_dir + "/" + file_or_folder
                test_videos_paths_o = os.path.join(path_to_videos_out_test, video_class_n_name)
                test_videos_paths_out.append(Path(test_videos_paths_o))
    
    for test_counter in tqdm(range(len(test_videos_paths_in)), desc="Converting test videos to jpgs files"):
        video_process(video_file_path=test_videos_paths_in[test_counter], dst_dir_path=test_videos_paths_out[test_counter], ext=ext)
        
    return None

path_to_videos_in = "/media/user/My Passport/NTUA/datasets/UCF101_train_test_sort/"
path_to_videos_out= "/media/user/My Passport/NTUA/datasets/UCF101_jpgs/"
convert_all_videos_to_hdf5_files(path_to_videos_in=path_to_videos_in, path_to_videos_out=path_to_videos_out)