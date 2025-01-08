import os
import cv2
from tqdm import tqdm

def extract_frames_from_videos(input_path, output_path, output_format="jpg", required_frames=32):
    """
    Converts .avi video files into directories containing extracted frames with a specific naming convention.
    Logs videos that have fewer than the required number of frames.

    Args:
        input_path (str): Path to the input dataset (root directory containing train/test/validation).
        output_path (str): Path to the output dataset (where extracted frames will be saved).
        output_format (str): Image format for saving frames (default: 'jpg').
        required_frames (int): Minimum number of frames a video must have (default: 32).
    """
    videos_with_insufficient_frames = []

    for split in ['train', 'test', 'valid']:
        split_input_path = os.path.join(input_path, split)
        split_output_path = os.path.join(output_path, split)
        
        if not os.path.exists(split_input_path):
            print(f"Skipping {split_input_path} as it does not exist.")
            continue

        for class_folder in os.listdir(split_input_path):
            class_input_path = os.path.join(split_input_path, class_folder)
            class_output_path = os.path.join(split_output_path, class_folder)
            
            if not os.path.isdir(class_input_path):
                continue

            # Ensure the class folder exists in the output path
            os.makedirs(class_output_path, exist_ok=True)

            video_files = [f for f in os.listdir(class_input_path) if f.endswith('.avi')]
            
            # Progress bar for videos in the current class folder
            for video_file in tqdm(video_files, desc=f"Processing {split}/{class_folder}"):
                video_input_path = os.path.join(class_input_path, video_file)
                
                # Extract class and uid from the filename
                video_name = os.path.splitext(video_file)[0]
                class_label = class_folder  # e.g., "class_0"
                uid = video_name.split("_uid_")[-1]  # Extract the X part from "class_0_uid_X"

                # Create an output folder for this video
                video_output_folder = os.path.join(class_output_path, video_name)
                os.makedirs(video_output_folder, exist_ok=True)

                # Open the video file
                cap = cv2.VideoCapture(video_input_path)
                frame_count = 1
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break

                    # Save the frame with the specified naming convention
                    frame_filename = os.path.join(
                        video_output_folder,
                        f"{class_label}_uid_{uid}_frame_{frame_count}.{output_format}"
                    )
                    cv2.imwrite(frame_filename, frame)
                    frame_count += 1

                cap.release()

                # Check if the number of frames is less than the required number
                if frame_count - 1 < required_frames:
                    videos_with_insufficient_frames.append(video_input_path)

    # Log videos with insufficient frames
    if videos_with_insufficient_frames:
        print("\nVideos with fewer than the required number of frames:")
        for video in videos_with_insufficient_frames:
            print(video)
    else:
        print("\nAll videos had the required number of frames.")
        
if __name__ == "__main__":
    input_path = "/gpu-data/NVGesture_ttpre/rgb/"  # Replace with the path to your input dataset
    output_path = "/gpu-data/NVGesture_jpgs/rgb/"  # Replace with the path to your output dataset
    extract_frames_from_videos(input_path, output_path)

    input_path = "/gpu-data/NVGesture_ttpre/depth/"  # Replace with the path to your input dataset
    output_path = "/gpu-data/NVGesture_jpgs/depth/"  # Replace with the path to your output dataset
    extract_frames_from_videos(input_path, output_path)
