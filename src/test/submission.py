#!/usr/bin/env python
from pathlib import Path
import argparse
import cv2
import pandas as pd
import progressbar


CSV = Path('../../data/submission_format_zeros.csv')
DATA_ROOT = Path('/media/eze/Datasets/fish/')  # Choose a suitable path where the dataset lives
DATA_TEST = DATA_ROOT / 'test_videos'
classes = ['species_fourspot', 'species_grey sole', 'species_other', 'species_plaice', 'species_summer', 'species_windowpane', 'species_winter']
column_order = ['frame', 'video_id', 'fish_number', 'length', 'species_fourspot', 'species_grey sole', 'species_other', 'species_plaice', 'species_summer', 'species_windowpane', 'species_winter']

## Load submission csv
submission = pd.read_csv(str(CSV))
video_ids = submission.video_id.unique().tolist()

# Comment for full processing
video_ids = video_ids[:5]


def detect_fish(cv2img):
    return 0, 'species_other'


def process_video(video_id):
    result = []
    video_path = str(DATA_TEST / Path(video_id + '.mp4'))
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    total_fish = 0
    while(cap.isOpened()):
        ret, frame = cap.read()

        if not ret:
            break

        length, subspecies = detect_fish(frame)
        if length:
            total_fish += 1

        tmp_res = {
            'frame': frame_count, 
            'video_id': video_id, 
            'fish_number': total_fish, 
            'length': length
        }
        tmp_res.update({key: 0 for key in classes})
        tmp_res[subspecies] = 1

        result.append(tmp_res)
        frame_count += 1

    return result

    

total_results = []
for video_id in video_ids:
    results = process_video(video_id)
    total_results += results
    df = pd.DataFrame.from_records(total_results)
    df[column_order].to_csv('test_submission.csv')
