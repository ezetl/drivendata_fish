#!/usr/bin/env python
from pathlib import Path
import argparse
import cv2
import numpy as np
import pandas as pd
import pickle
import progressbar
import keras_frcnn.resnet as nn
from keras_frcnn import config
from keras import backend as K
from keras.layers import Input
from keras.models import Model
from keras_frcnn import roi_helpers



CSV = Path('../../data/submission_format_zeros.csv')
DATA_ROOT = Path('/media/eze/Datasets/fish/')  # Choose a suitable path where the dataset lives
DATA_TEST = DATA_ROOT / 'test_videos'
classes = ['species_fourspot', 'species_grey sole', 'species_other', 'species_plaice', 'species_summer', 'species_windowpane', 'species_winter']
column_order = ['frame', 'video_id', 'fish_number', 'length', 'species_fourspot', 'species_grey sole', 'species_other', 'species_plaice', 'species_summer', 'species_windowpane', 'species_winter']
map_frcnn = {0: 'species_grey_sole', 1: 'species_other', 2: 'species_windowpane', 3: 'species_plaice', 4: 'species_winter', 5: 'species_summer', 6: 'species_fourspot', 7: 'bg'}




## Prepare CNN
config_output_filename = 'config.pickle'
with open(config_output_filename, 'rb') as f_in:
    C = pickle.load(f_in)
# turn off any data augmentation at test time
C.use_horizontal_flips = False
C.use_vertical_flips = False
C.rot_90 = False


def format_img_size(img, C):
    """ formats the image size based on config """
    img_min_side = float(C.im_size)
    (height,width,_) = img.shape
        
    if width <= height:
        ratio = img_min_side/width
        new_height = int(ratio * height)
        new_width = int(img_min_side)
    else:
        ratio = img_min_side/height
        new_width = int(ratio * width)
        new_height = int(img_min_side)
    img = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
    return img, ratio    

def format_img_channels(img, C):
    """ formats the image channels based on config """
    img = img[:, :, (2, 1, 0)]
    img = img.astype(np.float32)
    img[:, :, 0] -= C.img_channel_mean[0]
    img[:, :, 1] -= C.img_channel_mean[1]
    img[:, :, 2] -= C.img_channel_mean[2]
    img /= C.img_scaling_factor
    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, axis=0)
    return img

def format_img(img, C):
    """ formats an image for model prediction based on config """
    img, ratio = format_img_size(img, C)
    img = format_img_channels(img, C)
    return img, ratio

# Method to transform the coordinates of the bounding box to its original size
def get_real_coordinates(ratio, x1, y1, x2, y2):

    real_x1 = int(round(x1 // ratio))
    real_y1 = int(round(y1 // ratio))
    real_x2 = int(round(x2 // ratio))
    real_y2 = int(round(y2 // ratio))

    return (real_x1, real_y1, real_x2 ,real_y2)


class_mapping = C.class_mapping
if 'bg' not in class_mapping:
    class_mapping['bg'] = len(class_mapping)

class_mapping = {v: k for k, v in class_mapping.items()}
print(class_mapping)
class_to_color = {class_mapping[v]: np.random.randint(0, 255, 3) for v in class_mapping}
num_rois = 32
C.num_rois = int(num_rois)

if C.network == 'resnet50':
    num_features = 1024
elif C.network == 'vgg':
    num_features = 512

if K.image_dim_ordering() == 'th':
    input_shape_img = (3, None, None)
    input_shape_features = (num_features, None, None)
else:
    input_shape_img = (None, None, 3)
    input_shape_features = (None, None, num_features)

img_input = Input(shape=input_shape_img)
roi_input = Input(shape=(C.num_rois, 4))
feature_map_input = Input(shape=input_shape_features)

# define the base network (resnet here, can be VGG, Inception, etc)
shared_layers = nn.nn_base(img_input, trainable=True)

# define the RPN, built on the base layers
num_anchors = len(C.anchor_box_scales) * len(C.anchor_box_ratios)
rpn_layers = nn.rpn(shared_layers, num_anchors)

classifier = nn.classifier(feature_map_input, roi_input, C.num_rois, nb_classes=len(class_mapping), trainable=True)

model_rpn = Model(img_input, rpn_layers)
model_classifier_only = Model([feature_map_input, roi_input], classifier)

model_classifier = Model([feature_map_input, roi_input], classifier)

print('Loading weights from {}'.format(C.model_path))
model_rpn.load_weights(C.model_path, by_name=True)
model_classifier.load_weights(C.model_path, by_name=True)

model_rpn.compile(optimizer='sgd', loss='mse')
model_classifier.compile(optimizer='sgd', loss='mse')
bbox_threshold = 0.8



def detect_fish(img):
    X, ratio = format_img(img, C)
    if K.image_dim_ordering() == 'tf':
        X = np.transpose(X, (0, 2, 3, 1))
    
    # get the feature maps and output from the RPN
    [Y1, Y2, F] = model_rpn.predict(X)
    R = roi_helpers.rpn_to_roi(Y1, Y2, C, K.image_dim_ordering(), overlap_thresh=0.7)
    
    # convert from (x1,y1,x2,y2) to (x,y,w,h)
    R[:, 2] -= R[:, 0]
    R[:, 3] -= R[:, 1]
    
    # apply the spatial pyramid pooling to the proposed regions
    bboxes = {}
    probs = {}
    for jk in range(R.shape[0]//C.num_rois + 1):
        ROIs = np.expand_dims(R[C.num_rois*jk:C.num_rois*(jk+1), :], axis=0)
        if ROIs.shape[1] == 0:
            break

        if jk == R.shape[0]//C.num_rois:
            #pad R
            curr_shape = ROIs.shape
            target_shape = (curr_shape[0],C.num_rois,curr_shape[2])
            ROIs_padded = np.zeros(target_shape).astype(ROIs.dtype)
            ROIs_padded[:, :curr_shape[1], :] = ROIs
            ROIs_padded[0, curr_shape[1]:, :] = ROIs[0, 0, :]
            ROIs = ROIs_padded

        [P_cls, P_regr] = model_classifier_only.predict([F, ROIs])

        for ii in range(P_cls.shape[1]):

            if np.max(P_cls[0, ii, :]) < bbox_threshold or np.argmax(P_cls[0, ii, :]) == (P_cls.shape[2] - 1):
                continue

            cls_name = class_mapping[np.argmax(P_cls[0, ii, :])]

            if cls_name not in bboxes:
                bboxes[cls_name] = []
                probs[cls_name] = []

            (x, y, w, h) = ROIs[0, ii, :]

            cls_num = np.argmax(P_cls[0, ii, :])
            try:
                (tx, ty, tw, th) = P_regr[0, ii, 4*cls_num:4*(cls_num+1)]
                tx /= C.classifier_regr_std[0]
                ty /= C.classifier_regr_std[1]
                tw /= C.classifier_regr_std[2]
                th /= C.classifier_regr_std[3]
                x, y, w, h = roi_helpers.apply_regr(x, y, w, h, tx, ty, tw, th)
            except:
                pass
            bboxes[cls_name].append([C.rpn_stride*x, C.rpn_stride*y, C.rpn_stride*(x+w), C.rpn_stride*(y+h)])
            probs[cls_name].append(np.max(P_cls[0, ii, :]))

    all_dets = []
    all_dets2 = []

    for key in bboxes:
        bbox = np.array(bboxes[key])

        new_boxes, new_probs = roi_helpers.non_max_suppression_fast(bbox, np.array(probs[key]), overlap_thresh=0.5)
        for jk in range(new_boxes.shape[0]):
            (x1, y1, x2, y2) = new_boxes[jk,:]

            (real_x1, real_y1, real_x2, real_y2) = get_real_coordinates(ratio, x1, y1, x2, y2)

            #cv2.rectangle(img,(real_x1, real_y1), (real_x2, real_y2), (int(class_to_color[key][0]), int(class_to_color[key][1]), int(class_to_color[key][2])),2)

            #textLabel = '{}: {}'.format(key,int(100*new_probs[jk]))
            all_dets.append((key, 100*new_probs[jk]))
            all_dets2.append((key, 100*new_probs[jk], real_x1, real_y1, real_x2, real_y2))

            #(retval,baseLine) = cv2.getTextSize(textLabel,cv2.FONT_HERSHEY_COMPLEX,1,1)
            #textOrg = (real_x1, real_y1-0)

            #cv2.rectangle(img, (textOrg[0] - 5, textOrg[1]+baseLine - 5), (textOrg[0]+retval[0] + 5, textOrg[1]-retval[1] - 5), (0, 0, 0), 2)
            #cv2.rectangle(img, (textOrg[0] - 5,textOrg[1]+baseLine - 5), (textOrg[0]+retval[0] + 5, textOrg[1]-retval[1] - 5), (255, 255, 255), -1)
            #cv2.putText(img, textLabel, textOrg, cv2.FONT_HERSHEY_DUPLEX, 1, (0, 0, 0), 1)

    definitive = max(all_dets2, key=lambda item:item[1]) if all_dets2 else None
    #cv2.imshow('img', img)
    #cv2.waitKey(0)

    ## Get lenght of fish
    if definitive:
        key, prob, real_x1, real_y1, real_x2, real_y2 = definitive
        length = max(real_x2 - real_x1, real_y2 - real_y1)
        return length, key.replace('grey_sole', 'grey sole') 
    else:
        return None, None


def process_video(video_id, snapshot_submission):
    result = []
    video_path = str(DATA_TEST / Path(video_id + '.mp4'))
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    total_fish = 0
    frames_empty = 0
    while(cap.isOpened()):
        ret, frame = cap.read()

        if not ret:
            break
        query = snapshot_submission[(snapshot_submission['video_id'] == video_id) & (snapshot_submission['frame'] == frame_count)]
        if not query.empty:
            length = query.get_value(query.index[0], 'length')
            class_index = 0
            subspecies = None
            for subsp in classes:
                classvalue = int(query.get_value(query.index[0], subsp))
                if classvalue:
                    subspecies = classes[class_index].replace(' ', '_') 
                    break
                class_index += 1

            total_fish = query.get_value(query.index[0], 'fish_number')
        else:
            length, subspecies = detect_fish(frame)
            if length:
                if frames_empty > 6:
                    total_fish += 1
                frames_empty = 0
            else:
                frames_empty += 1

        tmp_res = {
            'frame': frame_count, 
            'video_id': video_id, 
            'fish_number': total_fish, 
            'length': length
        }
        tmp_res.update({key: 0.0 for key in classes})
        if subspecies:
            tmp_res[subspecies] = 1.0

        result.append(tmp_res)
        frame_count += 1

    return result






## Load submission csv
submission = pd.read_csv(str(CSV))
snapshot_submission = pd.read_csv('test_submission.csv') 
video_ids = submission.video_id.unique().tolist()

# Comment for full processing
#video_ids = video_ids[:5]

total_results = []
bar = progressbar.ProgressBar()
for video_id in bar(video_ids):
    results = process_video(video_id, snapshot_submission)
    total_results += results
    df = pd.DataFrame.from_records(total_results)
    df[column_order].to_csv('test_submission2.csv')
