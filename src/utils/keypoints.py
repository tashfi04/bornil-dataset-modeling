"""Storage format for whole-body keypoints extracted from each clip.

scripts/extract_keypoints.py runs a person detector and the RTMW whole-body
pose model (through rtmlib) on every frame of a clip at its original
resolution, and writes one file per recording. The layout mirrors the dataset's
chunk_path/recording layout:

    <root>/chunks/chunk_3/<uuid>.npz
    <root>/keypoint_info.json        how the keypoints were extracted

Each .npz holds:

    keypoints   float16 (frames, 133, 2)   x, y in pixels of the original frame
    scores      float16 (frames, 133)      the pose model's confidence
    size        int32   (2,)               frame height, width

Every decoded frame is kept, so frame t lines up with frame t of the video.
The scores are stored as the model gives them, and their scale depends on the
model: keypoint_info.json records `score_scale`, and dividing by it puts them
roughly on 0..1. Coordinates are not normalised either: training normalises
them when loading, so the scheme can change without extracting again.

The 133 points follow COCO-WholeBody. Left and right are the signer's own, so
for a signer facing the camera the left hand appears on the image's right.
"""
import os
import json

import numpy as np

KEYPOINT_FORMAT = 'coco_wholebody_133'
NUM_KEYPOINTS = 133
KEYPOINT_SUFFIX = '.npz'
KEYPOINT_INFO = 'keypoint_info.json'

# Index ranges of the COCO-WholeBody parts
BODY = slice(0, 17)
FEET = slice(17, 23)
FACE = slice(23, 91)
LEFT_HAND = slice(91, 112)
RIGHT_HAND = slice(112, 133)
PARTS = {'body': BODY, 'feet': FEET, 'face': FACE,
         'left_hand': LEFT_HAND, 'right_hand': RIGHT_HAND}


def keypoint_path(root, chunk_path, recording):
    """Mirror the dataset's chunk_path/recording layout inside the keypoint root."""
    stem = os.path.splitext(recording)[0]
    return os.path.join(root, chunk_path, stem + KEYPOINT_SUFFIX)


def encode_clip(keypoints, scores, height, width):
    """The arrays stored for one clip, ready for np.savez_compressed."""
    keypoints = np.asarray(keypoints)
    scores = np.asarray(scores)
    if keypoints.shape[1:] != (NUM_KEYPOINTS, 2) or scores.shape != keypoints.shape[:2]:
        raise ValueError(f"Expected keypoints (T, {NUM_KEYPOINTS}, 2) and scores "
                         f"(T, {NUM_KEYPOINTS}), got {keypoints.shape} and {scores.shape}")
    return {'keypoints': keypoints.astype(np.float16),
            'scores': scores.astype(np.float16),
            'size': np.array([height, width], dtype=np.int32)}


def write_clip(path, keypoints, scores, height, width):
    """Write one clip's keypoints. The file appears only once it is complete,
    so a session that stops midway never leaves a half-written clip behind."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    partial = path + '.partial'
    with open(partial, 'wb') as f:
        np.savez_compressed(f, **encode_clip(keypoints, scores, height, width))
    os.replace(partial, path)


def read_clip(path):
    """One clip's keypoints as float32 arrays, plus its frame size."""
    with np.load(path) as data:
        height, width = (int(v) for v in data['size'])
        return {'keypoints': data['keypoints'].astype(np.float32),
                'scores': data['scores'].astype(np.float32),
                'height': height, 'width': width}


def read_info(root):
    """How the keypoints under root were extracted, or None if not recorded."""
    path = os.path.join(root, KEYPOINT_INFO)
    if not os.path.exists(path):
        return None
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def write_info(root, info):
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, KEYPOINT_INFO), 'w', encoding='utf-8') as f:
        json.dump(info, f, indent=2)
