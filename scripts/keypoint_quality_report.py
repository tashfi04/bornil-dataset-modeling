"""Summarise how reliable the extracted keypoints are, clip by clip.

Reads the keypoints written by scripts/extract_keypoints.py for every clip in a
CSV and reports:
- picture size and orientation, and how large the signer appears;
- how confidently the upper body, face and each hand are found;
- how often a hand is misplaced (far from its own wrist), out of frame, or
  rarely visible, how much the main hand moves, and how often a wrist jumps
  across the picture between frames (unstable tracking);
- signing time per word, from the clip's duration and its sentence.

Each clip gets flags for the problems above. The thresholds are provisional:
the report prints the distributions they cut, so they can be set from the
data. With --out, every clip's measures and flags are written as JSON (clip
IDs and numbers only, no sentences). The keypoints and the CSV are only read,
so after the manual validation removes clips, run it again on the final CSV
for the paper's numbers.

    python scripts/keypoint_quality_report.py \\
        --csv /kaggle/input/datasets/tashfi04/bornil-test-subset-2/subset_2.csv \\
        --keypoints /kaggle/input/notebooks/tashfi04/keypoint-extraction-testing/keypoints_subset \\
        --out /kaggle/working/keypoint_quality_subset.json

It runs on the CPU in a few minutes and needs no extra packages. The CSV must
have the dataset's text and metadata columns for the seconds-per-word measure.
A wrist counts as out of frame when it is outside the picture or not found.
That includes the hands resting below the frame at the start and end of many
portrait clips, so treat that flag with care.
"""
import os
import sys
import json
import argparse
from collections import Counter

import numpy as np
import pandas as pd
from tqdm import tqdm

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(REPO_ROOT)

from src.utils.environment import check_environment
from src.utils.keypoints import keypoint_path, read_clip, read_info
from src.utils.keypoint_quality import HANDS, JUMP, MISPLACED_HAND, clip_quality
from src.utils.text_utils import normalize_text

DEFAULT_VIDEOS = "/kaggle/input/datasets/tashfi04/bornil-bdsl-video-dataset"
SPLIT_PATH = os.path.join(REPO_ROOT, 'data', 'train_val_test_split.json')

# Flag thresholds, all provisional
NO_SIGNER_SCORE = 0.5      # upper-body mean score below this: signer not found
RARELY_VISIBLE = 0.5       # main hand visible in fewer than this share of frames
MISPLACED_SHARE = 0.2      # either hand misplaced in more than this share
OUT_OF_FRAME_SHARE = 0.3   # main hand's wrist out of frame in more than this share
LITTLE_MOVEMENT = 0.25     # main wrist travels less than this, in shoulder widths
JUMPY_SHARE = 0.03         # either wrist jumps in more than this share of frames
FAST_SIGNING = 0.5         # seconds per word below this

FLAGS = {
    'no_signer': f"signer not found (no shoulders, or upper-body score < {NO_SIGNER_SCORE})",
    'main_hand_rarely_visible': f"main hand visible in < {RARELY_VISIBLE:.0%} of frames",
    'hand_misplaced': f"a hand misplaced (> {MISPLACED_HAND} shoulder widths from its "
                      f"wrist) in > {MISPLACED_SHARE:.0%} of frames",
    'main_hand_out_of_frame': f"main hand's wrist out of frame in > {OUT_OF_FRAME_SHARE:.0%} "
                              f"of frames",
    'little_movement': f"main wrist moves < {LITTLE_MOVEMENT} shoulder widths",
    'unstable_tracking': f"a wrist jumps > {JUMP} shoulder widths between frames in "
                         f"> {JUMPY_SHARE:.0%} of frames",
    'fast_signing': f"< {FAST_SIGNING} s per word",
}


def flags_for(quality, seconds_per_word):
    flags = []
    main = quality['hands'][quality['main_hand']]
    if quality['shoulder_width_px'] != quality['shoulder_width_px'] \
            or quality['score_upper_body'] < NO_SIGNER_SCORE:
        flags.append('no_signer')
    if main['visible'] < RARELY_VISIBLE:
        flags.append('main_hand_rarely_visible')
    if any(quality['hands'][side]['misplaced'] > MISPLACED_SHARE for side in HANDS):
        flags.append('hand_misplaced')
    if main['out_of_frame'] > OUT_OF_FRAME_SHARE:
        flags.append('main_hand_out_of_frame')
    if main['movement'] == main['movement'] and main['movement'] < LITTLE_MOVEMENT:
        flags.append('little_movement')
    if any(quality['hands'][side]['jumps'] > JUMPY_SHARE for side in HANDS):
        flags.append('unstable_tracking')
    if seconds_per_word is not None and seconds_per_word < FAST_SIGNING:
        flags.append('fast_signing')
    return flags


def seconds_per_word(row):
    """From the CSV's metadata duration and the normalised sentence, or None."""
    try:
        duration = float(json.loads(row['metadata'])['duration'])
    except (KeyError, TypeError, ValueError):
        return None
    words = len(normalize_text(str(row['text'])).split())
    return duration / words if words and duration > 0 else None


def spread(values, digits=2):
    values = np.asarray([v for v in values if v == v], dtype=float)
    if not len(values):
        return "no values"
    p5, p50, p95 = np.percentile(values, [5, 50, 95])
    return (f"mean {values.mean():.{digits}f}  p5 {p5:.{digits}f}  median {p50:.{digits}f}  "
            f"p95 {p95:.{digits}f}")


def share(count, total):
    return f"{count} ({100 * count / total:.1f}%)" if total else "0"


def main():
    parser = argparse.ArgumentParser(description="Summarise keypoint reliability per clip")
    parser.add_argument('--keypoints', required=True,
                        help="Keypoint root written by scripts/extract_keypoints.py")
    parser.add_argument('--csv', default=None,
                        help="Dataset CSV (defaults to video_data.csv in the Kaggle dataset)")
    parser.add_argument('--out', default=None,
                        help="Write every clip's measures and flags to this JSON file")
    args = parser.parse_args()
    # The numbers come from numpy on stored keypoints; pandas reads the CSV
    check_environment(packages=('numpy', 'pandas'))

    info = read_info(args.keypoints)
    if info is None:
        sys.exit(f"No keypoint_info.json in {args.keypoints}")
    score_scale = info['score_scale']
    csv_path = args.csv or os.path.join(DEFAULT_VIDEOS, 'video_data.csv')
    df = pd.read_csv(csv_path)
    split = {}
    if os.path.exists(SPLIT_PATH):
        with open(SPLIT_PATH, 'r', encoding='utf-8') as f:
            split = json.load(f)
    print(f"Keypoints: {args.keypoints} ({info['mode']} mode, scores / {score_scale})")
    print(f"CSV: {csv_path} ({len(df)} rows)")

    clips, missing = {}, []
    offsets = {side: [] for side in HANDS}
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Clips"):
        path = keypoint_path(args.keypoints, row['chunk_path'], row['recording'])
        if not os.path.exists(path):
            missing.append(row['recording'])
            continue
        quality, clip_offsets = clip_quality(read_clip(path), score_scale)
        speed = seconds_per_word(row)
        quality['seconds_per_word'] = speed
        quality['split'] = split.get(row['recording'])
        quality['flags'] = flags_for(quality, speed)
        clips[row['recording']] = quality
        for side in HANDS:
            offsets[side].append(clip_offsets[side])

    if missing:
        print(f"\n{len(missing)} clips in the CSV have no keypoints (first: {missing[0]})")
    if not clips:
        sys.exit("No clips to report on.")
    n = len(clips)
    values = list(clips.values())
    frames = sum(q['frames'] for q in values)

    print(f"\n=== {n} clips, {frames} frames ===")
    orientation = Counter('portrait' if q['height'] > q['width'] else 'landscape'
                          if q['width'] > q['height'] else 'square' for q in values)
    print("Orientation: " + ", ".join(f"{k} {share(v, n)}" for k, v in orientation.most_common()))
    sizes = Counter(f"{q['width']}x{q['height']}" for q in values)
    print("Most common sizes (width x height): "
          + ", ".join(f"{k} {v}" for k, v in sizes.most_common(5)))
    print(f"Signer size (shoulder width / picture width): "
          f"{spread([q['signer_scale'] for q in values])}")

    print("\nMean score per clip, on the 0..1 scale:")
    print(f"  upper body  {spread([q['score_upper_body'] for q in values])}")
    print(f"  face        {spread([q['score_face'] for q in values])}")
    for side in HANDS:
        print(f"  {side} hand  {spread([q['hands'][side]['score'] for q in values])}")

    mains = Counter(q['main_hand'] for q in values)
    print(f"\nMain hand (the one visible more often): "
          + ", ".join(f"{k} {share(v, n)}" for k, v in mains.most_common()))
    print("Share of each clip's frames where the hand is visible:")
    print(f"  main hand   {spread([q['hands'][q['main_hand']]['visible'] for q in values])}")
    for side in HANDS:
        print(f"  {side} hand  {spread([q['hands'][side]['visible'] for q in values])}")
    print("Share of each clip's frames where the wrist is out of frame:")
    print(f"  main hand   {spread([q['hands'][q['main_hand']]['out_of_frame'] for q in values])}")

    print("\nHand-to-wrist distance, in shoulder widths, over frames where both are found:")
    for side in HANDS:
        pooled = np.concatenate(offsets[side]) if offsets[side] else np.array([])
        if len(pooled):
            p50, p90, p99 = np.percentile(pooled, [50, 90, 99])
            print(f"  {side} hand: median {p50:.2f}  p90 {p90:.2f}  p99 {p99:.2f}  "
                  f"above {MISPLACED_HAND}: {100 * (pooled > MISPLACED_HAND).mean():.2f}% "
                  f"of {len(pooled)} frames")
    print("Share of each clip's frames with a misplaced visible hand:")
    for side in HANDS:
        print(f"  {side} hand  {spread([q['hands'][side]['misplaced'] for q in values], 3)}")
    print(f"Main wrist movement, in shoulder widths: "
          f"{spread([q['hands'][q['main_hand']]['movement'] for q in values])}")
    print(f"Share of each clip's frames where a wrist jumps > {JUMP} shoulder widths:")
    for side in HANDS:
        print(f"  {side} hand  {spread([q['hands'][side]['jumps'] for q in values], 3)}")
    speeds = [q['seconds_per_word'] for q in values if q['seconds_per_word'] is not None]
    if speeds:
        print(f"Seconds per word: {spread(speeds)}")

    print("\n=== Flags (provisional thresholds) ===")
    counts = Counter(flag for q in values for flag in q['flags'])
    for flag, description in FLAGS.items():
        print(f"  {flag:25s} {share(counts[flag], n):>14s}   {description}")
    flagged = sum(bool(q['flags']) for q in values)
    print(f"  {'any flag':25s} {share(flagged, n):>14s}")
    by_split = Counter(q['split'] for q in values)
    flagged_split = Counter(q['split'] for q in values if q['flags'])
    if split:
        print("  by split: " + ", ".join(
            f"{name} {share(flagged_split[name], by_split[name])}"
            for name in ('train', 'val', 'test') if by_split[name]))

    if args.out:
        payload = {
            'keypoints': args.keypoints,
            'csv': csv_path,
            'keypoint_info': info,
            'thresholds': {'misplaced_hand': MISPLACED_HAND, 'no_signer_score': NO_SIGNER_SCORE,
                           'rarely_visible': RARELY_VISIBLE, 'misplaced_share': MISPLACED_SHARE,
                           'out_of_frame_share': OUT_OF_FRAME_SHARE,
                           'little_movement': LITTLE_MOVEMENT, 'jump': JUMP,
                           'jumpy_share': JUMPY_SHARE, 'fast_signing': FAST_SIGNING},
            'missing': missing,
            'clips': clips,
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(payload, f, indent=1, allow_nan=True)
        print(f"\nPer-clip measures written to {args.out}")


if __name__ == "__main__":
    main()
