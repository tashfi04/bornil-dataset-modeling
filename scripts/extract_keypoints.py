"""Extract whole-body keypoints from every clip, for model 3 and data checks.

Each frame of a clip is read at its original resolution. A person detector
(YOLOX) finds the signer, and RTMW, a whole-body pose model, places 133
points on body, feet, face and both hands. Both run through rtmlib on
onnxruntime. The detector runs every --det-every frames; in between, the box
follows the previous frame's keypoints. When several people are detected the
largest box is taken as the signer. The output format is described in
src/utils/keypoints.py.

Run it in a GPU session of its own. Its two packages are not in the training
environment, and once they are installed, training scripts refuse to start:

    pip install onnxruntime-gpu==1.26.0
    pip install rtmlib==0.0.16 --no-deps

onnxruntime-gpu 1.26.0 is the last release built for CUDA 12, and it uses the
CUDA libraries already installed for torch. rtmlib goes in with --no-deps
because it would otherwise pull in the CPU build of onnxruntime, which
conflicts with the GPU build. No -c environment_lock.txt: on a Kaggle image
newer than the lock it would downgrade protobuf and break unrelated packages,
and on the locked image it changes nothing. Either way the script checks what
its output depends on: numpy and OpenCV against the lock, and these two
against their pins. On a CPU session the same packages work with --device
cpu, but the default model is then far too slow for the full dataset.

Start with a dry run on a random sample. It writes nothing, and reports the
time per clip, the projected time and size for the whole CSV, how confidently
each body part is found, and whether the pose model scores higher on RGB or
on BGR input:

    python scripts/extract_keypoints.py --csv /kaggle/working/subset_2.csv --dry-run --sample 100

Then extract. A stopped run resumes where it left off, since finished clips
are skipped:

    python scripts/extract_keypoints.py --csv /kaggle/working/subset_2.csv \\
        --out /kaggle/working/keypoints_subset

The models are downloaded on first use, so the session needs internet access.
"""
import io
import os
import sys
import json
import time
import hashlib
import argparse
import subprocess
import multiprocessing
from importlib import metadata
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.environment import check_environment, OPENCV
from src.utils.keypoints import (KEYPOINT_FORMAT, PARTS, encode_clip, keypoint_path,
                                 read_info, write_clip, write_info)

# Exact versions this script was written and checked against. They are not in
# environment_lock.txt; see the module docstring.
EXTRA_PACKAGES = {'onnxruntime-gpu': '1.26.0', 'rtmlib': '0.0.16'}

# rtmlib's model sets. 'performance' gives the pose model a 384x288 crop of
# the signer instead of 256x192, which matters for the hands: on sample clips
# the two placed hand points a median 20-27 pixels apart on 1080p frames.
MODES = ('lightweight', 'balanced', 'performance')

# The models report confidence on different scales: on sample clips the
# 'performance' pose model's scores ran about 6 times those of the other two,
# whose scores sit roughly between 0 and 1 (median ratio 5.5-7.3 per body
# part). Thresholds are given on the 0..1 scale and multiplied by this.
SCORE_SCALE = {'lightweight': 1.0, 'balanced': 1.0, 'performance': 6.0}

# A keypoint counts as found at this score, for following the signer between
# detections and for the summary. Points that are mostly out of frame (hips
# to ankles) score a median 0.25 on the 0..1 scale; visible upper-body points
# 0.86.
FOUND = 0.3
# Fewer confident points than this and the box is kept as it was
MIN_POINTS_FOR_BOX = 10
# How far the box around the keypoints is widened, as rtmlib's own tracker does
BOX_EXPANSION = 1.25
# Points summarised in the report. COCO body points 0-10 are the face points,
# shoulders, elbows and wrists; hips, knees and ankles are mostly out of frame.
REPORT_PARTS = {'upper_body': slice(0, 11), 'face': PARTS['face'],
                'left_hand': PARTS['left_hand'], 'right_hand': PARTS['right_hand']}
# A hand counts as visible in a frame when its mean score reaches this
HAND_VISIBLE = 0.5
# In a dry run, every this many frames is also scored with BGR input
COLOUR_CHECK_EVERY = 10

# The dataset as Kaggle mounts it: the CSV and the chunks/ folders of videos
DEFAULT_VIDEOS = "/kaggle/input/datasets/tashfi04/bornil-bdsl-video-dataset"
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Frame counts from scripts/scan_videos.py, for the projection
VIDEO_STATS = os.path.join(REPO_ROOT, 'data', 'video_stats.json')
# Picks the dry run's sample, as the configs' random_seed does elsewhere
SAMPLE_SEED = 42

_DET = None
_POSE = None


def gpu_count():
    try:
        result = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True,
                                timeout=10, check=True)
    except (OSError, subprocess.SubprocessError):
        return 0
    return sum(line.startswith('GPU ') for line in result.stdout.splitlines())


def build_models(det_path, det_size, pose_path, pose_size, device, gpu_id, threads):
    """Load the detector and pose model on the CPU or on one GPU.

    rtmlib's own sessions use every CPU core, which oversubscribes the CPU when
    several worker processes run, so the sessions are rebuilt with a thread
    limit, and on a GPU with an explicit device.
    """
    import onnxruntime as ort
    from rtmlib import YOLOX, RTMPose

    if device == 'cuda':
        # Loads the CUDA and cuDNN libraries that torch's pip packages installed
        ort.preload_dlls()
        providers = [('CUDAExecutionProvider', {'device_id': gpu_id}), 'CPUExecutionProvider']
    else:
        providers = ['CPUExecutionProvider']

    det = YOLOX(det_path, model_input_size=det_size, backend='onnxruntime', device='cpu')
    pose = RTMPose(pose_path, model_input_size=pose_size, to_openpose=False,
                   backend='onnxruntime', device='cpu')
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    for tool in (det, pose):
        tool.session = ort.InferenceSession(tool.onnx_model, sess_options=options,
                                            providers=providers)
        active = tool.session.get_providers()[0]
        if device == 'cuda' and active != 'CUDAExecutionProvider':
            raise RuntimeError(f"onnxruntime could not use GPU {gpu_id} and fell back to "
                               f"{active}; its own error is printed above. Check that "
                               f"onnxruntime-gpu {EXTRA_PACKAGES['onnxruntime-gpu']} is "
                               f"installed and the CPU build of onnxruntime is not.")
    return det, pose


def init_worker(counter, n_gpus, det_path, det_size, pose_path, pose_size, device, threads):
    global _DET, _POSE
    # Each worker is its own process, so OpenCV stays single-threaded
    cv2.setNumThreads(0)
    with counter.get_lock():
        index = counter.value
        counter.value += 1
    # Workers are spread over the GPUs
    gpu_id = index % n_gpus if n_gpus else 0
    _DET, _POSE = build_models(det_path, det_size, pose_path, pose_size, device, gpu_id, threads)


def box_around(points, height, width):
    """A box around the given (n, 2) points, widened and kept inside the frame."""
    low, high = points.min(axis=0), points.max(axis=0)
    centre = (low + high) / 2
    low = centre - (centre - low) * BOX_EXPANSION
    high = centre + (high - centre) * BOX_EXPANSION
    return np.array([max(0.0, low[0]), max(0.0, low[1]),
                     min(float(width), high[0]), min(float(height), high[1])])


def part_means(scores):
    """Mean score of each reported part, per frame: {part: (frames,)}."""
    return {name: scores[:, part].mean(axis=1) for name, part in REPORT_PARTS.items()}


def extract_clip(video_path, det, pose, det_every, score_scale, colour_check=False):
    """Keypoints for every frame of one video, plus timing and detection counts."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open {video_path}")
    keypoints, scores = [], []
    timing = {'decode': 0.0, 'detect': 0.0, 'pose': 0.0}
    counts = {'detector_runs': 0, 'detector_missed': 0, 'several_people': 0}
    colour = {'rgb': [], 'bgr': []}
    box = None
    height = width = 0
    index = 0
    try:
        while True:
            started = time.perf_counter()
            ok, frame = cap.read()
            timing['decode'] += time.perf_counter() - started
            if not ok:
                break
            height, width = frame.shape[:2]

            if index % det_every == 0:
                started = time.perf_counter()
                # The detector was trained on BGR images, as OpenCV decodes them
                boxes = np.asarray(det(frame)).reshape(-1, 4)
                timing['detect'] += time.perf_counter() - started
                counts['detector_runs'] += 1
                if len(boxes):
                    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                    box = boxes[int(np.argmax(areas))]
                    counts['several_people'] += int(len(boxes) > 1)
                else:
                    counts['detector_missed'] += 1
            if box is None:
                # Nobody detected yet: let the pose model search the whole frame
                box = np.array([0.0, 0.0, float(width), float(height)])

            # The pose model was trained on RGB images
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            started = time.perf_counter()
            points, score = pose(rgb, bboxes=[box])
            timing['pose'] += time.perf_counter() - started
            points, score = points[0], score[0]
            keypoints.append(points)
            scores.append(score)

            if colour_check and index % COLOUR_CHECK_EVERY == 0:
                _, score_bgr = pose(frame, bboxes=[box])
                colour['rgb'].append(score / score_scale)
                colour['bgr'].append(score_bgr[0] / score_scale)

            # Until the next detection, the box follows the signer's keypoints
            confident = score >= FOUND * score_scale
            if confident.sum() >= MIN_POINTS_FOR_BOX:
                box = box_around(points[confident], height, width)
            index += 1
    finally:
        cap.release()

    if index == 0:
        raise ValueError(f"No frames decoded from {video_path}")
    return (np.stack(keypoints), np.stack(scores), (height, width),
            timing, counts, colour)


def process_one(task):
    """Worker: extract one clip and write it, or in a dry run only measure it."""
    video_path, out_path, det_every, score_scale, dry_run = task
    started = time.time()
    try:
        keypoints, scores, (height, width), timing, counts, colour = extract_clip(
            video_path, _DET, _POSE, det_every, score_scale, colour_check=dry_run)
        if dry_run:
            buffer = io.BytesIO()
            np.savez_compressed(buffer, **encode_clip(keypoints, scores, height, width))
            size = buffer.getbuffer().nbytes
        else:
            write_clip(out_path, keypoints, scores, height, width)
            size = os.path.getsize(out_path)
        # Summaries on the 0..1 scale
        means = part_means(scores.astype(np.float32) / score_scale)
        return {
            'ok': True, 'path': video_path, 'frames': len(scores), 'bytes': size,
            'seconds': time.time() - started, 'timing': timing, 'counts': counts,
            'part_score': {name: float(m.mean()) for name, m in means.items()},
            'hand_visible': {name: int((means[name] >= HAND_VISIBLE).sum())
                             for name in ('left_hand', 'right_hand')},
            'colour': {key: [s.tolist() for s in value] for key, value in colour.items()},
        }
    except Exception as exc:
        return {'ok': False, 'path': video_path, 'seconds': time.time() - started,
                'error': f"{type(exc).__name__}: {exc}"}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def prepare_models(mode):
    """Download the models for `mode` (once) and describe them for keypoint_info.json."""
    from rtmlib import Wholebody

    settings = Wholebody.MODE[mode]
    # Constructing it downloads the models into rtmlib's cache. It runs in this
    # process only, so the workers never download at the same time.
    wholebody = Wholebody(mode=mode, backend='onnxruntime', device='cpu')
    det_path = wholebody.det_model.onnx_model
    pose_path = wholebody.pose_model.onnx_model
    del wholebody
    info = {
        'format': KEYPOINT_FORMAT,
        'mode': mode,
        'detector': {'url': settings['det'], 'sha256': sha256(det_path),
                     'input_size': list(settings['det_input_size'])},
        'pose_model': {'url': settings['pose'], 'sha256': sha256(pose_path),
                       'input_size': list(settings['pose_input_size'])},
        'pose_input': 'rgb',
        # Divide the stored scores by this to put them roughly on 0..1
        'score_scale': SCORE_SCALE[mode],
        'packages': {name: metadata.version(name) for name in EXTRA_PACKAGES},
    }
    return info, (det_path, tuple(settings['det_input_size']),
                  pose_path, tuple(settings['pose_input_size']))


def human(num_bytes):
    for unit in ('B', 'KB', 'MB', 'GB', 'TB'):
        if abs(num_bytes) < 1024:
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024
    return f"{num_bytes:.1f} PB"


def report(results, failures, elapsed, workers, total_frames, total_clips, dry_run):
    frames = sum(r['frames'] for r in results)
    seconds = sum(r['seconds'] for r in results)
    timing = {key: sum(r['timing'][key] for r in results) for key in ('decode', 'detect', 'pose')}
    counts = {key: sum(r['counts'][key] for r in results) for key in results[0]['counts']}
    size = sum(r['bytes'] for r in results)

    print(f"\n=== Results ({len(results)} ok, {len(failures)} failed) ===")
    print(f"Frames: {frames} ({frames / len(results):.0f} per clip)")
    print(f"Time per clip in one worker: {seconds / len(results):.1f} s "
          f"({1000 * seconds / frames:.0f} ms per frame)")
    print("  of which " + ", ".join(
        f"{key} {100 * value / seconds:.0f}%" for key, value in timing.items()))
    print(f"Wall clock: {elapsed / 60:.1f} min at {workers} workers "
          f"({frames / elapsed:.0f} frames per second overall)")
    print(f"Output: {human(size)} ({human(size / len(results))} per clip)")

    print(f"\nDetector: {counts['detector_runs']} runs, found nobody in "
          f"{counts['detector_missed']}, several people in {counts['several_people']}")
    print(f"Mean score per part, on the 0..1 scale (a point counts as found from {FOUND}):")
    for name in REPORT_PARTS:
        values = [r['part_score'][name] for r in results]
        print(f"  {name:11s} mean {np.mean(values):.2f}   lowest clip {np.min(values):.2f}")
    for name in ('left_hand', 'right_hand'):
        visible = sum(r['hand_visible'][name] for r in results)
        print(f"  {name} visible (mean score >= {HAND_VISIBLE}) in "
              f"{100 * visible / frames:.1f}% of frames")

    if dry_run:
        rgb = [s for r in results for s in r['colour']['rgb']]
        bgr = [s for r in results for s in r['colour']['bgr']]
        if rgb:
            rgb, bgr = np.asarray(rgb), np.asarray(bgr)
            print(f"\nColour order, on {len(rgb)} frames (the script feeds RGB):")
            for name, part in REPORT_PARTS.items():
                print(f"  {name:11s} RGB {rgb[:, part].mean():.3f}   BGR {bgr[:, part].mean():.3f}")

        print(f"\n--- PROJECTION for all {total_clips} clips ({total_frames} frames) ---")
        print(f"Time: {total_frames / (frames / elapsed) / 3600:.1f} h at {workers} workers")
        print(f"Size: {human(size / frames * total_frames)}")

    if failures:
        print(f"\n{len(failures)} failures; first few:")
        for f in failures[:10]:
            print(f"  {f['path']}: {f['error']}")


def main():
    parser = argparse.ArgumentParser(description="Extract whole-body keypoints with RTMW")
    parser.add_argument('--videos', default=DEFAULT_VIDEOS,
                        help="Folder holding the dataset's chunks/ folders")
    parser.add_argument('--csv', default=None,
                        help="Dataset CSV, such as a subset (defaults to video_data.csv "
                             "in --videos)")
    parser.add_argument('--out', default=None,
                        help="Keypoint root directory (required unless --dry-run)")
    parser.add_argument('--mode', choices=MODES, default='performance',
                        help="rtmlib model set (see MODES)")
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--det-every', type=int, default=10,
                        help="Run the person detector every N frames")
    parser.add_argument('--workers', type=int, default=os.cpu_count() or 1,
                        help="Worker processes, each decoding its own clips")
    parser.add_argument('--threads', type=int, default=1,
                        help="CPU threads per worker for each model")
    parser.add_argument('--dry-run', action='store_true',
                        help="Measure a random sample and project the full run, writing nothing")
    parser.add_argument('--sample', type=int, default=100,
                        help="Clips in a dry run")
    parser.add_argument('--limit', type=int, default=None,
                        help="Only process the first N clips")
    parser.add_argument('--overwrite', action='store_true',
                        help="Extract clips that already have keypoints again")
    args = parser.parse_args()
    if not args.dry_run and not args.out:
        parser.error("--out is required unless --dry-run")
    if args.det_every < 1:
        parser.error("--det-every must be at least 1")
    # The keypoints depend on the decoder, the models' runtime and rtmlib's
    # pre- and post-processing
    check_environment(packages=(OPENCV, 'numpy'), extra=EXTRA_PACKAGES)
    try:
        cpu_build = metadata.version('onnxruntime')
    except metadata.PackageNotFoundError:
        cpu_build = None
    if cpu_build:
        sys.exit(f"The CPU build onnxruntime {cpu_build} is installed next to "
                 f"onnxruntime-gpu, and the two overwrite each other. Run "
                 f"`pip uninstall -y onnxruntime onnxruntime-gpu`, then reinstall as "
                 f"the docstring shows, with rtmlib --no-deps.")
    n_gpus = gpu_count() if args.device == 'cuda' else 0
    if args.device == 'cuda' and not n_gpus:
        sys.exit("No GPU found. Use a GPU session, or --device cpu.")

    csv_path = args.csv or os.path.join(args.videos, 'video_data.csv')
    df = pd.read_csv(csv_path)
    print(f"Dataset rows: {len(df)}")
    rows = df.iloc[:args.limit] if args.limit else df
    if args.dry_run:
        n = min(args.sample, len(rows))
        rows = rows.sample(n=n, random_state=SAMPLE_SEED)
        print(f"DRY RUN on {n} randomly sampled clips - nothing will be written")

    clips = [(os.path.join(args.videos, row['chunk_path'], row['recording']),
              keypoint_path(args.out, row['chunk_path'], row['recording']) if args.out else None)
             for _, row in rows.iterrows()]
    # Checked before the models download, so a wrong --videos fails at once
    missing = [video for video, _ in clips if not os.path.exists(video)]
    if missing:
        sys.exit(f"{len(missing)} of {len(clips)} videos are not where the CSV says, "
                 f"for example {missing[0]}. Check --videos.")

    info, model_args = prepare_models(args.mode)
    info['det_every'] = args.det_every
    score_scale = SCORE_SCALE[args.mode]

    # One keypoint root holds clips extracted one way. Mixing would go unnoticed.
    if not args.dry_run:
        existing = read_info(args.out)
        if existing is not None and existing != info:
            sys.exit(f"{args.out} was extracted with\n{json.dumps(existing, indent=2)}\n"
                     f"but this run would use\n{json.dumps(info, indent=2)}\n"
                     f"Delete it, or pass another --out.")

    known = {}
    if os.path.exists(VIDEO_STATS):
        with open(VIDEO_STATS, 'r', encoding='utf-8') as f:
            known = json.load(f).get('frames', {})

    where = f"{n_gpus} GPU(s)" if args.device == 'cuda' else "CPU"
    print(f"Mode: {args.mode} on {where}   detector every {args.det_every} frames   "
          f"workers: {args.workers} x {args.threads} threads")
    if not args.dry_run:
        print(f"Writing to: {args.out}")
        write_info(args.out, info)

    tasks, skipped = [], 0
    for video_path, out_path in clips:
        if not args.dry_run and not args.overwrite and os.path.exists(out_path):
            skipped += 1
            continue
        tasks.append((video_path, out_path, args.det_every, score_scale, args.dry_run))
    if skipped:
        print(f"Skipping {skipped} clips that already have keypoints (--overwrite to redo)")
    if not tasks:
        print("Nothing to do.")
        return

    # Workers start as fresh processes rather than copies of this one. If
    # anything in this process has started CUDA (importing a project config
    # does, through torch.cuda.is_available()), a copied process cannot use
    # it: "CUDA failure 3: initialization error".
    context = multiprocessing.get_context('spawn')
    counter = context.Value('i', 0)
    results, failures = [], []
    started = time.time()
    try:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=context,
                                 initializer=init_worker,
                                 initargs=(counter, n_gpus, *model_args, args.device,
                                           args.threads)) as pool:
            futures = [pool.submit(process_one, task) for task in tasks]
            for future in tqdm(as_completed(futures), total=len(futures), desc="Keypoints"):
                result = future.result()
                (results if result['ok'] else failures).append(result)
    except BrokenProcessPool:
        sys.exit("\nThe worker processes failed to start; their errors are printed above.")
    elapsed = time.time() - started

    if not results:
        print("\nAll clips failed. First few errors:")
        for f in failures[:5]:
            print(f"  {f['path']}: {f['error']}")
        sys.exit(1)

    mismatched = [r for r in results
                  if os.path.basename(r['path']) in known
                  and known[os.path.basename(r['path'])] != r['frames']]
    if mismatched:
        print(f"\n{len(mismatched)} clips decoded to a different frame count than "
              f"data/video_stats.json records")

    total_frames = sum(known.get(name, 0) for name in df['recording'])
    missing = sum(name not in known for name in df['recording'])
    if missing:
        mean_frames = sum(r['frames'] for r in results) / len(results)
        total_frames += int(missing * mean_frames)
    report(results, failures, elapsed, args.workers, total_frames, len(df), args.dry_run)
    if not args.dry_run:
        print(f"\nKeypoints written to: {args.out}")


if __name__ == "__main__":
    main()
