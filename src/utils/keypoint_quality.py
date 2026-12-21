"""How trustworthy a clip's extracted keypoints are, frame by frame and per clip.

Shared by scripts/keypoint_quality_report.py, which summarises the dataset, and
the model 3 loader, which blanks out unreliable hands. Every measure works on
one clip as read by src/utils/keypoints.read_clip, with scores divided by the
extraction's score_scale so they sit roughly on 0..1.

Distances are in shoulder widths, the clip's median distance between the two
shoulders, so they do not depend on the camera or on how close the signer sat.

A hand is checked against the body model's wrist on the same arm. The pose
model places each hand's 21 points separately from the body, and in blurred or
cut-off frames it can put a hand on something else entirely (a vase, the
neck) while the wrist stays where the arm is. The two wrist estimates should
then disagree by far more than they normally do. When the body model's wrist
goes to the same wrong place, they agree and this check cannot see it; such
clips show up instead as a wrist that jumps across the picture between frames.
"""
import numpy as np

from src.utils.keypoints import (FACE, FOUND, HAND_VISIBLE, LEFT_HAND, LEFT_HAND_ROOT,
                                 LEFT_SHOULDER, LEFT_WRIST, RIGHT_HAND, RIGHT_HAND_ROOT,
                                 RIGHT_SHOULDER, RIGHT_WRIST, UPPER_BODY)

HANDS = {
    'left': {'points': LEFT_HAND, 'root': LEFT_HAND_ROOT, 'wrist': LEFT_WRIST},
    'right': {'points': RIGHT_HAND, 'root': RIGHT_HAND_ROOT, 'wrist': RIGHT_WRIST},
}

# A hand whose own wrist point is further than this from the body's wrist, in
# shoulder widths, is taken to be misplaced. Provisional: the report prints the
# distribution this cuts.
MISPLACED_HAND = 0.5
# A wrist moving further than this between two frames, in shoulder widths, is
# taken as a tracking jump. At this dataset's 10-15 frames per second that is
# 2-3 m/s for an average signer, faster than signing usually moves. On sample
# clips the median move was 0.02-0.07.
JUMP = 0.5


def normalised_scores(clip, score_scale):
    return clip['scores'] / score_scale


def shoulder_width(keypoints, scores):
    """Median shoulder-to-shoulder distance in pixels over frames where both
    shoulders are found, or NaN if they never are."""
    both = (scores[:, LEFT_SHOULDER] >= FOUND) & (scores[:, RIGHT_SHOULDER] >= FOUND)
    if not both.any():
        return float('nan')
    distances = np.linalg.norm(
        keypoints[both, LEFT_SHOULDER] - keypoints[both, RIGHT_SHOULDER], axis=-1)
    return float(np.median(distances))


def hand_score(scores, side):
    """Mean score of a hand's 21 points, per frame."""
    return scores[:, HANDS[side]['points']].mean(axis=1)


def hand_wrist_offset(keypoints, scores, side, width):
    """Per frame, the distance between the hand's own wrist point and the
    body's wrist, in shoulder widths. NaN where either is not found."""
    hand = HANDS[side]
    found = (scores[:, hand['root']] >= FOUND) & (scores[:, hand['wrist']] >= FOUND)
    offset = np.linalg.norm(keypoints[:, hand['root']] - keypoints[:, hand['wrist']],
                            axis=-1) / width
    return np.where(found, offset, np.nan)


def misplaced_hand_frames(keypoints, scores, side, width, limit=MISPLACED_HAND):
    """Per frame, True where the hand is visible but far from its wrist."""
    offset = hand_wrist_offset(keypoints, scores, side, width)
    visible = hand_score(scores, side) >= HAND_VISIBLE
    with np.errstate(invalid='ignore'):
        return visible & (offset > limit)


def wrist_out_of_frame(keypoints, scores, side, height, width):
    """Per frame, True where the body's wrist is outside the picture or not
    found, which usually means the hand is out of frame."""
    wrist = HANDS[side]['wrist']
    x, y = keypoints[:, wrist, 0], keypoints[:, wrist, 1]
    outside = (x < 0) | (x >= width) | (y < 0) | (y >= height)
    return outside | (scores[:, wrist] < FOUND)


def wrist_jump_share(keypoints, scores, side, width, limit=JUMP):
    """Share of consecutive frame pairs, with the wrist found in both, where
    the wrist moves further than `limit` shoulder widths. NaN if there are none."""
    wrist = HANDS[side]['wrist']
    found = scores[:, wrist] >= FOUND
    both = found[1:] & found[:-1]
    if not both.any():
        return float('nan')
    moves = np.linalg.norm(keypoints[1:, wrist] - keypoints[:-1, wrist], axis=-1) / width
    return float((moves[both] > limit).mean())


def wrist_movement(keypoints, scores, side, width):
    """How far the body's wrist travels, in shoulder widths: the larger of
    the horizontal and vertical 5th-95th percentile spans over frames where it
    is found. NaN if it is found in fewer than 5 frames."""
    wrist = HANDS[side]['wrist']
    found = scores[:, wrist] >= FOUND
    if found.sum() < 5:
        return float('nan')
    points = keypoints[found, wrist]
    span = np.percentile(points, 95, axis=0) - np.percentile(points, 5, axis=0)
    return float(span.max() / width)


def clip_quality(clip, score_scale):
    """Per-clip measures. Shares are fractions of the clip's frames.

    Returns a dict of plain numbers (safe to write as JSON), plus 'offsets': per
    hand, the hand-wrist offsets of frames where both are found, for the
    dataset-wide distribution.
    """
    keypoints = clip['keypoints']
    scores = normalised_scores(clip, score_scale)
    height, width = clip['height'], clip['width']
    frames = len(scores)
    shoulders = shoulder_width(keypoints, scores)

    result = {
        'frames': frames,
        'height': height,
        'width': width,
        'shoulder_width_px': shoulders,
        # How large the signer appears: shoulder width over frame width
        'signer_scale': shoulders / width if shoulders == shoulders else float('nan'),
        'score_upper_body': float(scores[:, UPPER_BODY].mean()),
        'score_face': float(scores[:, FACE].mean()),
        'hands': {},
    }
    offsets = {}
    for side in HANDS:
        per_frame = hand_score(scores, side)
        entry = {'score': float(per_frame.mean()),
                 'visible': float((per_frame >= HAND_VISIBLE).mean()),
                 'out_of_frame': float(wrist_out_of_frame(keypoints, scores, side,
                                                          height, width).mean())}
        if shoulders == shoulders and shoulders > 0:
            offset = hand_wrist_offset(keypoints, scores, side, shoulders)
            offsets[side] = offset[~np.isnan(offset)]
            entry['misplaced'] = float(
                misplaced_hand_frames(keypoints, scores, side, shoulders).mean())
            entry['movement'] = wrist_movement(keypoints, scores, side, shoulders)
            entry['jumps'] = wrist_jump_share(keypoints, scores, side, shoulders)
        else:
            offsets[side] = np.array([])
            entry['misplaced'] = float('nan')
            entry['movement'] = float('nan')
            entry['jumps'] = float('nan')
        result['hands'][side] = entry
    # The hand found more often is taken as the one doing most of the signing.
    # Signers differ in which hand that is, and one-handed signs leave the other
    # hand resting, often below the frame.
    result['main_hand'] = max(HANDS, key=lambda side: result['hands'][side]['visible'])
    return result, offsets
