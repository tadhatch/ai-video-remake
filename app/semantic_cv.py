"""CPU visual cues for the small synthetic semantic benchmark."""
from fractions import Fraction
import math

import cv2
import numpy as np

from app.temporal_metrics import MotionOptions, gray, motion_map, scene_scores


def warm_component(image, excluded):
    """Experimental chromatic foreground proposal tuned to the synthetic sailboat."""
    r, g, b = image.astype(np.int16).transpose(2, 0, 1)
    candidate = ((r-g > 18) & (r-b > 30) & ~excluded).astype('uint8')
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate)
    if count <= 1:
        return None, candidate.astype(bool)
    # Both the hull and the right sail are useful, including when disconnected.
    accepted = np.flatnonzero((stats[:, cv2.CC_STAT_AREA] >= 12)
                              & (stats[:, cv2.CC_STAT_AREA] < image.shape[0]*image.shape[1]*.06))
    accepted = accepted[accepted != 0]
    if not len(accepted):
        return None, np.zeros_like(candidate, bool)
    support = np.isin(labels, accepted)
    ys, xs = np.where(support)
    return [float(xs.mean()), float(ys.mean())], support


def motion(before, after, before_mask, after_mask, elapsed, same_scene):
    options = MotionOptions()
    hist, rgb = scene_scores(before, after)
    detected = hist >= options.scene_histogram and rgb >= options.scene_rgb
    result = {'scene_cut_detected': bool(detected), 'known_same_scene': same_scene,
              'histogram_distance': hist, 'rgb_change': rgb,
              'elapsed_seconds': float(Fraction(elapsed)), 'foreground': None, 'camera_proxy': None}
    if not same_scene or detected:
        result['limitation'] = 'Scene boundary excludes correspondence'
        return result
    a, _ = warm_component(before, before_mask)
    b, _ = warm_component(after, after_mask)
    if a is not None and b is not None and not (before_mask.any() or after_mask.any()):
        dx, dy = (b[0]-a[0], b[1]-a[1])
        result['foreground'] = {'dx': dx, 'dy': dy, 'magnitude_pixels': math.hypot(dx, dy),
                                'pixels_per_second': math.hypot(dx, dy)/float(Fraction(elapsed)),
                                'direction': 'stationary' if abs(dx) < 1 else 'right' if dx > 0 else 'left',
                                'method': 'unmasked warm-component centroid',
                                'confidence': 'synthetic palette proxy only', 'from_xy': a, 'to_xy': b}
    mx, my, valid, flow = motion_map(before, after)
    yy, xx = np.mgrid[:valid.shape[0], :valid.shape[1]]
    band = yy < (valid.shape[0]*.42)
    selected = valid & band
    result['flow'] = flow
    if selected.sum() >= 20:
        result['camera_proxy'] = {'dx': float(np.median((xx-mx)[selected])),
                                  'dy': float(np.median((yy-my)[selected])),
                                  'reliable_pixels': int(selected.sum()),
                                  'reliable_fraction': float(selected.sum()/band.sum()),
                                  'limit': 'Upper-band optical flow is a camera proxy, without camera calibration'}
    return result


def edge_cues(image, invalid):
    band = cv2.dilate(invalid.astype('uint8'), np.ones((17, 17), np.uint8)).astype(bool) & ~invalid
    inner = cv2.dilate(invalid.astype('uint8'), np.ones((3, 3), np.uint8)).astype(bool)
    edge = cv2.Canny(gray(image).astype('uint8'), 30, 82)
    edge[~band | inner] = 0
    lines = cv2.HoughLinesP(edge, 1, np.pi/180, 6, minLineLength=5, maxLineGap=2)
    segments = []
    for line in ([] if lines is None else lines[:30]):
        x, y, q, w = map(int, line.ravel())
        orientation = (math.degrees(math.atan2(w-y, q-x))+90)%180-90
        segments.append({'segment': [x,y,q,w], 'degrees': orientation,
                         'length': math.hypot(q-x,w-y)})
    center, support = warm_component(image, invalid)
    colors = {}
    for kind, selected in [('warm foreground proxy', band & support), ('remaining band', band & ~support)]:
        if selected.any():
            pixels = image[selected]
            colors[kind] = {'median_rgb': np.median(pixels, axis=0).tolist(),
                            'rgb_iqr': (np.percentile(pixels,75,axis=0)-np.percentile(pixels,25,axis=0)).tolist(),
                            'pixels': int(selected.sum())}
    return {'segments': segments, 'band_colors': colors, 'foreground_center': center,
            'limits': 'Observed segments stop at the boundary. Warm support is not a complete object segmentation.'}, edge


def correspondence(target, ref, target_mask, ref_mask, dx, dy, same_scene):
    """Test an externally proposed translation against mutually visible context."""
    if not same_scene:
        return {'state': 'rejected scene', 'usable': False}
    if dx is None or not target_mask.any():
        return {'state': 'alignment unavailable', 'usable': False,
                'limit': 'An unmasked reference alone does not establish correspondence'}
    h, w = target_mask.shape
    transform = np.float32([[1, 0, dx], [0, 1, dy]])
    def warp(image):
        return cv2.warpAffine(image, transform, (w, h), flags=cv2.INTER_NEAREST)

    support = warp((~ref_mask).astype('uint8')).astype(bool)
    overlap = support & target_mask
    band = cv2.dilate(target_mask.astype('uint8'), np.ones((15,15), np.uint8)).astype(bool) & ~target_mask
    comparable = support & band
    projected = warp(ref)
    error = float(np.mean(np.abs(projected[comparable].astype(float)-target[comparable]))) if comparable.any() else None
    _, foreground = warm_component(ref, ref_mask)
    fg = int((warp(foreground.astype('uint8')).astype(bool) & overlap).sum())
    coverage = float(overlap.sum()/target_mask.sum())
    usable = coverage >= .9 and fg >= 8 and comparable.sum() >= 30 and error is not None and error < 24
    return {'state': 'candidate' if usable else 'uncertain', 'usable': bool(usable), 'dx': dx, 'dy': dy,
            'unmasked_coverage': coverage, 'projected_warm_pixels': fg,
            'visible_context_rgb_mae': error, 'visible_context_pixels': int(comparable.sum()),
            'limit': 'Translation and palette agreement are proxies. Occluded geometry is not observed in the target.'}


def local_features(target, reference, target_mask, ref_mask, dx=None, dy=None):
    """Diagnose whether ordinary local keypoints support the proposed alignment."""
    detector = cv2.ORB_create(nfeatures=400, edgeThreshold=10, fastThreshold=12)
    band = cv2.dilate(target_mask.astype('uint8'), np.ones((41, 41), np.uint8))
    band[target_mask] = 0
    keys_a, desc_a = detector.detectAndCompute(gray(target), 255*band)
    keys_b, desc_b = detector.detectAndCompute(gray(reference), 255*(~ref_mask).astype('uint8'))
    matches = []
    if desc_a is not None and desc_b is not None and len(desc_b) >= 2:
        for pair in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(desc_a, desc_b, k=2):
            if len(pair) == 2 and pair[0].distance < .75*pair[1].distance:
                matches.append(pair[0])
    residuals = []
    if dx is not None:
        for match in matches:
            x, y = keys_a[match.queryIdx].pt
            q, w = keys_b[match.trainIdx].pt
            residuals.append(math.hypot(x-q-dx, y-w-dy))
    return {'target_keypoints': len(keys_a), 'reference_keypoints': len(keys_b),
            'ratio_test_matches': len(matches), 'translation_inliers_3px': sum(x <= 3 for x in residuals),
            'limit': 'Sparse/repeated texture can defeat keypoint matching; this is a diagnostic, not an acceptance gate'}
