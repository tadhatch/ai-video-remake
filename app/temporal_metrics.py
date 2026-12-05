"""CPU-only pair metrics. Motion compensation is used solely for measurement."""
from dataclasses import dataclass
from fractions import Fraction

import cv2
import numpy as np


@dataclass(frozen=True)
class MotionOptions:
    edge: int = 480
    flow: bool = True
    min_local_confidence: float = 0.4
    scene_histogram: float = 0.48
    scene_rgb: float = 32.0
    boundary: int = 3

    def __post_init__(self):
        if self.edge < 16 or self.boundary < 1:
            raise ValueError('Analysis edge must be at least 16 and boundary radius at least 1')
        if not 0 < self.min_local_confidence <= 1 or not 0 < self.scene_histogram <= 1:
            raise ValueError('Confidence and scene histogram thresholds must be in (0, 1]')
        if not 0 < self.scene_rgb <= 255:
            raise ValueError('Scene RGB threshold must be in (0, 255]')


@dataclass
class Sample:
    index: int
    pts: Fraction
    repaired: bool
    original: np.ndarray
    assembled: np.ndarray
    mask: np.ndarray
    truth: np.ndarray = None


def analysis_size(width, height, edge):
    scale = min(1.0, edge / max(width, height))
    return max(1, round(width * scale)), max(1, round(height * scale))


def reduce_sample(sample, size):
    if sample.original.shape[1::-1] == size:
        return sample
    resize = lambda array: cv2.resize(array, size, interpolation=cv2.INTER_AREA)
    return Sample(sample.index, sample.pts, sample.repaired, resize(sample.original), resize(sample.assembled),
                  resize(sample.mask.astype(np.float32)) > 0, resize(sample.truth) if sample.truth is not None else None)


def gray(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def average(array, selected=None):
    values = array if selected is None else array[selected]
    return round(float(values.mean()), 5) if values.size else None


def delta(before, after):
    return after.astype(np.float32) - before.astype(np.float32)


def scene_scores(before, after):
    # Compare empirical joint RGB distributions and require a simultaneous spatial change.
    def hist(array):
        levels = array.astype(np.int32) // 32
        h = np.bincount((levels[..., 0]*64+levels[..., 1]*8+levels[..., 2]).ravel(), minlength=512)
        return h / h.sum()
    histogram = np.sqrt(max(0.0, 1 - np.sqrt(hist(before) * hist(after)).sum()))
    return float(histogram), average(np.abs(delta(before, after)))


def remap(values, map_x, map_y, interpolation=cv2.INTER_LINEAR):
    return cv2.remap(values, map_x, map_y, interpolation, borderMode=cv2.BORDER_REPLICATE)


def motion_map(before, after):
    previous, current = gray(before), gray(after)
    current_height, current_width = current.shape
    arguments = (None, 0.5, 3, 19, 4, 5, 1.2, 0)
    forward = cv2.calcOpticalFlowFarneback(previous, current, *arguments)
    backward = cv2.calcOpticalFlowFarneback(current, previous, *arguments)
    yy, xx = np.mgrid[:current_height, :current_width].astype(np.float32)
    map_x, map_y = xx + backward[..., 0], yy + backward[..., 1]
    inside = (map_x >= 0) & (map_x <= current_width - 1) & (map_y >= 0) & (map_y <= current_height - 1)
    magnitude = np.linalg.norm(backward, axis=2)
    error = np.linalg.norm(backward + remap(forward, map_x, map_y), axis=2)
    consistent = np.isfinite(error) & (error <= 1.0 + 0.08 * magnitude)
    texture = cv2.boxFilter(np.abs(cv2.Laplacian(current, cv2.CV_32F)), -1, (7, 7)) >= 1.8
    photometric = delta(remap(previous, map_x, map_y), current)
    light_shift = np.median(photometric[inside & consistent]) if np.any(inside & consistent) else 0
    photometric_ok = np.abs(photometric - light_shift) <= 24
    valid = inside & consistent & texture & photometric_ok
    return map_x, map_y, valid, {
        'reliable_fraction': average(valid), 'out_of_view_fraction': average(~inside),
        'inconsistent_fraction': average(inside & ~consistent), 'low_texture_fraction': average(~texture),
        'photometric_outlier_fraction': average(inside & consistent & ~photometric_ok),
        'median_displacement_pixels': round(float(np.median(magnitude[valid])), 5) if valid.any() else None,
        'estimated_luma_shift': round(float(light_shift), 5),
    }


def lab_and_edge(rgb):
    lab = cv2.cvtColor(rgb.astype(np.float32)/255, cv2.COLOR_RGB2Lab)
    luminance = lab[..., 0]
    edge = cv2.magnitude(cv2.Sobel(luminance, cv2.CV_32F, 1, 0, scale=1/8),
                         cv2.Sobel(luminance, cv2.CV_32F, 0, 1, scale=1/8))
    return lab, edge


def measures(before, after, baseline_before, baseline_after, region, boundary, valid, warp):
    # Derive gradients before remapping so the flow field does not manufacture edges.
    images = [before, after, baseline_before, baseline_after]
    labs, edges = zip(*(lab_and_edge(image) for image in images))
    before_rgb, base_rgb = warp(before), warp(baseline_before)
    difference = delta(before_rgb, after)
    baseline = delta(base_rgb, baseline_after)
    excess = np.abs(difference - baseline)
    lab_excess = delta(warp(labs[0]), labs[1]) - delta(warp(labs[2]), labs[3])
    edge_excess = np.abs(delta(warp(edges[0]), edges[1]) - delta(warp(edges[2]), edges[3]))
    local = valid & region
    border = valid & boundary
    return {'assembled_frame_difference': average(np.abs(difference), valid),
            'reference_frame_difference': average(np.abs(baseline), valid),
            'temporal_rgb_error': average(excess, valid),
            'masked_assembled_difference': average(np.abs(difference), local),
            'masked_reference_difference': average(np.abs(baseline), local),
            'masked_rgb_error': average(excess, local),
            'local_color_discontinuity': average(np.linalg.norm(lab_excess[..., 1:], axis=2), local),
            'local_luminance_discontinuity': average(np.abs(lab_excess[..., 0]), local),
            'local_edge_discontinuity': average(edge_excess, local),
            'boundary_rgb_error': average(excess, border),
            'boundary_edge_error': average(edge_excess, border)}, excess


def mask_boundary(region, radius):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius*2+1, radius*2+1))
    binary = region.astype(np.uint8)
    return cv2.dilate(binary, kernel).astype(bool) & ~cv2.erode(binary, kernel).astype(bool)


def spatial(sample):
    if sample.truth is None:
        return None
    return {'original_masked_mae': average(np.abs(delta(sample.truth, sample.original)), sample.mask),
            'assembled_masked_mae': average(np.abs(delta(sample.truth, sample.assembled)), sample.mask)}


def measure_pair(previous, current, options):
    elapsed = current.pts - previous.pts
    if elapsed <= 0:
        raise ValueError('Diagnostic timestamps must increase')
    both_truth = previous.truth is not None and current.truth is not None
    before_ref = previous.truth if both_truth else previous.original
    after_ref = current.truth if both_truth else current.original
    before_name = 'repaired' if previous.repaired else 'original'
    after_name = 'repaired' if current.repaired else 'original'
    known = current if current.repaired else previous
    if previous.repaired and current.repaired and both_truth:
        before_spatial = spatial(previous)['assembled_masked_mae'] or 0
        after_spatial = spatial(current)['assembled_masked_mae'] or 0
        if before_spatial > after_spatial:
            known = previous
    histogram, cut_rgb = scene_scores(before_ref, after_ref)
    cut = histogram >= options.scene_histogram and cut_rgb >= options.scene_rgb
    record = {'previous_index': previous.index, 'frame_index': current.index, 'previous_pts': str(previous.pts),
              'pts': str(current.pts), 'interval': str(elapsed), 'interval_seconds': float(elapsed),
              'transition': f'{before_name} to {after_name}', 'suspect_index': known.index,
              'suspect_pts': str(known.pts), 'reference': 'ground truth' if both_truth else 'original',
              'scene_cut': cut, 'scene_histogram_distance': round(histogram, 5), 'scene_rgb_change': cut_rgb,
              'spatial_previous': spatial(previous), 'spatial_current': spatial(current),
              'raw': None, 'compensated': None, 'confidence': None, 'score': None,
              'score_per_second': None, 'score_basis': 'excluded scene cut' if cut else None}
    if cut:
        return record, None
    region = previous.mask | current.mask
    raw, raw_heat = measures(previous.assembled, current.assembled, before_ref, after_ref,
                             region, mask_boundary(region, options.boundary), np.ones_like(region),
                             lambda image: image)
    original_change = np.abs(delta(previous.original, current.original))
    raw.update(original_frame_difference=average(original_change),
               masked_original_difference=average(original_change, region))
    record['raw'] = raw
    picture = {'region': region, 'raw_heat': raw_heat, 'motion_heat': None, 'valid': None, 'aligned': None}
    selected, basis = raw, 'raw'
    if options.flow and min(region.shape) >= 8:
        x, y, valid, confidence = motion_map(before_ref, after_ref)
        warp = lambda image: remap(image, x, y)
        aligned_region = remap(previous.mask.astype(np.uint8), x, y, cv2.INTER_NEAREST).astype(bool) | current.mask
        confidence['local_reliable_fraction'] = average(valid, aligned_region)
        confidence['local_reliable_pixels'] = int(np.count_nonzero(valid & aligned_region))
        compensated, heat = measures(previous.assembled, current.assembled, before_ref, after_ref, aligned_region,
                                     mask_boundary(aligned_region, options.boundary), valid, warp)
        original_change = np.abs(delta(warp(previous.original), current.original))
        compensated.update(original_frame_difference=average(original_change, valid),
                           masked_original_difference=average(original_change, valid & aligned_region))
        record.update(compensated=compensated, confidence=confidence)
        picture.update(motion_heat=heat, valid=valid, aligned=warp(previous.assembled),
                       region=aligned_region | region)
        if ((confidence['local_reliable_fraction'] or 0) >= options.min_local_confidence
                and confidence['local_reliable_pixels'] >= 12):
            selected, basis = compensated, 'motion compensated'
        else:
            basis = 'raw fallback: insufficient local motion confidence'
    elif options.flow:
        basis = 'raw fallback: analysis dimensions too small for optical flow'
    if selected['masked_rgb_error'] is not None:
        score = (0.5 * selected['local_color_discontinuity'] + 0.3 * selected['local_luminance_discontinuity']
                 + 0.2 * selected['local_edge_discontinuity'])
        record.update(score=round(score, 5), score_per_second=round(score / float(elapsed), 5), score_basis=basis)
    return record, picture
