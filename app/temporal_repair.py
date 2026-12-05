"""Conservative two-sided temporal correction of saved, approved repairs."""
import math
from dataclasses import asdict, dataclass
from fractions import Fraction

import cv2
import numpy as np
import yaml
from PIL import Image

from .postprocess import TEMPORAL_METHODS as METHODS, lab, rgb
from .temporal_metrics import motion_map, remap, scene_scores



@dataclass(frozen=True)
class Options:
    max_gap_seconds: float = .20
    min_anchor_fraction: float = .50
    min_region_fraction: float = .35
    min_anchor_pixels: int = 24
    anchor_radius: int = 10
    max_flow_spread: float = 1.
    max_reference_delta: float = 18.
    max_target_anchor_delta: float = 16.
    strength: float = .85
    max_color_shift: float = 30.
    scene_histogram: float = .48
    scene_rgb: float = 32.

    def __post_init__(self):
        limits = {'max_gap_seconds': 2, 'min_anchor_fraction': 1, 'min_region_fraction': 1,
                  'max_flow_spread': 10, 'max_reference_delta': 100, 'max_target_anchor_delta': 100,
                  'strength': 1, 'max_color_shift': 100, 'scene_histogram': 1, 'scene_rgb': 255}
        for key, limit in limits.items():
            value = getattr(self, key)
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= limit:
                raise ValueError(f'Invalid temporal option {key}')
        for key, limit in [('min_anchor_pixels', 100000), ('anchor_radius', 64)]:
            value = getattr(self, key)
            if type(value) is not int or not 1 <= value <= limit:
                raise ValueError(f'Invalid temporal option {key}')


def options(data=None):
    if data is None:
        data = {}
    if not isinstance(data, dict) or not set(data) <= set(Options.__dataclass_fields__):
        raise ValueError('Invalid temporal configuration keys')
    return Options(**data)


def load_options(path):
    return options(yaml.safe_load(path.read_text()) if path.is_file() else None)


@dataclass
class Sample:
    pixels: np.ndarray
    mask: np.ndarray
    pts: Fraction
    identity: dict
    opaque: np.ndarray = None


def source_sample(source, mask, pts, identity):
    opaque = np.asarray(source.getchannel('A')) == 255 if source.mode == 'RGBA' else None
    return Sample(np.asarray(source.convert('RGB')), np.asarray(mask.convert('L')) != 0, pts, identity, opaque)


def align(target, neighbor, region, ring, config, measured):
    map_x, map_y, valid, stats = measured
    # Reject samples whose bilinear footprint touches a damaged pixel.
    trusted = ~neighbor.mask
    if neighbor.opaque is not None:
        trusted &= neighbor.opaque
    valid = valid & (remap(trusted.astype(np.float32), map_x, map_y) >= .99999)
    anchors = ring & valid
    coverage = float(anchors.sum()/max(1, ring.sum()))
    evidence = {'anchor_reliable_fraction': coverage, 'anchor_pixels': int(anchors.sum()), **stats}
    if anchors.sum() < config.min_anchor_pixels or coverage < config.min_anchor_fraction:
        return None, {**evidence, 'reason': 'insufficient reliable undamaged anchors'}
    yy, xx = np.indices(region.shape, dtype=np.float32)
    dx, dy = map_x-xx, map_y-yy
    offsets = np.column_stack((dx[anchors], dy[anchors]))
    shift = np.median(offsets, axis=0)
    spread = float(np.quantile(np.linalg.norm(offsets-shift, axis=1), .75))
    evidence.update(translation=shift.tolist(), flow_spread=spread)
    if spread > config.max_flow_spread:
        return None, {**evidence, 'reason': 'motion is inconsistent around the repair'}
    x, y = xx+shift[0], yy+shift[1]
    height, width = region.shape
    in_bounds = (x >= 0) & (x <= width-1) & (y >= 0) & (y <= height-1)
    eligible = in_bounds & (remap(trusted.astype(np.float32), x, y) >= .99999)
    warped, current = lab(remap(neighbor.pixels, x, y)), lab(target.pixels)
    stable = anchors & eligible
    if stable.sum() < config.min_anchor_pixels:
        return None, {**evidence, 'reason': 'translated anchors touch invalid reference pixels'}
    offset = np.median(current[stable]-warped[stable], axis=0)
    warped += offset
    residual = np.linalg.norm(current[stable]-warped[stable], axis=1)
    if np.quantile(residual, .75) > config.max_target_anchor_delta:
        return None, {**evidence, 'reason': 'translated anchors disagree photometrically'}
    return (warped, eligible, coverage), evidence


def process(method, base, target, neighbors, config):
    if method not in METHODS:
        raise ValueError('Unknown temporal repair method')
    mask = target.mask
    _, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    regions = list(range(1, int(labels.max())+1))
    report = {'regions': [], 'accepted_pixels': 0, 'mask_pixels': int(mask.sum())}
    confidence = np.zeros(mask.shape, np.uint8)
    if not regions:
        return base.copy(), report, confidence
    reason = None
    usable = []
    comparisons = []
    if min(mask.shape) < 16:
        reason = 'frame too small for optical flow'
    elif len(neighbors) != 2:
        reason = 'requires verified frames on both sides'
    elif not (neighbors[0].pts < target.pts < neighbors[1].pts):
        reason = 'neighbor timestamps do not bracket target'
    else:
        for neighbor in neighbors:
            interval = abs(neighbor.pts-target.pts)
            histogram, change = scene_scores(neighbor.pixels, target.pixels)
            comparisons.append({'interval_seconds': float(interval), 'scene_histogram': histogram, 'scene_rgb': change})
            if interval > config.max_gap_seconds:
                reason = 'neighbor timestamp gap exceeds limit'
                break
            if histogram >= config.scene_histogram and change >= config.scene_rgb:
                reason = 'scene cut'
                break
            usable.append(neighbor)
    report['comparisons'] = comparisons
    if reason:
        report['regions'] = [{'label': label, 'state': 'rejected', 'reason': reason} for label in regions]
        return base.copy(), report, confidence
    measured = [motion_map(neighbor.pixels, target.pixels) for neighbor in usable]
    original = np.asarray(base.convert('RGB'))
    working = lab(original)
    changed = np.zeros_like(mask)
    kernel_size = config.anchor_radius * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    for label in regions:
        region = labels == label
        ring = cv2.dilate(region.astype(np.uint8), kernel).astype(bool) & ~mask
        if target.opaque is not None:
            ring &= target.opaque
        references, evidence = zip(*(align(target, neighbor, region, ring, config, flow)
                                      for neighbor, flow in zip(usable, measured)))
        entry = {'label': label, 'neighbors': evidence, 'state': 'rejected'}
        report['regions'].append(entry)
        if any(reference is None for reference in references):
            entry['reason'] = next(item['reason'] for item in evidence if 'reason' in item)
            continue
        left, right = references
        disagreement = np.linalg.norm(left[0]-right[0], axis=2)
        consistent = region & left[1] & right[1] & (disagreement < config.max_reference_delta)
        weights = np.clip(1-disagreement/config.max_reference_delta, 0, 1)*min(left[2], right[2])
        confidence[region] = np.where(consistent, np.rint(weights*255), 0)[region].astype(np.uint8)
        fraction = float(consistent.sum()/region.sum())
        entry.update(eligible_fraction=fraction, invalid_reference_pixels=int((region & ~(left[1] & right[1])).sum()),
                     disagreement_pixels=int((region & left[1] & right[1] & ~consistent).sum()))
        if fraction < config.min_region_fraction:
            entry['reason'] = 'too few mutually consistent and unoccluded reference pixels'
            continue
        # Prefer the temporally closer observation; agreement still requires both.
        chosen = min(zip(usable, references), key=lambda item: abs(item[0].pts-target.pts))[1][0]
        weight = weights[consistent, None] * config.strength
        if method == 'temporal-color':
            difference = np.clip(np.median(chosen[consistent]-working[consistent], axis=0),
                                 -config.max_color_shift, config.max_color_shift)
            working[consistent] += weight*difference
            entry['lab_shift'] = difference.tolist()
        else:
            working[consistent] += weight*(chosen[consistent]-working[consistent])
        changed |= consistent
        entry.update(state='accepted', reason='two valid motion-aligned observations agree',
                     accepted_pixels=int(consistent.sum()))
    output = original.copy()
    output[changed] = rgb(working)[changed]
    result = Image.fromarray(output)
    if base.mode == 'RGBA':
        result.putalpha(base.getchannel('A'))
    report['accepted_pixels'] = int(changed.sum())
    return result, report, confidence
