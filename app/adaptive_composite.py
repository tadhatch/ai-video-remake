"""Experimental mask-authorized spatial and temporal correction, CPU only."""
from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from app.inpaint import validate_output
from app.postprocess import lab, reference_context, rgb, run_method
from app.temporal_metrics import MotionOptions, lab_and_edge, motion_map, scene_scores


METHODS = ('raw', 'poisson', 'band-2', 'band-6', 'band-relative', 'band-color',
           'edge-aware', 'adaptive-poisson', 'combined', 'combined-fixed',
           'combined-smooth', 'combined-motion', 'diagnostic-choice')


@dataclass
class Correction:
    values: np.ndarray
    maps: dict
    details: dict


def bands(mask, distance):
    count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=4)
    widths = np.zeros(count, np.float32)
    np.maximum.at(widths, labels.ravel(), distance.ravel())
    widths = np.clip(widths*.6, 1.5, 8)
    return widths[labels]


def taper(distance, width):
    x = np.clip((distance-1)/width, 0, 1)
    return (1-x)**2*(1+2*x)


def screened(residual, raw_lab, mask, boundary, protection):
    y, x = np.where(mask)
    view = np.s_[y.min():y.max()+1, x.min():x.max()+1]
    area = mask[view]
    fixed = boundary[view]
    signal = raw_lab[view]
    guide = protection[view]
    value = np.zeros_like(signal)
    value[fixed] = residual[view][fixed]*(1-.65*guide[fixed,None])
    screening = .45 + 3.2*guide
    padded_signal = np.pad(signal, ((1,1), (1,1), (0,0)), mode='edge')
    padded_mask = np.pad(area, 1)
    h,w = area.shape
    shifts = [(slice(a, a+h), slice(b, b+w)) for a,b in ((0,1),(2,1),(1,0),(1,2))]
    conductance = [(np.exp(-np.linalg.norm(signal-padded_signal[s], axis=2)/12)*padded_mask[s])
                   for s in shifts]
    denominator = screening.copy()
    for weight in conductance:
        denominator += weight
    interior = area & ~fixed
    for _ in range(32 if interior.any() else 0):
        padded = np.pad(value, ((1,1),(1,1),(0,0)))
        total = sum(padded[s]*weight[...,None] for s, weight in zip(shifts, conductance))
        value[interior] = (total / denominator[...,None])[interior]
    correction = np.zeros_like(residual)
    correction[view] = value
    screen_map = np.zeros_like(mask, dtype=np.float32)
    screen_map[view] = screening*area
    return correction, screen_map


def diagnose(residual, boundary, protection, mask, distance):
    samples = residual[boundary]
    seam = float(np.median(np.linalg.norm(samples, axis=1)))
    shift = np.median(samples, axis=0)
    spread = float(np.median(np.linalg.norm(samples-shift, axis=1)))
    protected = float((protection[mask] > .5).mean())
    if seam < 5:
        choice, reason = 'raw', 'small median seam residual'
    elif spread < 7:
        choice, reason = 'band-color', 'consistent local Lab offset'
    elif protected > .35:
        choice, reason = 'edge-aware', 'strong generated gradients'
    elif distance.max() <= 2:
        choice, reason = 'band-relative', 'shallow mask with little core'
    elif seam > 22 and protected < .12:
        choice, reason = 'adaptive-poisson', 'large residual with limited strong gradients'
    else:
        choice, reason = 'combined', 'mixed seam residuals'
    return {'choice': choice, 'reason': reason, 'lab_seam': seam, 'lab_residual_spread': spread,
            'strong_gradient_fraction': protected}


def spatial_variants(source, raw, approved):
    validate_output(source, approved, raw)
    mask = np.asarray(approved) != 0
    raw_rgb = np.asarray(raw.convert('RGB'))
    zeros = np.zeros(raw_rgb.shape, np.float32)
    empty = np.zeros(mask.shape, np.float32)
    base = Correction(zeros, {'weight': empty}, {'state': 'raw'})
    variants = {'raw': base}
    effective = tuple(m for m in METHODS if m not in ('raw','combined-smooth','combined-motion'))
    if not mask.any() or mask.all():
        state = 'empty-mask' if not mask.any() else 'insufficient-context'
        return {method: Correction(zeros, {'weight': empty}, {'state': state})
                for method in ('raw', *effective)}
    reference = reference_context(mask, 1.5, 1)
    if reference is None:
        return {method: Correction(zeros, {'weight': empty}, {'state': 'insufficient-context'})
                for method in ('raw', *effective)}
    distance, boundary, _, iy, ix, samples = reference
    raw_lab = lab(raw_rgb)
    known = lab(np.asarray(source.convert('RGB')))[iy,ix]
    residual = known-raw_lab
    clipped = np.clip(residual, -20, 20).astype(np.float32)
    _, edge = lab_and_edge(raw_rgb)
    protection = np.clip((edge-2)/13, 0, 1).astype(np.float32)
    width = bands(mask, distance)
    adaptive = taper(distance, width)*mask
    local_shift = np.zeros_like(residual)
    # Independent components keep unrelated boundary colors from mixing.
    count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=4)
    for component in range(1, count):
        area = labels == component
        per_component = residual[boundary & area]
        if len(per_component):
            local_shift[area] = np.clip(np.median(per_component, axis=0), -14, 14)

    def build(name, change, weights, extra_seconds=0, **maps):
        began = perf_counter()
        result = rgb(raw_lab+change)
        values = np.zeros_like(zeros)
        active = (weights > 0) & mask
        values[active] = result[active].astype(np.float32)-raw_rgb[active]
        variants[name] = Correction(values, {'weight': weights.astype(np.float32), **maps},
                                    {'state': 'completed', 'valid_context_samples': samples,
                                     'variant_seconds': extra_seconds+perf_counter()-began})

    started = perf_counter()
    full, receipt = run_method('poisson', source, raw, approved)
    variants['poisson'] = Correction(np.asarray(full.convert('RGB')).astype(np.float32)-raw_rgb,
                                     {'weight': mask.astype(np.float32)},
                                     {**receipt,'variant_seconds': perf_counter()-started})
    for name, weights in (('band-2', taper(distance,2)*mask), ('band-6', taper(distance,6)*mask),
                          ('band-relative', adaptive)):
        build(name, clipped*weights[...,None]*.65, weights*.65)
    build('band-color', local_shift*adaptive[...,None]*.8, adaptive*.8)
    guard = 1-.8*protection
    weight = adaptive*guard*.75
    build('edge-aware', clipped*weight[...,None], weight, protection=protection)
    started = perf_counter()
    change, screen = screened(clipped*.8, raw_lab, mask, boundary, protection)
    build('adaptive-poisson', change, mask.astype(np.float32), extra_seconds=perf_counter()-started,
          screening=screen, protection=protection)
    for name, weights in (('combined', adaptive), ('combined-fixed', taper(distance,4)*mask)):
        gate = weights*guard
        build(name, (.3*clipped+.45*local_shift)*gate[...,None], gate*.75, protection=protection)
    recommendation = diagnose(residual,boundary,protection,mask,distance)
    selected = variants[recommendation['choice']]
    variants['diagnostic-choice'] = Correction(selected.values, selected.maps,
                                                {**selected.details, **recommendation})
    return variants


def temporal_pair(previous_source, source, previous_mask, mask, cut=False, *, previous_raw=None, raw=None):
    if cut or not previous_mask.any() or not mask.any():
        return None, 'scene cut' if cut else 'empty-mask transition'
    options = MotionOptions()
    hist, delta = scene_scores(previous_source, source)
    if hist >= options.scene_histogram and delta >= options.scene_rgb:
        return None, 'detected scene cut'
    mx, my, valid, _ = motion_map(previous_source, source)
    # Exclude flow estimates that depend on untrusted, masked source pixels.
    near = cv2.dilate(mask.astype(np.uint8), np.ones((7,7),np.uint8)).astype(bool) & ~mask
    old_context = cv2.remap(previous_mask.astype(np.uint8), mx, my, cv2.INTER_NEAREST) == 0
    context = near & valid & old_context
    if np.count_nonzero(context) < 12 or context.sum()/max(1, near.sum()) < .4:
        return None, 'insufficient unmasked flow context'
    yy, xx = np.mgrid[:mask.shape[0], :mask.shape[1]]
    dx, dy = mx-xx, my-yy
    vx, vy = np.median(dx[context]), np.median(dy[context])
    if np.median(np.hypot(dx[context]-vx, dy[context]-vy)) > 1.0:
        return None, 'ambiguous boundary motion'
    xmap, ymap = (np.float32(xx+vx), np.float32(yy+vy))
    mapped = cv2.remap(previous_mask.astype(np.uint8), xmap, ymap, cv2.INTER_NEAREST).astype(bool)
    inside = (xmap >= 0) & (ymap >= 0) & (xmap <= mask.shape[1]-1) & (ymap <= mask.shape[0]-1)
    if (mapped & mask & inside).sum()/mask.sum() < .6:
        return None, 'unreliable mask correspondence'
    if previous_raw is None or raw is None:
        return None, 'no reconstructed geometry for occlusion check'
    before = cv2.remap(previous_raw, xmap, ymap, cv2.INTER_LINEAR).astype(np.float32)
    after = raw.astype(np.float32)
    _, before_edge = lab_and_edge(before.astype(np.uint8))
    _, after_edge = lab_and_edge(raw)
    geometry_ok = ((np.linalg.norm(before-after, axis=2) < 24)
                   & (np.abs(before_edge-after_edge) < 6))
    reliable = mapped & mask & inside & geometry_ok
    if reliable.sum()/mask.sum() < .4:
        return None, 'generated geometry differs or may be occluded'
    return (xmap, ymap, reliable, float(np.hypot(vx,vy))), 'boundary translation and local geometry agreement'


def stabilize(current, previous, pair, reason, mode):
    alpha = np.zeros(current.maps['weight'].shape, np.float32)
    values = current.values.copy()
    if previous is not None and pair is not None and (mode == 'combined-motion' or pair[3] <= .5):
        mx,my,valid,_ = pair
        if mode == 'combined-motion':
            prior = cv2.remap(previous.values, mx, my, cv2.INTER_LINEAR)
            prior_weight = cv2.remap(previous.maps['weight'], mx, my, cv2.INTER_LINEAR)
        else:
            prior, prior_weight = previous.values, previous.maps['weight']
        difference = np.max(np.abs(prior-current.values), axis=2)
        blend = valid & (difference <= 12) & (prior_weight > 0) & (current.maps['weight'] > 0)
        alpha[blend] = .35
        values[blend] += alpha[blend,None]*(prior[blend]-values[blend])
    return Correction(values, {**current.maps,'temporal_weight': alpha},
                      {**current.details,'temporal_reason': reason,'propagated_pixels': int(np.count_nonzero(alpha))})


def apply(source, raw, approved, correction):
    values = np.asarray(raw.convert('RGB')).astype(np.float32)
    adjusted = Image.fromarray(np.rint(np.clip(values+correction.values,0,255)).astype(np.uint8))
    if source.mode == 'RGBA':
        adjusted.putalpha(raw.getchannel('A'))
    output = Image.composite(adjusted, source, approved)
    validate_output(source, approved, output)
    return output
