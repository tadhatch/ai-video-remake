"""Shared CPU photometric corrections for published long-video frames."""
import cv2
import numpy as np
from PIL import Image

from .adaptive_composite import bands, taper
from .overlap_diagnostics import preservation
from .postprocess import reference_context, rgb, run_method
from .temporal_metrics import lab_and_edge, motion_map, remap

ALGORITHM_VERSION = 1

VARIANTS = {'V0': 'Raw', 'V1': 'Bounded L*', 'V2': 'Bounded Lab', 'V3': 'Relative band',
            'V4': 'Bounded Lab + relative band', 'V5': 'Screened Poisson'}
LIMITS = np.array([5, 3, 3], np.float32)
MIN_SAMPLES = 16


def fit_residual(values, *, channels=(0, 1, 2), diagnostics=None):
    """Conservative channel offset with explicit rejection evidence."""
    evidence = diagnostics if diagnostics is not None else {}
    evidence.update(inlier_count=0, inlier_fraction=0.0, estimated_lab_offset=None,
                    attenuated_lab_offset=None, capped_lab_offset=None)
    if not len(values):
        evidence['reason'] = 'no trusted boundary samples'
        return None
    median = np.median(values, axis=0)
    error = np.abs(values - median)
    inliers = np.all((error <= (5, 4, 4))[:, channels], axis=1)
    estimate = np.zeros(3, np.float32)
    estimate[list(channels)] = np.median(values[inliers][:, channels], axis=0) if inliers.any() else median[list(channels)]
    attenuated = estimate * .75
    capped = np.clip(attenuated, -LIMITS, LIMITS)
    evidence.update(inlier_count=int(inliers.sum()), inlier_fraction=float(inliers.mean()),
                    estimated_lab_offset=estimate.tolist(), attenuated_lab_offset=attenuated.tolist(),
                    capped_lab_offset=capped.tolist(), rejected_fit_outliers=int((~inliers).sum()))
    if inliers.sum() < MIN_SAMPLES:
        evidence['reason'] = 'too few inliers'
    elif inliers.mean() < .7:
        evidence['reason'] = 'inlier fraction below 70%'
    elif np.any(np.abs(median[list(channels)]) > np.array([18, 12, 12])[list(channels)]):
        evidence['reason'] = 'median exceeds fit safety limits'
    else:
        evidence['reason'] = 'robust fit accepted'
        return capped
    return None


def neighbor_reference(source, raw, mask, neighbor, neighbor_mask):
    """Estimate a local translation using only supported unmasked neighborhoods."""
    kernel = np.ones((25, 25), np.uint8)

    def safe(image, holes):
        if not holes.any():
            return image
        return cv2.inpaint(image, holes.astype(np.uint8), 3, cv2.INPAINT_TELEA)

    x, y, valid, _ = motion_map(safe(neighbor, neighbor_mask), safe(source, mask))
    expanded = cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)
    ring = cv2.dilate(mask.astype(np.uint8), np.ones((63, 63), np.uint8)).astype(bool) & ~expanded
    invalid_neighbor = cv2.dilate(neighbor_mask.astype(np.uint8), kernel)
    context = ring & valid & (remap(invalid_neighbor, x, y, cv2.INTER_NEAREST) == 0)
    if context.sum() < 24 or context.sum() / max(1, ring.sum()) < .35:
        return None, 'insufficient unmasked flow confidence'
    yy, xx = np.mgrid[:mask.shape[0], :mask.shape[1]]
    dx, dy = x - xx, y - yy
    vx, vy = np.median(dx[context]), np.median(dy[context])
    if np.quantile(np.hypot(dx[context]-vx, dy[context]-vy), .8) > .8:
        return None, 'inconsistent local translation'
    tx, ty = np.float32(xx + vx), np.float32(yy + vy)
    within = (tx >= 0) & (tx < mask.shape[1]-1) & (ty >= 0) & (ty < mask.shape[0]-1)
    available = within & (remap(cv2.dilate(neighbor_mask.astype(np.uint8), np.ones((5, 5), np.uint8)),
                               tx, ty, cv2.INTER_NEAREST) == 0)
    aligned = remap(neighbor, tx, ty)
    if (context & available).sum() < 24 or np.median(np.abs(
            aligned[context & available].astype(float) - source[context & available])) > 9:
        return None, 'unreliable unmasked correspondence'
    target_lab, target_edge = lab_and_edge(raw)
    aligned_lab, aligned_edge = lab_and_edge(aligned)
    residual = aligned_lab - target_lab
    usable = (mask & available & (target_edge < 3) & (aligned_edge < 3)
              & (np.linalg.norm(residual, axis=2) < 19))
    if usable.sum() / mask.sum() < .35:
        return None, 'occlusion or generated structure disagreement'
    offset = fit_residual(residual[usable])
    if offset is None:
        return None, 'inconsistent aligned photometry'
    return offset, 'aligned unmasked neighbor'


def corrections(source, raw, mask, neighbors=(), *, experimental=False):
    """Fit from source and candidates only. There is no truth input to this API."""
    preservation(source, raw, mask)
    variants = {key: raw.copy() for key in VARIANTS}
    decisions = {key: {'status': 'baseline' if key == 'V0' else 'refused', 'reason': 'published raw baseline'}
                 for key in VARIANTS}
    receipt = {'state': 'clean skip' if not mask.any() else 'evaluated', 'variants': decisions,
               'boundary_sample_count': 0, 'trusted_samples': 0, 'rejected_samples': 0,
               'rejection_reasons': {}, 'fits': {}, 'motion': {'eligible': False, 'reason': 'no reliable Lab fit'}}
    if experimental:
        variants['V6'] = raw.copy()
        decisions['V6'] = {'status': 'refused', 'reason': 'neither stage eligible'}
    if not mask.any():
        for key in decisions:
            if key != 'V0':
                decisions[key] = {'status': 'clean skip', 'reason': 'authoritative mask is empty'}
        return variants, receipt

    context = reference_context(mask, 1.5, 1)
    original_lab, original_edge = lab_and_edge(raw)
    offsets = {}
    single_component = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)[0] == 2

    def record(key, reason, pixels=None, **details):
        if pixels is not None:
            variants[key] = pixels
        decisions[key] = {'status': 'refused' if pixels is None else
                          'no pixel change' if np.array_equal(raw, pixels) else 'applied',
                          'reason': reason, **details}

    def convert(change):
        adjusted = raw.copy()
        active = mask & np.any(change != 0, axis=-1)
        adjusted[active] = rgb(original_lab + np.asarray(change, dtype=np.float32))[active]
        return adjusted

    if context is not None:
        distance, boundary, samples, iy, ix, count = context
        residual = original_lab[iy, ix] - original_lab
        boundary_values = residual[boundary][samples]
        edge_rejected = original_edge[boundary][samples] > 8
        color_rejected = np.linalg.norm(boundary_values, axis=1) > 22
        trusted = ~(edge_rejected | color_rejected)
        receipt.update(boundary_sample_count=count, trusted_samples=int(trusted.sum()),
                       rejected_samples=int((~trusted).sum()),
                       rejection_reasons={'edge_only': int((edge_rejected & ~color_rejected).sum()),
                                          'residual_only': int((color_rejected & ~edge_rejected).sum()),
                                          'edge_and_residual': int((edge_rejected & color_rejected).sum())})
        # Keep the existing boundary prefilter and coverage threshold for both fits.
        for key, channels in (('V1', (0,)), ('V2', (0, 1, 2))):
            evidence = {}
            receipt['fits'][key] = evidence
            offset = fit_residual(boundary_values[trusted], channels=channels, diagnostics=evidence)
            if not single_component:
                evidence['reason'] = 'global offset withheld for disconnected repairs'
            elif trusted.mean() < .55:
                evidence['reason'] = 'trusted boundary fraction below 55%'
            elif offset is not None:
                offsets[key] = offset
            record(key, evidence['reason'])
    else:
        for key in ('V1', 'V2'):
            receipt['fits'][key] = {'reason': 'no outside-mask boundary', 'inlier_count': 0,
                                    'inlier_fraction': 0.0, 'estimated_lab_offset': None,
                                    'attenuated_lab_offset': None, 'capped_lab_offset': None}
            record(key, 'no outside-mask boundary')

    lab_offset = offsets.get('V2')
    if lab_offset is not None:
        temporal, attempts = [], []
        for neighbor, neighbor_mask in neighbors:
            match, reason = neighbor_reference(source, raw, mask, neighbor, neighbor_mask)
            if match is not None and np.all(np.abs(match - lab_offset) <= (3, 2, 2)):
                temporal.append(match)
            elif match is not None:
                reason = 'neighbor disagrees with boundary fit'
            attempts.append(reason)
        if temporal:
            lab_offset = np.clip(.75 * lab_offset + .25 * np.median(temporal, axis=0), -LIMITS, LIMITS)
        receipt['motion'] = {'eligible': bool(neighbors), 'accepted_neighbors': len(temporal),
                             'reason': 'neighbor confidence checks evaluated' if neighbors else 'no same-scene neighbors',
                             'neighbor_evidence': attempts}
        receipt['fits']['V2']['applied_lab_offset'] = lab_offset.tolist()
        record('V2', 'robust Lab fit accepted', convert(lab_offset))
    if 'V1' in offsets:
        record('V1', 'robust luminance fit accepted', convert(offsets['V1']))

    # Phase 6H uses the nearest known boundary, clipped residual and relative taper.
    band_eligible = context is not None and receipt['boundary_sample_count'] >= MIN_SAMPLES
    band_reason = 'sufficient outside-mask boundary samples' if band_eligible else 'insufficient outside-mask boundary samples'
    if band_eligible:
        band = .65 * taper(distance, bands(mask, distance))
        record('V3', band_reason, convert(np.clip(residual, -20, 20) * band[..., None]))
    else:
        record('V3', band_reason)

    stages = {'photometric': lab_offset is not None, 'boundary': band_eligible}
    if all(stages.values()):
        remaining = np.clip(residual - lab_offset, -20, 20) * band[..., None]
        record('V4', 'both stages eligible', convert(np.clip(lab_offset + remaining, -LIMITS, LIMITS)), stages=stages)
    elif any(stages.values()):
        key = 'V2' if stages['photometric'] else 'V3'
        partial = variants['V2'] if stages['photometric'] else convert(
            np.clip(np.clip(residual, -20, 20) * band[..., None], -LIMITS, LIMITS))
        record('V4', f'partial application: {key} stage only', partial, stages=stages,
               boundary_capped=stages['boundary'])
    else:
        record('V4', 'neither stage eligible', stages=stages)

    if experimental:
        photo = 'Lab' if lab_offset is not None else 'luminance' if 'V1' in offsets else None
        if photo != 'luminance':
            decision = decisions['V4']
            record('V6', decision['reason'], variants['V4'] if decision['status'] != 'refused' else None,
                   stages=stages, photometric_fit=photo)
        else:
            fallback = offsets['V1']
            change = fallback
            if band_eligible:
                remaining = np.clip(residual - fallback, -20, 20) * band[..., None]
                change = np.clip(fallback + remaining, -LIMITS, LIMITS)
            reason = ('luminance fallback and boundary eligible' if band_eligible
                      else 'partial application: luminance fallback only')
            record('V6', reason, convert(change), photometric_fit=photo,
                   stages={'photometric': True, 'boundary': band_eligible})

    poisson, info = run_method('poisson', Image.fromarray(source), Image.fromarray(raw),
                               Image.fromarray(mask.astype(np.uint8) * 255))
    record('V5', 'screened Poisson context accepted' if info['state'] == 'completed' else info['state'],
           np.asarray(poisson) if info['state'] == 'completed' else None, algorithm=info)
    return variants, receipt
