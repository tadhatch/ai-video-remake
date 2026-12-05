import pytest
from PIL import Image, ImageDraw

from app.regions import (DimensionLimits, RepairOptions, blending_mask, describe_plan,
                         plan_regions, region_mask)


def sample():
    mask = Image.new('L', (260, 180))
    draw = ImageDraw.Draw(mask)
    draw.polygon([(3, 0), (8, 0), (7, 9), (14, 10), (3, 17)], fill=255)
    draw.line((19, 10, 22, 20), fill=255)
    draw.polygon([(191, 121), (220, 122), (211, 138), (199, 137)], fill=255)
    return mask


def test_regional_grouping_overlap_boundary_and_mapping():
    mask = sample()
    options = RepairOptions(strategy='regional', group_gap=8, context_padding=16)
    components, regions = plan_regions(mask, 128, 128, options, DimensionLimits(16, 32))
    assert len(components) == 3
    assert [r.component_ids for r in regions] == [[0, 1], [2]]
    assert regions[0].crop == (0, 0, 39, 37)
    assert regions[0].canvas.size == (48, 48)
    assert regions[0].describe()['padding'] == (4, 5, 5, 6)
    assert regions[0].describe()['scale'] == (1, 1)
    rebuilt = Image.new('L', mask.size)
    for region in regions:
        binary = region_mask(region, components)
        rebuilt.paste(binary, region.crop, binary)
    assert rebuilt.tobytes() == mask.tobytes()
    report = describe_plan(components, regions, 2.5, options.strategy)
    assert report['inference_requests'] == 2
    assert report['coverage_percentage'] == 2.5
    assert report['estimated_inference_pixels'] == sum(r.canvas.width * r.canvas.height for r in regions)

    separated = RepairOptions(strategy='regional', group_gap=0, context_padding=32)
    components, regions = plan_regions(mask, 128, 128, separated)
    assert len(regions) == 3
    assert regions[0].crop[2] > regions[1].crop[0]
    assert not region_mask(regions[0], components).getpixel((19, 10))


@pytest.mark.parametrize('strategy', ['full-frame', 'regional'])
def test_empty_and_full_image_masks(strategy):
    options = RepairOptions(strategy=strategy)
    empty = Image.new('L', (201, 111))
    assert plan_regions(empty, 64, 64, options) == ([], [])
    full = Image.new('L', empty.size, 255)
    components, regions = plan_regions(full, 64, 64, options)
    assert len(components) == len(regions) == 1
    assert regions[0].crop == (0, 0, 201, 111)
    assert regions[0].canvas.width == 64
    scale_x, scale_y = regions[0].describe()['scale']
    assert abs(scale_x - scale_y) < 0.005


def test_full_frame_fallback_and_dimensions():
    mask = sample()
    _, regions = plan_regions(mask, 128, 64)
    assert len(regions) == 1 and regions[0].canvas.size == (128, 64)
    with pytest.raises(ValueError, match='multiples of 16'):
        plan_regions(mask, 120, 64, limits=DimensionLimits(16, 16))
    with pytest.raises(ValueError, match='alignment'):
        DimensionLimits(16, 31)
    for overrides in ({'strategy': 'bad'}, {'context_padding': -1}, {'group_gap': 0.5},
                      {'feather_radius': True}, {'cache_enabled': 'true'}):
        with pytest.raises(ValueError):
            RepairOptions(**overrides)


def test_feathering_is_inside_only_and_keeps_narrow_regions():
    mask = sample()
    assert blending_mask(mask, 0).tobytes() == mask.tobytes()
    first, stronger = (blending_mask(mask, radius) for radius in (2, 12))
    assert first.tobytes() != stronger.tobytes()
    assert first.getpixel((0, 0)) == stronger.getpixel((0, 0)) == 0
    assert all(alpha >= 64 if approved else alpha == 0
               for approved, alpha in zip(mask.tobytes(), stronger.tobytes()))
    assert stronger.getpixel((19, 10)) >= 64
