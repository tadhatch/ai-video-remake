"""Backend-independent planning and source-resolution blend masks."""
import re
from dataclasses import asdict, dataclass
from math import ceil

from PIL import Image, ImageChops, ImageDraw, ImageFilter


@dataclass(frozen=True)
class RepairOptions:
    strategy: str = 'full-frame'
    context_padding: int = 32
    group_gap: int = 16
    feather_radius: int = 0
    cache_enabled: bool = True
    regional_min_edge: int = 0

    def __post_init__(self):
        if self.strategy not in ('full-frame', 'regional'):
            raise ValueError('Strategy must be full-frame or regional')
        for name in ('context_padding', 'group_gap', 'feather_radius', 'regional_min_edge'):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f'{name} must be a nonnegative integer')
        if type(self.cache_enabled) is not bool:
            raise ValueError('cache_enabled must be a boolean')


@dataclass(frozen=True)
class DimensionLimits:
    multiple: int = 8
    minimum: int = 8

    def __post_init__(self):
        if (type(self.multiple) is not int or type(self.minimum) is not int
                or self.multiple < 1 or self.minimum < self.multiple or self.minimum % self.multiple):
            raise ValueError('Model inference minimum must be a positive multiple of its alignment')

    def check(self, width, height):
        if any(type(value) is not int or value < self.minimum or value % self.multiple
               for value in (width, height)):
            raise ValueError(f'Inference dimensions must be multiples of {self.multiple} and at least {self.minimum}')


@dataclass(frozen=True)
class InferencePlan:
    width: int
    height: int
    content_box: tuple

    @property
    def size(self):
        return self.width, self.height


@dataclass
class Component:
    box: tuple
    runs: list


@dataclass
class Region:
    crop: tuple
    component_ids: list
    canvas: InferencePlan

    def describe(self):
        left, top, right, bottom = self.crop
        x0, y0, x1, y1 = self.canvas.content_box
        return {**asdict(self.canvas), 'crop': self.crop, 'crop_dimensions': (right-left, bottom-top),
                'component_ids': self.component_ids,
                'padding': (x0, y0, self.canvas.width-x1, self.canvas.height-y1),
                'scale': ((x1-x0)/(right-left), (y1-y0)/(bottom-top))}


def plan_inference(source_size, width, height, *, upscale=True):
    source_width, source_height = source_size
    scale = min(width / source_width, height / source_height)
    if not upscale:
        scale = min(scale, 1)
    scaled_width = max(1, round(source_width * scale))
    scaled_height = max(1, round(source_height * scale))
    left = (width - scaled_width) // 2
    top = (height - scaled_height) // 2
    return InferencePlan(width, height, (left, top, left + scaled_width, top + scaled_height))


def root(parents, index):
    while parents[index] != index:
        parents[index] = parents[parents[index]]
        index = parents[index]
    return index


def join(parents, first, second):
    first, second = root(parents, first), root(parents, second)
    parents[max(first, second)] = min(first, second)


def bounding_box(boxes):
    left, top, right, bottom = zip(*boxes)
    return min(left), min(top), max(right), max(bottom)


def connected_components(mask):
    """Find eight-connected components using nonzero runs on adjacent rows."""
    width, height = mask.size
    pixels = memoryview(mask.tobytes())
    runs, parents, previous = [], [], []
    for y in range(height):
        current = []
        start = 0
        for match in re.finditer(b'\xff+', pixels[y*width:(y+1)*width]):
            left, right = match.span()
            index = len(runs)
            runs.append((y, left, right))
            parents.append(index)
            current.append(index)
            while start < len(previous) and runs[previous[start]][2] < left:
                start += 1
            for offset in range(start, len(previous)):
                prior = previous[offset]
                if runs[prior][1] > right:
                    break
                join(parents, index, prior)
        previous = current
    groups = {}
    for index, run in enumerate(runs):
        groups.setdefault(root(parents, index), []).append(run)
    return [Component(bounding_box((left, y, right, y+1) for y, left, right in group), group)
            for group in groups.values()]


def group_components(components, gap):
    if gap == 0:
        return [[index] for index in range(len(components))]
    parents = list(range(len(components)))
    by_left = sorted(parents, key=lambda index: components[index].box[0])
    for offset, first in enumerate(by_left):
        _, top, right, bottom = components[first].box
        for next_offset in range(offset + 1, len(by_left)):
            second = by_left[next_offset]
            left, other_top, _, other_bottom = components[second].box
            if left > right + gap:
                break
            if other_top <= bottom + gap and top <= other_bottom + gap:
                join(parents, first, second)
    groups = {}
    for index in range(len(components)):
        groups.setdefault(root(parents, index), []).append(index)
    return list(groups.values())


def plan_regions(mask, width, height, options=RepairOptions(), limits=DimensionLimits()):
    limits.check(width, height)
    components = connected_components(mask)
    if not components:
        return components, []
    if options.strategy == 'full-frame':
        return components, [Region((0, 0, *mask.size), list(range(len(components))),
                                   plan_inference(mask.size, width, height))]
    regions = []
    for group in group_components(components, options.group_gap):
        left, top, right, bottom = bounding_box(components[index].box for index in group)
        pad = options.context_padding
        crop = (max(0, left-pad), max(0, top-pad), min(mask.width, right+pad), min(mask.height, bottom+pad))
        size = crop[2]-crop[0], crop[3]-crop[1]
        target = min(options.regional_min_edge, max(width, height))
        scale = min(max(1, target / max(size)),
                    width / size[0], height / size[1])
        content_size = tuple(max(1, round(axis * scale)) for axis in size)
        axes = [min(cap, max(limits.minimum, ceil(axis * scale / limits.multiple) * limits.multiple))
                for axis, cap in zip(size, (width, height))]
        left, top = ((canvas - content) // 2 for canvas, content in zip(axes, content_size))
        regions.append(Region(crop, group, InferencePlan(
            *axes, (left, top, left + content_size[0], top + content_size[1]))))
    return components, regions


def region_mask(region, components):
    left, top, right, bottom = region.crop
    mask = Image.new('L', (right-left, bottom-top))
    draw = ImageDraw.Draw(mask)
    for index in region.component_ids:
        for row, start, end in components[index].runs:
            draw.line((start-left, row-top, end-left-1, row-top), fill=255)
    return mask


def blending_mask(approved, radius):
    if not radius:
        return approved
    blurred = approved.filter(ImageFilter.GaussianBlur(radius))
    # A quarter-opacity floor keeps thin and tiny approved components visible.
    inside = blurred.point([64 + round(value * 191 / 255) for value in range(256)])
    return Image.composite(inside, Image.new('L', approved.size), approved)


def describe_plan(components, regions, coverage, strategy):
    return {'strategy': strategy, 'repair_regions': len(components), 'inference_requests': len(regions),
            'coverage_percentage': coverage,
            'estimated_inference_pixels': sum(r.canvas.width * r.canvas.height for r in regions),
            'component_boxes': [component.box for component in components],
            'regions': [{'id': f'R{index}', **region.describe()}
                        for index, region in enumerate(regions, 1)]}


def draw_plan(overlay, mask, components, regions):
    preview = overlay.copy()
    outline = ImageChops.subtract(mask, mask.filter(ImageFilter.MinFilter(3)))
    preview.paste('#ffcb45', (0, 0, *mask.size), outline)
    draw = ImageDraw.Draw(preview)
    for component in components:
        x0, y0, x1, y1 = component.box
        draw.rectangle((x0, y0, x1-1, y1-1), outline='#ffcb45')
    for index, region in enumerate(regions, 1):
        x0, y0, x1, y1 = region.crop
        draw.rectangle((x0, y0, x1-1, y1-1), outline='#3ef3ff')
        label = f'R{index} {region.canvas.width}x{region.canvas.height}'
        draw.text((x0+2, y0+2), label, fill='#3ef3ff', stroke_width=1, stroke_fill='black')
    return preview
