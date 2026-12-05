"""Deterministic local reference scenes and controlled repair masks."""
import math
import random

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps

SIZE = (640, 400)
FIXTURE_VERSION = 1
PROMPTS = {
    'brick': 'photograph of a weathered terracotta brick wall, continuous mortar joints and natural brick texture',
    'interior': 'photograph of a woven blue cushion on an oak bench, restore the straight edge and natural weave',
    'landscape': 'photograph of a rocky mountain ridge above a lake and green forest, restore natural rock and shoreline',
}


def tone(color, value):
    return tuple(max(0, min(255, round(channel + value))) for channel in color)


def brick_scene():
    rng = random.Random(52)
    image = Image.new('RGB', SIZE, '#9b9182')
    draw = ImageDraw.Draw(image)
    for row, y in enumerate(range(-20, SIZE[1], 49)):
        for x in range(-105 + row % 2 * 51, SIZE[0], 103):
            color = tone((151, 85, 62), rng.randint(-22, 22))
            draw.rounded_rectangle((x + 3, y + 3, x + 100, y + 46), radius=4, fill=tone(color, -27))
            draw.rounded_rectangle((x + 4, y + 3, x + 98, y + 43), radius=4, fill=color)
            draw.line((x + 8, y + 5, x + 95, y + 5), fill=tone(color, 17))
            for _ in range(90):
                i, j = x + rng.randint(6, 95), y + rng.randint(7, 41)
                grain = tone(color, rng.randint(-34, 24))
                draw.line((i, j, i + rng.randrange(1, 4), j), fill=grain)
    return image


def interior_scene():
    image = Image.new('RGB', SIZE)
    draw = ImageDraw.Draw(image)
    for y in range(SIZE[1]):
        draw.line((0, y, SIZE[0], y), fill=tone((172, 166, 150), 26 - y / 5))
    draw.polygon([(0, 263), (640, 130), (640, 400), (0, 400)], fill='#ac794a')
    rng = random.Random(21)
    for _ in range(420):
        y = rng.randrange(135, 420)
        x = max(0, round((263 - y) * 640 / 133))
        if x < 640:
            start = rng.randrange(x, 640)
            end = min(640, start + rng.randrange(20, 330))
            draw.line((start, y, end, y + rng.randint(-4, 4)),
                      fill=tone((172, 121, 74), rng.randint(-27, 21)))
    draw.polygon([(95, 257), (231, 130), (490, 154), (555, 249), (488, 288), (155, 304)], fill='#624e40')
    shape = Image.new('L', SIZE)
    ImageDraw.Draw(shape).polygon([(98, 242), (230, 120), (487, 143), (548, 235),
                                   (478, 274), (157, 287)], fill=255)
    fabric = Image.new('RGB', SIZE)
    fabric.putdata([tone((63, 104, 122), 17 * math.sin(x / 142) + 14 * math.cos(y / 44)
                         + (x % 4 - 1.5) * 6 + (y % 3 - 1) * 6)
                    for y in range(SIZE[1]) for x in range(SIZE[0])])
    image.paste(fabric, mask=shape)
    draw.line([(98, 242), (157, 287), (478, 274), (548, 235)], width=2, fill='#96acb1')
    return image


def landscape_scene():
    image = Image.new('RGB', SIZE)
    draw = ImageDraw.Draw(image)
    for y in range(SIZE[1]):
        color = tone((132, 168, 182), y * 0.2) if y < 248 else tone((72, 110, 119), (380 - y) * 0.2)
        draw.line((0, y, SIZE[0], y), fill=color)
    ridge = [(0, 201), (94, 148), (138, 158), (232, 59), (257, 84), (306, 100),
             (341, 149), (405, 117), (478, 184), (574, 143), (640, 192)]
    draw.polygon(ridge + [(640, 270), (0, 270)], fill='#64717a')
    for start, end in zip(ridge, ridge[1:]):
        x, y = start
        draw.polygon([start, end, (x + 16, min(254, y + 107))], fill=tone((113, 117, 114), y / 15))
    draw.polygon([(176, 115), (232, 59), (257, 84), (306, 100), (256, 96), (240, 113),
                  (227, 92), (208, 127)], fill='#c4cbd0')
    rng = random.Random(67)
    for _ in range(555):
        x, y = rng.randrange(640), rng.randint(209, 271)
        height = rng.randrange(4, 43)
        color = tone((43, 65, 57), rng.randrange(-12, 22))
        draw.polygon([(x, y - height), (x - height // 5, y), (x + height // 5, y)], fill=color)
    for _ in range(620):
        x, y = rng.randrange(640), rng.randint(273, 399)
        color = tone((77, 117, 127), rng.randrange(-16, 19))
        draw.line((x, y, x + rng.randrange(1, 70), y), fill=color)
    return image


def make_fixture(directory, name, photograph=None):
    directory.mkdir(parents=True, exist_ok=True)
    if photograph is not None:
        with Image.open(photograph) as photo:
            reference = ImageOps.fit(ImageOps.exif_transpose(photo).convert('RGB'), SIZE,
                                     Image.Resampling.LANCZOS)
    else:
        scene = {'brick': brick_scene, 'interior': interior_scene, 'landscape': landscape_scene}[name]()
        # Soft optical detail plus fine luminance grain break up exact digital colors.
        rng = random.Random(13)
        grain = Image.new('L', SIZE)
        grain.putdata([128 + rng.randrange(-17, 18) for _ in range(SIZE[0] * SIZE[1])])
        reference = ImageChops.add(scene.filter(ImageFilter.GaussianBlur(0.6)),
                                   Image.merge('RGB', (grain, grain, grain)), offset=-128)
    mask = Image.new('L', SIZE)
    draw = ImageDraw.Draw(mask)
    if name == 'brick':
        draw.polygon([(245, 159), (265, 143), (286, 152), (288, 166), (310, 169),
                      (298, 188), (277, 185), (265, 197), (248, 183)], fill=255)
        draw.line([(272, 185), (251, 206), (247, 223), (229, 232)], fill=255, width=4)
    elif name == 'interior':
        draw.polygon([(239, 267), (252, 252), (269, 261), (289, 252), (309, 270),
                      (298, 291), (266, 287), (250, 295)], fill=255)
        draw.line([(434, 167), (454, 187), (469, 181), (477, 196)], fill=255, width=6)
    else:
        draw.polygon([(0, 231), (26, 225), (42, 244), (37, 268), (20, 261),
                      (16, 281), (0, 278)], fill=255)
        draw.polygon([(223, 76), (234, 70), (250, 79), (246, 96), (231, 108),
                      (215, 103)], fill=255)
    damaged = reference.copy()
    damaged.paste((38, 35, 34), mask=mask)
    paths = {kind: directory / f'{kind}.png' for kind in ('reference', 'damaged', 'mask')}
    for kind, image in zip(paths, (reference, damaged, mask)):
        if paths[kind].exists():
            with Image.open(paths[kind]) as existing:
                if (existing.mode, existing.size, existing.tobytes()) != (image.mode, image.size, image.tobytes()):
                    raise ValueError(f'Saved fixture changed at {paths[kind]}. Use a new --name.')
        else:
            image.save(paths[kind])
    return paths
