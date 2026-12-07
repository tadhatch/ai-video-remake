import numpy as np
from PIL import Image, ImageDraw
import pytest

from app.adaptive_composite import Correction, METHODS, apply, spatial_variants, stabilize, temporal_pair
from app.postprocess import run_method


def fixture(shape):
    source = Image.new('RGB',(36,28),(45,90,125))
    raw = source.copy()
    mask = Image.new('L',source.size)
    drawing = ImageDraw.Draw(mask)
    if shape == 'interior':
        drawing.rectangle((6,4,28,23),fill=255)
    elif shape == 'small':
        drawing.point((3,1),fill=255)
    elif shape == 'border':
        drawing.rectangle((0,0,6,16),fill=255)
    elif shape == 'irregular':
        drawing.rectangle((0,0,15,3),fill=255)
        drawing.line((8,3,8,26),fill=255)
        drawing.rectangle((21,16,23,21),fill=255)
    elif shape == 'all':
        mask.paste(255,(0,0,36,28))
    source.paste((4,2,7),mask=mask)
    repair = Image.new('RGB',raw.size,(103,78,137))
    ImageDraw.Draw(repair).line((0,14,35,16),fill=(199,179,88),width=2)
    raw.paste(repair,mask=mask)
    return source,raw,mask


@pytest.mark.parametrize('shape',['interior','small','border','irregular','all','empty'])
def test_spatial_variants_are_finite_and_authorized(shape):
    source,raw,mask = fixture(shape)
    variants = spatial_variants(source,raw,mask)
    assert set(variants) == set(METHODS)-{'combined-smooth','combined-motion'}
    selected = np.asarray(mask)!=0
    for method, correction in variants.items():
        result = apply(source,raw,mask,correction)
        assert np.isfinite(correction.values).all()
        assert (np.asarray(result)[~selected] == np.asarray(source)[~selected]).all()
        if shape in ('all','empty') or method=='raw':
            assert result.tobytes() == raw.tobytes()
        if method=='poisson':
            expected,_ = run_method('poisson',source,raw,mask)
            assert result.tobytes() == expected.tobytes()
        if method in ('band-2','band-relative','combined'):
            untouched = selected & (correction.maps['weight']==0)
            assert (np.asarray(result)[untouched] == np.asarray(raw)[untouched]).all()


def test_changing_damaged_source_colors_has_no_influence():
    source,raw,mask = fixture('interior')
    dirty = source.copy()
    dirty.paste((240,210,23),mask=mask)
    orig = spatial_variants(source,raw,mask)
    changed = spatial_variants(dirty,raw,mask)
    assert all(np.array_equal(changed[key].values,orig[key].values) for key in orig)


def test_temporal_only_blends_supported_corrections():
    shape = (12,14)
    yy,xx = np.indices(shape,dtype=np.float32)
    support = np.ones(shape,dtype=bool)
    weight = np.ones(shape,dtype=np.float32)
    weight[0] = 0
    current = Correction(np.zeros((*shape,3),np.float32),{'weight': weight},{})
    previous = Correction(np.full((*shape,3),10,np.float32),{'weight': np.ones(shape,np.float32)},{})
    pair = xx,yy,support,1.
    fixed = stabilize(current,previous,pair,'motion','combined-smooth')
    assert fixed.details['propagated_pixels']==0
    moved = stabilize(current,previous,pair,'motion','combined-motion')
    assert moved.details['propagated_pixels']==11*14
    assert np.all(moved.values[0] == 0) and np.allclose(moved.values[1:],3.5)
    assert stabilize(current,previous,None,'cut','combined-motion').details['propagated_pixels']==0
    image = np.zeros((*shape,3),np.uint8)
    assert temporal_pair(image,image,support,support,True)[1]=='scene cut'
    assert temporal_pair(image,image,~support,support)[1]=='empty-mask transition'


def test_temporal_rejects_incompatible_generated_geometry(monkeypatch):
    import app.adaptive_composite as compositor

    shape = (40,48)
    yy,xx = np.indices(shape,dtype=np.float32)
    source = np.full((*shape,3),80,np.uint8)
    altered = np.full_like(source,130)
    mask = np.zeros(shape,bool)
    mask[10:29,12:32] = True
    monkeypatch.setattr(compositor,'motion_map',
                        lambda a,b: (xx,yy,np.ones(shape,bool),{}))
    pair, reason = temporal_pair(source,source,mask,mask,previous_raw=source,raw=altered)
    assert pair is None and 'geometry differs' in reason
    pair, reason = temporal_pair(source,source,mask,mask,previous_raw=source,raw=source)
    assert pair is not None and pair[2].sum() == mask.sum()
