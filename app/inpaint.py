"""Plan, execute, and record single-image repair jobs."""
import hashlib
import uuid
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path
from struct import iter_unpack
from time import monotonic
from urllib.parse import urlsplit

import httpx
import yaml
from PIL import Image, ImageChops

from .comfy import BackendExecutionError, ComfyClient, SubmissionUncertain, execution_seconds
from .config import render_workflow
from .jobs import generation_parameters, now, resolve_project, write_yaml
from .mask_cache import MaskCache
from .masks import MaskResult, MaskSource, acquire_mask, mask_preview, read_source, validate_mask
from .regions import (DimensionLimits, RepairOptions, blending_mask, describe_plan,
                      draw_plan, plan_inference, plan_regions, region_mask)


@dataclass(frozen=True)
class ApprovedAnalysis:
    mask_path: Path
    mask_sha256: str
    result: MaskResult
    cache: dict
    frame_provenance: dict
    identity: str

    def read(self, frame):
        data = frame.read_bytes()
        source = read_source(data)
        payload = self.mask_path.read_bytes()
        if (self.result.status != 'valid' or self.result.source_dimensions != source.size
                or self.result.source_identifier != hashlib.sha256(data).hexdigest()
                or self.mask_sha256 != hashlib.sha256(payload).hexdigest()):
            raise ValueError('Approved mask or source identity changed')
        mask = validate_mask(BytesIO(payload), source.size)
        coverage = 100 * mask.histogram()[255] / (mask.width * mask.height)
        if not coverage or coverage != self.result.coverage_percentage:
            raise ValueError('Approved mask coverage does not match the analysis')
        return data, source, self.result, mask

def prepare_inputs(plan, source, mask, job):
    left, top, right, bottom = plan.content_box
    size = right - left, bottom - top
    image_canvas = Image.new('RGB', plan.size)
    image_canvas.paste(source.convert('RGB').resize(size, Image.Resampling.LANCZOS), (left, top))
    mask_canvas = Image.new('L', plan.size)
    # Expand any nonzero coverage to a full mask pixel on the inference canvas.
    coverage = mask.convert('F').resize(size, Image.Resampling.BOX)
    scaled_mask = Image.frombytes('L', size, bytes(255 if value else 0
                                                   for value, in iter_unpack('=f', coverage.tobytes())))
    if not scaled_mask.getbbox():
        raise ValueError('Mask vanished at inference resolution; increase width and height')
    mask_canvas.paste(scaled_mask, (left, top))
    image_path, mask_path = job / 'inference-input.png', job / 'inference-mask.png'
    image_canvas.save(image_path)
    mask_canvas.save(mask_path)
    return image_path, mask_path


def validate_backend_output(data, size):
    with Image.open(BytesIO(data)) as generated:
        if generated.format != 'PNG' or generated.n_frames != 1 or generated.size != size:
            raise ValueError(f'ComfyUI must return a single PNG of inference dimensions {size}')
        return generated.convert('RGB')


def composite_repair(source, mask, generated, plan):
    repair = generated.crop(plan.content_box).resize(source.size, Image.Resampling.LANCZOS)
    if source.mode == 'RGBA':
        repair.putalpha(source.getchannel('A'))
    return Image.composite(repair, source, mask)


def validate_output(source, mask, output):
    if output.size != source.size or output.mode != source.mode:
        raise ValueError('Output dimensions and pixel mode must match the source')
    outside = ImageChops.difference(source, output)
    outside.paste(0, mask=mask)
    if any(channel.getbbox() for channel in outside.split()):
        raise ValueError('Output changed pixels outside the approved mask')


def track_job(job, metadata, status, **fields):
    metadata.update(status=status, updated_at=now(), **fields)
    write_yaml(job / 'job.yaml', metadata)


def render_inpaint_workflow(settings, parameters):
    bindings = {key: value for key, value in parameters.items() if key not in ('width', 'height')}
    if 'diffusion_model' in settings.model:
        bindings['diffusion_model'] = settings.model['diffusion_model']['filename']
    return render_workflow(settings, bindings)


def model_components(model):
    checkpoint = {'filename': model['checkpoint']}
    checkpoint.update(model.get('checkpoint_identity', {}))
    return {'diffusion_model': model.get('diffusion_model', checkpoint),
            'text_encoder_clip_l': checkpoint, 'text_encoder_openclip_big_g': checkpoint,
            'vae': checkpoint}


def local_client(settings):
    url = urlsplit(settings.comfy_url)
    if url.scheme not in ('http', 'https') or url.hostname not in ('localhost', '127.0.0.1', '::1'):
        raise ValueError('Inpainting requires a local loopback ComfyUI endpoint')
    return ComfyClient(settings.comfy_url)


def download_result(client, settings, history):
    images = [image for node in settings.model['output_nodes']
              for image in history.get('outputs', {}).get(str(node), {}).get('images', [])
              if image.get('type') == 'output']
    if len(images) != 1:
        raise RuntimeError(f'Inpainting requires one saved output image; got {len(images)}')
    return client.download(images[0])


def infer_image(settings, parameters, input_paths, job, metadata, request, timeout):
    with local_client(settings) as client:
        dedicated = settings.model.get('diffusion_model')
        if dedicated and not metadata.get('backend_schema_verified'):
            client.validate_inpaint_schema(settings.model['checkpoint'], dedicated['filename'])
            metadata['backend_schema_verified'] = True
        parameters.update(image=client.upload(input_paths[0]), mask=client.upload(input_paths[1]))
        graph = render_inpaint_workflow(settings, parameters)
        request.update(status='submitting', workflow=graph, parameters=parameters)
        track_job(job, metadata, 'submitting', workflow=graph)
        prompt_id = client.submit(graph)
        request.update(status='queued', prompt_id=prompt_id)
        track_job(job, metadata, 'queued', prompt_id=prompt_id)
        # Waiting covers both backend queueing and execution.
        request['status'] = 'processing'
        track_job(job, metadata, 'processing')
        history = client.wait(prompt_id, timeout=timeout)
        metadata['history'] = request['history'] = history
        request['status'] = 'downloading'
        return download_result(client, settings, history)


def configured_cache(projects, options, mode):
    if mode not in ('use', 'bypass', 'refresh'):
        raise ValueError(f'Unknown cache mode: {mode}')
    enabled = mode == 'refresh' or (options.cache_enabled and mode == 'use')
    return MaskCache(projects) if enabled else None


def read_frame_provenance(frame):
    sidecar = frame.with_suffix('.yaml')
    return yaml.safe_load(sidecar.read_text()) if sidecar.is_file() else None


def analyze_source(frame, provider, mask_path, *, cache=None, cache_mode='use',
                   cache_details=None, frame_provenance=None):
    data = frame.read_bytes()
    source = read_source(data)
    provenance = frame_provenance if isinstance(frame_provenance, dict) else {}
    time_base = provenance.get('time_base')
    identity = MaskSource(frame, hashlib.sha256(data).hexdigest(), source.size,
                          frame_index=provenance.get('frame_index'), pts=provenance.get('pts'),
                          time_base=tuple(time_base) if isinstance(time_base, (list, tuple)) else None)
    if cache is None:
        result, mask = acquire_mask(provider, identity, mask_path)
        info = {'status': 'bypass' if cache_mode == 'bypass' else 'disabled', 'key': None}
    else:
        result, mask, info = cache.acquire(provider, identity, mask_path, cache_mode)
    if cache_details is not None:
        cache_details.update(info)
    return data, source, result, mask


def plan_settings(runtime, overrides):
    defaults = runtime.model['defaults'] if runtime else {'width': 512, 'height': 512}
    limits = DimensionLimits(**runtime.model.get('inference_dimensions', {})) if runtime else DimensionLimits()
    dimensions = tuple(overrides.get(axis) if overrides.get(axis) is not None else defaults[axis]
                       for axis in ('width', 'height'))
    return dimensions, limits


def execute_regions(runtime, job, metadata, project_name, source, approved, components,
                    regions, options, parameters, timeout):
    repaired = source.copy()
    blend = blending_mask(approved, options.feather_radius)
    if options.feather_radius:
        blend.save(job / 'blend-mask.png')
    requests = metadata['requests']
    for index, region in enumerate(regions, 1):
        identifier = f'R{index}'
        canvas = region.canvas
        request = {'region': identifier, 'status': 'pending'}
        requests.append(request)
        started = monotonic()
        try:
            target = job
            prefix = f'ai-video-remake/{project_name}/{metadata["job_id"]}'
            if options.strategy == 'regional':
                target = job / f'region-{index:03d}'
                target.mkdir()
                prefix += f'/{identifier}'
            region_parameters = dict(parameters, width=canvas.width, height=canvas.height,
                                     image='inference-input.png', mask='inference-mask.png',
                                     output_prefix=prefix)
            render_inpaint_workflow(runtime, region_parameters)
            binary = region_mask(region, components)
            crop = source.crop(region.crop)
            inputs = prepare_inputs(canvas, crop, binary, target)
            request['inputs'] = [str(path.relative_to(job)) for path in inputs]
            if options.strategy == 'full-frame':
                metadata['parameters'] = region_parameters
            response = infer_image(runtime, region_parameters, inputs, job, metadata, request, timeout)
            composite_region(repaired, crop, blend, binary, region, response)
            request['status'] = 'completed'
        except (Exception, KeyboardInterrupt) as error:
            uncertain = request['status'] in ('submitting', 'queued', 'processing', 'downloading') and isinstance(
                error, (TimeoutError, KeyboardInterrupt, httpx.TransportError, SubmissionUncertain))
            uncertain |= ('approval_identity' in metadata and request['status'] == 'downloading'
                          and isinstance(error, httpx.HTTPStatusError))
            request.update(status='unknown' if uncertain else 'failed', error=str(error))
            raise
        finally:
            request['elapsed_seconds'] = monotonic() - started
            write_yaml(job / 'job.yaml', metadata)
    return repaired


def composite_region(repaired, crop, blend, binary, region, response):
    generated = validate_backend_output(response, region.canvas.size)
    opacity = Image.composite(blend.crop(region.crop), Image.new('L', binary.size), binary)
    result = composite_repair(crop, opacity, generated, region.canvas)
    repaired.paste(result, region.crop, binary)


def publish_repair(job, metadata, source, approved, repaired, elapsed):
    output = job / 'image-000.png'
    temporary = job / 'image-000.tmp.png'
    repaired.save(temporary, icc_profile=source.info.get('icc_profile'))
    validate_output(source, approved, read_source(temporary.read_bytes()))
    temporary.replace(output)
    backend_times = [seconds for request in metadata.get('requests', [])
                     if (seconds := execution_seconds(request.get('history', {}))) is not None]
    track_job(job, metadata, 'completed', completed_at=now(), outputs=[output.name],
              backend_execution_seconds=sum(backend_times) if backend_times else None,
              outside_mask_verified=True, elapsed_seconds=elapsed)
    return output


def recover_submitted_job(runtime, job, frame, approved_analysis, options, parameters):
    """Recover a fully submitted job from ComfyUI history without issuing a new prompt."""
    metadata = yaml.safe_load((job / 'job.yaml').read_text())
    requests = metadata.get('requests', [])
    if (metadata.get('input_sha256') != approved_analysis.result.source_identifier
            or metadata.get('approved_snapshot_sha256') != approved_analysis.mask_sha256
            or metadata.get('approval_identity') != approved_analysis.identity
            or len(requests) != metadata.get('region_plan', {}).get('inference_requests')
            or not requests or any(not request.get('prompt_id') for request in requests)):
        return
    _, source, _, approved = approved_analysis.read(frame)
    dimensions, limits = plan_settings(runtime, parameters)
    components, regions = plan_regions(approved, *dimensions, options, limits)
    if len(regions) != len(requests):
        raise ValueError('Recovered region plan differs from the original')
    started = monotonic()
    repaired = source.copy()
    blend = blending_mask(approved, options.feather_radius)
    with local_client(runtime) as client:
        for request, region in zip(requests, regions):
            try:
                history = request.get('history') or client.completed(request['prompt_id'])
            except BackendExecutionError as error:
                request.update(status='failed', error=str(error))
                track_job(job, metadata, 'failed', error=str(error))
                return
            if history is None:
                return
            binary = region_mask(region, components)
            response = download_result(client, runtime, history)
            composite_region(repaired, source.crop(region.crop), blend, binary, region, response)
            request.update(status='completed', history=history)
    elapsed = metadata.get('elapsed_seconds', 0) + (monotonic() - started)
    metadata['recovered_from_backend_history'] = True
    output = publish_repair(job, metadata, source, approved, repaired, elapsed)
    write_yaml(output.with_suffix('.yaml'), metadata)


def repair_job(projects, project_name, frame, provider, mask_path=None, *,
               load_inference=None, options=RepairOptions(), cache_mode='use', show_plan=False,
               analysis_only=False, preview=False, prompt=None, seed=None, timeout=1800,
               on_job_created=None, approved_analysis=None, **overrides):
    project = resolve_project(projects, project_name)
    if not (project / 'project.yaml').is_file():
        raise ValueError(f'Project does not exist: {project_name}')
    frame = Path(frame).expanduser().resolve(strict=True)
    job_id = uuid.uuid4().hex
    parent = project / 'inpainting'
    if parent.resolve() != project.resolve() / 'inpainting':
        raise ValueError('Inpainting directory must remain inside the project')
    parent.mkdir(exist_ok=True)
    job = parent / job_id
    job.mkdir()
    metadata = {'job_id': job_id, 'created_at': now(), 'input_frame': str(frame),
                'operation': 'analysis' if analysis_only else 'inpainting', 'outputs': []}
    started = monotonic()
    track_job(job, metadata, 'pending')
    try:
        if on_job_created:
            on_job_created(job)
        if approved_analysis is None:
            cache = configured_cache(projects, options, cache_mode)
            cache_details = {}
            provenance = read_frame_provenance(frame)
            data, source, result, mask = analyze_source(
                frame, provider, mask_path, cache=cache, cache_mode=cache_mode, cache_details=cache_details,
                frame_provenance=provenance)
        else:
            data, source, result, mask = approved_analysis.read(frame)
            provenance = approved_analysis.frame_provenance
            cache_details = approved_analysis.cache
            metadata['approval_identity'] = approved_analysis.identity
            metadata['approved_snapshot_sha256'] = approved_analysis.mask_sha256
        if provenance is not None:
            metadata['frame_provenance'] = provenance
        metadata['mask_cache'] = cache_details
        metadata['output_dimensions'] = source.size
        metadata['repair_options'] = asdict(options)
        metadata['requests'] = []
        metadata.update(input_sha256=result.source_identifier, mask=asdict(result))
        if result.status in ('invalid', 'provider_failed'):
            raise ValueError(f'Mask {result.status}: {result.diagnostic}')
        mask.save(job / 'mask.png')
        metadata['mask']['approved_mask'] = 'mask.png' if result.status != 'review_required' else None
        metadata['mask']['snapshot'] = 'mask.png'
        metadata['mask']['snapshot_sha256'] = hashlib.sha256((job / 'mask.png').read_bytes()).hexdigest()
        runtime = None
        should_plan = show_plan or not analysis_only
        needs_inference = result.status == 'valid' and not analysis_only
        if needs_inference and load_inference is None:
            raise ValueError('An inference model loader is required for a nonempty mask')
        if (needs_inference or (show_plan and result.status != 'empty')) and load_inference:
            runtime = load_inference()
            if runtime.model['type'] != 'inpainting' or not runtime.model.get('enabled', True):
                raise ValueError(f'Model {runtime.model_name} must be an enabled inpainting model')
        if should_plan:
            components, regions = [], []
            if mask.getbbox():
                dimensions, limits = plan_settings(runtime, overrides)
                components, regions = plan_regions(mask, *dimensions, options, limits)
            metadata['region_plan'] = describe_plan(components, regions, result.coverage_percentage,
                                                   options.strategy)
            if result.status == 'review_required':
                metadata['region_plan']['requires_approval'] = True
        if preview:
            overlay = mask_preview(source, mask)
            overlay.save(job / 'preview.png')
            metadata['preview'] = 'preview.png'
            if show_plan:
                draw_plan(overlay, mask, components, regions).save(job / 'plan-preview.png')
                metadata['plan_preview'] = 'plan-preview.png'
        if result.status == 'review_required':
            track_job(job, metadata, 'review_required', elapsed_seconds=monotonic() - started)
            return job
        track_job(job, metadata, 'analyzed', elapsed_seconds=monotonic() - started)
        if analysis_only:
            return job

        output = job / 'image-000.png'
        if result.status == 'empty':
            output.write_bytes(data)
            track_job(job, metadata, 'skipped', skip_reason='empty_mask',
                      completed_at=now(), outputs=[output.name], outside_mask_verified=True,
                      elapsed_seconds=monotonic() - started)
        else:
            parameters = generation_parameters(runtime, prompt, seed, timeout, overrides,
                                               dimension_multiple=limits.multiple)
            if options.strategy == 'full-frame':
                metadata['inference_plan'] = asdict(regions[0].canvas)
            track_job(job, metadata, 'analyzed', profile=runtime.profile_name, runtime=runtime.profile,
                      model=runtime.model_name, model_config=runtime.model, comfy_url=runtime.comfy_url,
                      model_components=model_components(runtime.model),
                      parameters=parameters, feathering={'radius_pixels': options.feather_radius,
                      'method': 'clipped_gaussian' if options.feather_radius else 'disabled'})
            repaired = execute_regions(runtime, job, metadata, project_name, source, mask,
                                       components, regions, options, parameters, timeout)
            publish_repair(job, metadata, source, mask, repaired, monotonic() - started)
        write_yaml(output.with_suffix('.yaml'), metadata)
    except (Exception, KeyboardInterrupt) as error:
        uncertain = any(request['status'] == 'unknown' for request in metadata.get('requests', ()))
        track_job(job, metadata, 'unknown' if uncertain else 'failed', error=str(error),
                  elapsed_seconds=monotonic() - started)
        if isinstance(error, KeyboardInterrupt):
            raise
        raise RuntimeError(f'{error} (job: {job})') from error
    return job


def completion_statistics(project):
    statuses = {}
    for record in project.glob('inpainting/*/job.yaml'):
        metadata = yaml.safe_load(record.read_text())
        if metadata['operation'] != 'inpainting':
            continue
        status = metadata['status']
        statuses[status] = statuses.get(status, 0) + 1
    return {'successful': statuses.get('completed', 0) + statuses.get('skipped', 0),
            'total': sum(statuses.values()), 'statuses': statuses}
