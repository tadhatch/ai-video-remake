FROM python:3.12.12-slim-bookworm
ARG COMFYUI_REF=fbed745c8d7d62573b099cd61fe51cb64b9b807e
ENV PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install -y --no-install-recommends git ffmpeg libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN git init /opt/ComfyUI && git -C /opt/ComfyUI fetch --depth 1 https://github.com/Comfy-Org/ComfyUI.git "${COMFYUI_REF}" && git -C /opt/ComfyUI checkout --detach FETCH_HEAD && test "$(git -C /opt/ComfyUI rev-parse HEAD)" = "${COMFYUI_REF}"
WORKDIR /opt/ComfyUI
COPY requirements.txt constraints.txt torch-cu126.txt /opt/deployment/
RUN pip install --no-cache-dir --only-binary=:all: \
    --extra-index-url https://download.pytorch.org/whl/cu126 \
    -c /opt/deployment/constraints.txt -r /opt/deployment/torch-cu126.txt -r /opt/deployment/requirements.txt \
    && pip check \
    && python -c "import torch, torchvision, torchaudio; import comfy.cli_args; comfy.cli_args.args.cpu = True; import comfy.sd" \
    && pip freeze > /opt/deployment/resolved-environment.txt
COPY cuda_probe.py launch.py verify_models.py /opt/deployment/
RUN mkdir -p /state/user /state/temp
CMD ["python","/opt/deployment/launch.py"]
