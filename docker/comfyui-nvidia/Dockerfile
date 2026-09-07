# CUDA 12.6 / PyTorch 2.7 retains support for the RTX 2070 Super (Turing).
FROM pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime
ARG COMFYUI_REF=v0.3.50
RUN apt-get update && apt-get install -y --no-install-recommends git ffmpeg libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN git clone --branch ${COMFYUI_REF} --depth 1 https://github.com/Comfy-Org/ComfyUI.git /opt/ComfyUI
WORKDIR /opt/ComfyUI
# Preserve the CUDA-compatible torch family supplied by the base image.
RUN pip freeze | grep -E '^(torch|torchvision|torchaudio)==' > /tmp/torch-constraints.txt && pip install --no-cache-dir -c /tmp/torch-constraints.txt -r requirements.txt
EXPOSE 8188
CMD ["python", "main.py", "--listen", "0.0.0.0", "--port", "8188", "--lowvram", "--disable-auto-launch"]
