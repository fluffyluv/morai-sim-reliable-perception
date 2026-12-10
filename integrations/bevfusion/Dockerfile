# Build from the repository root. No team image, simulator, data, or weights.
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel@sha256:3d614dfd422b7e43647491cbf07d6acc516c032fc49c594a94afdebd52552fb9
ARG DEBIAN_FRONTEND=noninteractive
ARG MAX_JOBS=2
ARG TORCH_CUDA_ARCH_LIST="7.5;8.6;8.9;12.0+PTX"
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 MAX_JOBS=${MAX_JOBS} \
    TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST} \
    PYTHONPATH=/opt/reference/src:/opt/reference/integrations/bevfusion/source:/opt/reference/integrations/bevfusion/upstream \
    TORCH_EXTENSIONS_DIR=/work/torch_extensions \
    MPLSETUPCFG=/opt/reference/integrations/bevfusion/matplotlib-setup.cfg
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential ca-certificates git libgl1 libglib2.0-0 \
      pkg-config libfreetype6-dev libpng-dev libqhull-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/reference
COPY LICENSE NOTICE THIRD_PARTY_NOTICES.md /opt/reference/
COPY integrations/bevfusion /opt/reference/integrations/bevfusion
COPY src/morai_reliable /opt/reference/src/morai_reliable
RUN python -m pip install pip==26.1.2 setuptools==69.5.1 wheel==0.47.0 \
    && python -m pip install -r integrations/bevfusion/requirements.txt
RUN python integrations/bevfusion/prepare_upstream.py --dependency mmcv \
    && FORCE_CUDA=1 MMCV_WITH_OPS=1 python -m pip install \
       -e integrations/bevfusion/mmcv-source --no-build-isolation
# --no-deps intentionally excludes optional Open3D/TensorBoard/PLY/segmentation
# tools; the exercised detector path has its required imports above.
RUN python integrations/bevfusion/prepare_upstream.py \
    && python -m pip install -e integrations/bevfusion/upstream --no-deps --no-build-isolation \
    && cd integrations/bevfusion/upstream \
    && FORCE_CUDA=1 python projects/BEVFusion/setup.py develop
WORKDIR /opt/reference/integrations/bevfusion
CMD ["python", "run.py", "--help"]
