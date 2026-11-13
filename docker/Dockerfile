FROM nvidia/cuda:13.2.0-cudnn-devel-ubuntu22.04
ENV PYTHONUNBUFFERED=1 PYTHONHASHSEED=42 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
    USE_TF=0 USE_FLAX=0 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends python3 python3-pip python3-dev ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /code
COPY requirements-kaggle.txt /code/requirements.txt
# CUDA12.8 PyTorch supports Blackwell/RTX5090; the host driver also supports it.
RUN python3 -m pip install --no-cache-dir torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
RUN python3 -m pip install --no-cache-dir -r /code/requirements.txt ctranslate2==4.6.0 jupyterlab==4.4.10
COPY docker/fetch_models.py /code/fetch_models.py
COPY docker/model-revisions.json /code/model-revisions.json
# Network is used only while building; all model files are baked into the image.
RUN python3 /code/fetch_models.py
COPY lifemate /code/lifemate
COPY assets/adapter /models/adapter
COPY assets/result_exports.json /models/result_exports.json
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
COPY docker/predict.sh docker/start_jupyter.sh docker/predict_notebook.ipynb /code/
COPY training_code /code/training_code
COPY build-manifest.json /code/build-manifest.json
RUN mkdir -p /result && chmod +x /code/predict.sh /code/start_jupyter.sh
CMD ["/bin/bash", "/code/predict.sh"]
