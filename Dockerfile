FROM nvcr.io/nvidia/tritonserver:24.08-pyt-python-py3
LABEL com.amazonaws.sagemaker.capabilities.accept-bind-to-port=true
LABEL com.amazonaws.sagemaker.capabilities.multi-models=true


RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y \
    curl unzip git wget nano nginx \
    libgl1 libglib2.0-0 libxext6 libsm6 \
    python3.10-venv \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /venv


ENV PATH=/opt/program:/venv/bin:$PATH
ENV PYTHONUNBUFFERED=TRUE
ENV PYTHONDONTWRITEBYTECODE=TRUE
ENV CUDA_HOME=/usr/local/cuda


WORKDIR /opt
RUN mkdir torch_home
RUN mkdir hf_home
RUN mkdir home


COPY requirements.txt /opt/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt


# Copy everything
COPY . /opt/program
WORKDIR /opt/program

# Make startup script executable
RUN chmod +x /opt/program/startup.sh

ENTRYPOINT ["/bin/bash", "/opt/program/startup.sh"]
