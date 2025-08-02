# Multi-stage Dockerfile for GPT-2 training and inference
FROM nvidia/cuda:11.8-devel-ubuntu20.04 AS base

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV CUDA_HOME=/usr/local/cuda
ENV PATH=${CUDA_HOME}/bin:${PATH}
ENV LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    python3-dev \
    git \
    wget \
    curl \
    vim \
    htop \
    screen \
    tmux \
    && rm -rf /var/lib/apt/lists/*

# Create symbolic link for python
RUN ln -s /usr/bin/python3 /usr/bin/python

# Upgrade pip
RUN pip3 install --upgrade pip

# Set working directory
WORKDIR /workspace

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install torch==2.0.1+cu118 torchvision==0.15.2+cu118 -f https://download.pytorch.org/whl/torch_stable.html
RUN pip install -r requirements.txt

# Training stage
FROM base AS training

# Copy source code
COPY . .

# Create necessary directories
RUN mkdir -p out data config

# Expose port for monitoring
EXPOSE 8000

# Default command for training
CMD ["python", "train.py", "config/train_gpt2_small_cloud.py"]

# Inference stage
FROM base AS inference

# Copy source code
COPY . .

# Install additional inference dependencies
RUN pip install fastapi uvicorn

# Expose port for API
EXPOSE 8000

# Default command for inference
CMD ["python", "sample.py", "--init_from=resume", "--start='Once upon a time'"]