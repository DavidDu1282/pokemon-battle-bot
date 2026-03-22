# Use NVIDIA PyTorch image with CUDA support
FROM nvcr.io/nvidia/pytorch:26.02-py3

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
# Exclude torch/torchvision — NVIDIA base image provides optimized builds.
COPY requirements.txt pyproject.toml ./
RUN pip install --upgrade pip && \
    pip install --upgrade "numpy==2.2.5" && \
    grep -vE "^(torch|torchvision|--find-links|-e \.|numpy)" requirements.txt | \
    pip install -r /dev/stdin

# Copy the entire project
COPY . .

# Install the project package itself
RUN pip install -e . --no-deps

# Create necessary directories
RUN mkdir -p logs checkpoints artifacts data

# Set environment variables
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

# Default command
CMD ["bash"] 