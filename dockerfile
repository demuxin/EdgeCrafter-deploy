FROM ubuntu:22.04 as build

ENV DEBIAN_FRONTEND=noninteractive
ENV LC_ALL C.UTF-8
ENV LANG C.UTF-8

# 设置工作目录
RUN mkdir -p /code
WORKDIR /code

# 【修复步骤 1】：在使用默认源的情况下，先安装 HTTPS 证书支持
RUN apt-get update && apt-get install -y ca-certificates && rm -rf /var/lib/apt/lists/*

# 更换镜像源
RUN echo "deb http://mirrors.tencent.com/ubuntu/ jammy main restricted universe multiverse" > /etc/apt/sources.list && \
    echo "deb http://mirrors.tencent.com/ubuntu/ jammy-security main restricted universe multiverse" >> /etc/apt/sources.list && \
    echo "deb http://mirrors.tencent.com/ubuntu/ jammy-updates main restricted universe multiverse" >> /etc/apt/sources.list && \
    echo "deb http://mirrors.tencent.com/ubuntu/ jammy-backports main restricted universe multiverse" >> /etc/apt/sources.list && \
    echo "deb http://mirrors.tencent.com/ubuntu/ jammy-proposed main restricted universe multiverse" >> /etc/apt/sources.list

# --- Install package dependencies
RUN apt-get update --yes --fix-missing && \
    apt-get install --yes --quiet --no-install-recommends \
      python3.11-dev \
      python3.11-distutils \
      curl \
      vim \
      git \
      wget \
      gnupg \
      dpkg \
      libffi-dev \
      libssl-dev \
      libx11-dev \
      libxxf86vm-dev \
      libxcursor-dev \
      libxi-dev \
      libxrandr-dev \
      libxinerama-dev \
      libglew-dev \
      subversion \
      libmysqlclient-dev && \
      rm -rf /var/lib/apt/lists/* 


# 添加 NVIDIA CUDA/TensorRT 官方仓库
RUN wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb \
    -O /tmp/cuda-keyring.deb && \
    dpkg -i /tmp/cuda-keyring.deb && \
    rm /tmp/cuda-keyring.deb && \
    apt-get update

# 设置 Python 3.11 为默认
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.11 10 && \
    update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 10

# 安装 pip for python 3.11
RUN curl https://bootstrap.pypa.io/get-pip.py -o get-pip.py && \
    python3.11 get-pip.py && \
    rm get-pip.py
    
RUN pip3 config set global.index-url https://mirrors.cloud.tencent.com/pypi/simple

# 安装 PyTorch 2.6.0 (CUDA 12.4)
RUN pip3 install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu129

# 本项目配置
RUN apt-get install --yes libglib2.0-dev && rm -rf /var/lib/apt/lists/* 

COPY requirements.txt /code/requirements.txt

RUN pip install -r /code/requirements.txt

RUN rm -rf /code/*
