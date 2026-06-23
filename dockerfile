FROM ubuntu:22.04 as build

ENV DEBIAN_FRONTEND=noninteractive
ENV LC_ALL C.UTF-8
ENV LANG C.UTF-8

# 设置工作目录
# WORKDIR /

# # -p 选项会确保父目录 /video_shock 存在。
# RUN mkdir co-tracker # RUN mkdir -p co-tracker

RUN mkdir -p /code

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
      libmysqlclient-dev  && \
      rm -rf /var/lib/apt/lists/* 

# rm -rf /var/lib/apt/lists/* 这个命令用于删除 /var/lib/apt/lists/ 目录中的所有文件。

# make python3.11 the default python
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.11 10 && \
    update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 10


# install pip for python 3.11 --insecure禁用 SSL 证书验证
RUN curl --insecure https://bootstrap.pypa.io/get-pip.py -o get-pip.py && \
    python3.11 get-pip.py && \
    rm get-pip.py
    
RUN pip3 install -i https://mirrors.cloud.tencent.com/pypi/simple --upgrade pip

RUN pip3 config set global.index-url https://mirrors.cloud.tencent.com/pypi/simple

# # 在容器中执行 pip install -e . 命令
# RUN pip install -e .

# COPY requirements.txt .

# RUN pip install --upgrade --force-reinstall --no-cache-dir -r requirements.txt

# RUN rm -f requirements.txt
