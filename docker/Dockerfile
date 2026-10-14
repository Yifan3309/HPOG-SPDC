# 测量镜像：依赖全部钉版本，保证重建得到同一环境。
# 构建：docker build -t sc-probe:base -f docker/Dockerfile .
FROM python:3.11-slim

# 依赖清单见 requirements-container.txt（单一真相源）
ARG PIP_INDEX_URL=https://pypi.org/simple
COPY requirements-container.txt /tmp/req.txt
RUN pip install --no-cache-dir --timeout 180 --retries 10 -i ${PIP_INDEX_URL} -r /tmp/req.txt

WORKDIR /work
