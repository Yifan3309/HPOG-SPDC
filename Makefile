# serverless_exp —— 一条命令复现整条流水线
IMAGE ?= sc-probe:base
REPS  ?= 3
SESSIONS ?= 3
# 国内机器建议：make image PIP_INDEX=https://mirrors.aliyun.com/pypi/simple/
PIP_INDEX ?= https://pypi.org/simple
OW_DIR ?= $(HOME)/openwhisk          # OpenWhisk 源码目录（真机实验用）

.PHONY: help check fetch image freeze measure retest dataset validate \
        ow-setup ow-up ow-check ow-image real coldstart all clean

help:
	@echo "make fetch     拉取第三方语料（版本锁定，见 CORPORA.lock）"
	@echo "make image     构建测量镜像 $(IMAGE)（国内加 PIP_INDEX=https://mirrors.aliyun.com/pypi/simple/）"
	@echo "make freeze    从镜像导出精确版本 → requirements-container.lock.txt"
	@echo "make check     自依赖检查（无外部路径 / 无未声明依赖）"
	@echo "--- 真机复现（可选）---"
	@echo "make ow-setup   拉取 OpenWhisk 源码（首次，需 Java 11 + Docker + 网络）"
	@echo "make ow-up      启动单机 OpenWhisk standalone（前台）"
	@echo "make ow-check   探通（应打印 python runtime = python:3.11）"
	@echo "make ow-image   给官方 python runtime 补 numpy（real/coldstart 会自动做）"
	@echo "make real       真机核验：多核缩放"
	@echo "make coldstart  真机核验：冷启动 vs 离线 import_ms"
	@echo "make measure   全量测量一轮（REPS=$(REPS)）"
	@echo "make retest    test-retest 共 $(SESSIONS) 轮（验证标签稳定性）"
	@echo "make dataset   构建数据集制品"
	@echo "make validate  三层验证"
	@echo "make all       fetch → image → retest → dataset → validate"

check:
	python3 scripts/check_selfcontained.py

fetch:
	./scripts/fetch_corpora.sh

image:
	docker build -t $(IMAGE) --build-arg PIP_INDEX_URL=$(PIP_INDEX) -f docker/Dockerfile .

freeze:
	docker run --rm $(IMAGE) pip freeze > requirements-container.lock.txt
	@echo "已写 requirements-container.lock.txt"

measure:
	REPS=$(REPS) python3 code/measure/run_all.py

retest:
	@for s in $$(seq 1 $(SESSIONS)); do \
	  echo "=== session $$s / $(SESSIONS) ==="; \
	  REPS=$(REPS) python3 code/measure/run_all.py --session $$s; \
	done

dataset:
	python3 dataset/build.py --verify

validate:
	python3 dataset/validate.py

# 真机核验（需本地 OpenWhisk + 补了 numpy 的 runtime 镜像，见 README）
ow-setup:
	@test -d $(OW_DIR) || git clone --depth 1 https://github.com/apache/openwhisk.git $(OW_DIR)
	@echo "OpenWhisk 源码: $(OW_DIR)"
	@echo "下一步: make ow-up   （首次会触发 gradle 构建，需数分钟）"

ow-up:
	OPENWHISK_DIR=$(OW_DIR) ./scripts/start_openwhisk.sh

ow-check:
	python3 code/realtime/owbench.py probe

ow-image:
	docker build -t sc-ow-python-np:nightly -f code/realtime/Dockerfile.owpython code/realtime
	docker tag sc-ow-python-np:nightly openwhisk/action-python-v3.11:nightly

# 真机实验：自动先补 numpy runtime（否则 action 会 "Cannot start action"）
real: ow-image
	python3 code/realtime/ow_real.py

coldstart: ow-image
	python3 code/realtime/ow_coldstart.py

all: check fetch image retest dataset validate

clean:
	@echo "只删可再生产物；语料与代码不动"
	rm -rf results/raw dataset/reports
