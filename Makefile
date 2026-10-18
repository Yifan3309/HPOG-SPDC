# serverless_exp —— 一条命令复现整条流水线
IMAGE ?= sc-probe:base
REPS  ?= 3
RS ?= 2
SESSIONS ?= 3
# 国内机器建议：make image PIP_INDEX=https://mirrors.aliyun.com/pypi/simple/
PIP_INDEX ?= https://pypi.org/simple
OW_DIR ?= $(HOME)/openwhisk          # OpenWhisk 源码目录（真机实验用）
MAMBA_PY ?= /home/fan/miniconda3/envs/mamba/bin/python   # 有 torch/SB3/gymnasium
# gate 用 venv：继承 mamba 的 torch/SB3 + 覆盖 numpy<2（torch 2.0.1 与 numpy2 不兼容）
GATE_PY ?= $(CURDIR)/.venv-gate/bin/python

.PHONY: help check fetch image freeze measure retest dataset validate \
        ow-setup ow-up ow-check ow-image ow-mem ow-calib real coldstart real-c \
        preflight gate all clean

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
	@echo "make ow-mem     真机标定：验证 mem→CPU 份额映射（mem/512）"
	@echo "make ow-calib   真机标定：CALO warm/cold/burst 三表（换平台重标定）"
	@echo "make real       真机核验：多核缩放"
	@echo "make coldstart  真机核验：冷启动 vs 离线 import_ms"
	@echo "make real-c     真机决策验证（目标 C）：mem×timeout 空间，FN=<函数> W=<窗口数>"
	@echo "make measure   全量测量一轮（REPS=$(REPS)）"
	@echo "make retest    test-retest 共 $(SESSIONS) 轮（验证标签稳定性）"
	@echo "make dataset   构建数据集制品"
	@echo "make validate  三层验证"
	@echo "make preflight PPO 仿真前预备检查（标定/环境/依赖/gate）"
	@echo "make gate      Phase-2 Gate：PPO 消融 + 基线（QUICK=1 冒烟）"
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

# 仿真环境冒烟（ENV_SPEC §7：仅跑通不判胜负）
smoke:
	python3 code/experiments/run_smoke.py

# PPO 仿真前预备检查（标定契约/质量/mem 轴/环境/依赖/gate 就绪）
preflight:
	python3 code/experiments/preflight.py

# Phase-2 Gate：Try-1（load_only/static_only/n_only/static_n）+ 基线（含 bo_online）
# 需 .venv-gate；QUICK=1 冒烟，N_ENVS 并行 env（默认 8），BO_BUDGET 探测预算（默认 8）
gate:
	$(GATE_PY) code/experiments/run_gate.py $(if $(QUICK),--quick,) $(if $(N_ENVS),--n-envs $(N_ENVS),) $(if $(BO_BUDGET),--bo-budget $(BO_BUDGET),) $(if $(NOISE),--noise $(NOISE),)

# 静态先验 LOO 报告（学习式 g(HPOG,n)→画像）
prior:
	$(GATE_PY) code/faasenv/static_prior.py

# M4：RL 探测预算策略（ours）
rl-probe:
	$(GATE_PY) code/experiments/run_rl_probe.py $(if $(QUICK),--quick,) $(if $(K_MAX),--k-max $(K_MAX),) $(if $(NOISE),--noise $(NOISE),)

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
	docker build -t sc-ow-python-np:nightly -f code/realtime/Dockerfile.owpython .
	docker tag sc-ow-python-np:nightly openwhisk/action-python-v3.11:nightly

# 真机实验：自动先补 numpy runtime（否则 action 会 "Cannot start action"）
real: ow-image
	python3 code/realtime/ow_real.py

# 真机标定：验证 env 的 mem/512 份额映射（standalone.conf 已由 patch_ow_config.py 对齐）
ow-mem: ow-image
	python3 code/realtime/ow_mem_calibrate.py

# 真机标定：CALO 格式 warm/cold/burst（memories 128 256 512 1024）
ow-calib: ow-image
	python3 code/realtime/ow_calibrate.py --memories 128 256 512 1024 --timeouts 60 300

coldstart: ow-image
	python3 code/realtime/ow_coldstart.py

# 真机决策验证（目标 C）：mem×timeout(16档)，workload 回放，比较 provider_default/greedy/genie_fixed
# 注意：真机 OW 只能设 mem/timeout（--cpu-shares，core 不可设）；c_eff=mem/512
FN ?= fb_matmul
W  ?= 8
FNS ?= fb_matmul fb_face_detection sebs_110_dynamic_html xfb_text_encrypt xfb_multimedia_resnet
POLS ?= provider_default greedy genie_fixed prior_only history_correct correct_probe bo_online probe_random_order
S  ?= 3
real-c: ow-image
	$(GATE_PY) code/realtime/ow_policy_eval.py --function $(FN) --windows $(W)

# 真机扩规模：5 函数 × W 窗 × S 会话 × 8 策略（复用已构建镜像，不重建）
real-scale:
	$(GATE_PY) -u code/realtime/ow_policy_eval.py --functions $(FNS) --policies $(POLS) \
		--pattern sine --windows $(W) --sessions $(S) --probe-budget 1

summary:
	$(GATE_PY) code/realtime/ow_scale_summary.py

# 拓展（纯仿真）：残差 PPO pilot（std / held-out bias / R4）
rl-residual:
	$(GATE_PY) code/experiments/run_rl_residual.py

# 主体真机结果：配对 bootstrap + 修正 probe/deploy 计数（不覆盖冻结产物）
paired:
	$(GATE_PY) code/realtime/ow_paired_analysis.py

# 拓展：训练 + 真机残差 PPO（只写 results/ext，不覆盖主结果）
train-residual:
	$(GATE_PY) code/experiments/train_rl_residual_models.py --seeds 0 \
		--timesteps 50000 --save-dir results/ext/models --parity

real-residual:
	$(GATE_PY) -u code/realtime/run_real_residual.py --functions $(FNS) \
		--windows $(W) --sessions $(RS) \
		--policies history_correct probe_random_order spdc_residual

real-residual-smoke:
	$(GATE_PY) -u code/realtime/run_real_residual.py \
		--functions fb_matmul xfb_text_encrypt --windows 3 --sessions 1 \
		--policies history_correct probe_random_order spdc_residual \
		--outdir results/ext/realtime --tag residual_smoke --no-resume

residual-summary:
	$(GATE_PY) code/realtime/ow_residual_real_summary.py

all: check fetch image retest dataset validate

clean:
	@echo "只删可再生产物；语料与代码不动"
	rm -rf results/raw dataset/reports
