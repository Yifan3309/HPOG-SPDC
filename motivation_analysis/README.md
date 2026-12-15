# Motivation Analysis

本目录回答一个问题：**"为什么需要先校准、再稀疏 probe？"** 它为目标论文
《When Does Probing Pay? Calibrated Static Priors for Fine-Grained Serverless Provisioning》
提供可复现的动机证据。

- 计划与判据：`PLAN.md`
- 术语、单位、公式：`notes/definitions.md`
- 与最近 prior work 的安全边界：`notes/prior_work_positioning.md`
- 决策流水账：`notes/decisions.md`

## 非破坏性约定

1. 只读 `results/`、`dataset/calib/profiles.json`、`paper_workspace/`；
   **本目录的脚本不得覆盖这些路径**。
2. 新数据写 `motivation_analysis/results/`，新图写 `motivation_analysis/figures/`。
3. 扩展函数的标定写 `results/profiles_extra.json`，不合并回 `dataset/calib/profiles.json`，
   除非论文明确采用。
4. 论文正文改动只在 `PLAN.md` §9 的判据成立后进行。

## 快速开始

```bash
cd /home/fan/serverless_exp
python3 motivation_analysis/scripts/m0_replay.py        # 重放现有证据，零新运行
```

真机实验需要本机 OpenWhisk standalone 已启动（`~/.wskprops` 指向它），
并遵循 `code/realtime/ow_coldstart.py` 里记录的坑：
每次冷测用全新 action 名、串行、限速（standalone 约 60 次/分钟）。

## 目录

```
notes/          定义、prior work 边界、决策记录
scripts/        M0–M6 脚本
results/        JSON/JSONL 产物
figures/        PDF/PNG
paper_drafts/   附录 LaTeX 草稿（写作阶段用）
```

## 当前状态

- [x] 目录与计划
- [x] M0 重放与分解 → `notes/m0_findings.md`, `results/m0_replay.json`,
  `figures/fig_harm_decomp.*`, `figures/fig_k_curve.*`
- [x] M1 真机 k-sweep（k=0/1 冻结 + k=4 新跑）→ `notes/m1_findings.md`,
  `results/m1_combined.json`, `figures/fig_k_curve_real.*`, `figures/fig_price_kstar.*`
- [x] M2 失败解剖（resnet OOM）→ `results/m2_failures.json`
- [x] M3 价格测量（wall-time 上界）→ `results/m3_price.json`
- [x] 现象审计（P1–P4）→ `notes/phenomenon_audit.md`, `results/phenomenon_audit.json`,
  `scripts/m_phenomena.py`
- [ ] M4 平台臂（可选）
- [ ] M5 工作流
- [ ] M6 预测与出图
