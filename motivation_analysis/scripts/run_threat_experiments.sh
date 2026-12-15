#!/usr/bin/env bash
# 关闭 §X 三条 threat 的真机实验，顺序执行、互不并行（避免互相污染）。
#
#   price     #2 探测价格（shadow）: history_correct vs history_shadow，同会话配对，k=1
#   residual  #1 残差第三 session  : 复用 best500k_s1 的 session 0/1，只跑 session 2
#   bo        #3 BO 预算配对        : bo_online(k=1) vs bo_online4(k=4)，同会话
#
# 断点续跑
# --------
# 三个阶段都可重复执行：每个 run 在**每个 session 结束**时落盘，重跑时
# 已完成（windows x policies 行齐全）的 session 自动跳过；未完成的 session
# 会从窗口 0 重跑（策略状态是顺序的，无法在 session 中间恢复）。
# 因此中断最多损失一个正在跑的 session（≈10–20 min）。
#
# 用法
# ----
#   # 全跑（默认）
#   nohup motivation_analysis/scripts/run_threat_experiments.sh \
#       > motivation_analysis/logs/threat_runs.log 2>&1 &
#
#   # 只补 BO
#   PHASES=bo motivation_analysis/scripts/run_threat_experiments.sh
#
#   # 进度
#   python3 motivation_analysis/scripts/threat_status.py
#
# 安全停止
# --------
# 前台运行时 Ctrl-C 即可（trap 会打印状态并退出）。后台运行时**不要**用
# SIGINT（`&` 启动的后台任务会忽略它），用：
#   pkill -TERM -f ow_policy_eval.py     # 先停 run
#   pkill -TERM -f run_threat_experiments.sh
# 已完成的 session 不会丢。
set -u
cd "$(dirname "$0")/../.." || exit 1

PY=./.venv-gate/bin/python
FNS="fb_matmul fb_face_detection sebs_110_dynamic_html xfb_text_encrypt xfb_multimedia_resnet"
PHASES="${PHASES:-price,residual,bo}"

stamp() { echo; echo "=============== $* @ $(date -Is) ==============="; }
wants() { case ",$PHASES," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }

on_stop() {
    echo
    echo "!!! interrupted @ $(date -Is); finished sessions are on disk."
    "$PY" motivation_analysis/scripts/threat_status.py || true
    echo "Resume with: PHASES=$PHASES $0"
    exit 130
}
trap on_stop INT TERM

stamp "threat runs (phases: $PHASES)"
"$PY" motivation_analysis/scripts/threat_status.py || true

if wants price; then
    stamp "#2 shadow probe price (k=1)"
    "$PY" -u code/realtime/ow_policy_eval.py \
        --functions $FNS --policies history_correct history_shadow \
        --pattern sine --windows 8 --sessions 3 --probe-budget 1 \
        --outdir results/ext/realtime/shadow --tag shadow_k1 || echo "phase price failed"
fi

if wants residual; then
    stamp "#1 residual held-out session 2"
    mkdir -p results/ext/realtime_k3
    for f in results/ext/realtime/ow_residual_best500k_s1_*_sine.json; do
        cp -n "$f" results/ext/realtime_k3/
    done
    "$PY" -u code/realtime/run_real_residual.py \
        --functions $FNS --windows 8 --sessions 3 \
        --policies history_correct probe_random_order spdc_residual \
        --probe-budget 1 --tag residual_best500k_s1 \
        --residual-model results/ext/models/sweep_500000_s1/ppo_residual_s1_best.zip \
        --outdir results/ext/realtime_k3 || echo "phase residual failed"
fi

if wants bo; then
    stamp "#3 BO budget pairing (k=1 vs k=4)"
    "$PY" -u code/realtime/ow_policy_eval.py \
        --functions $FNS --policies bo_online bo_online4 \
        --pattern sine --windows 8 --sessions 3 --probe-budget 1 \
        --outdir results/ext/realtime/bo_pair --tag bo_pair || echo "phase bo failed"
fi

stamp "ALL DONE"
"$PY" motivation_analysis/scripts/threat_status.py || true
