#!/usr/bin/env python3
"""改 OpenWhisk standalone 的配额/上限配置（幂等，自动备份）。

改四件事：
  1. config.limits-actions-invokes-perMinute  → 大额度（默认 60 太小）
  2. config.limits-actions-invokes-concurrent → 大额度（默认 30）
  3. **主配置树**的系统级上限（关键：走 pureconfig 的 MemoryLimit/TimeLimit，
     不是 whisk.config 那套 WhiskConfig 映射 —— 后者覆盖不到这两个）：
        whisk.memory.max      = MEMMAX m      （单 action 内存上限，默认 512m 会挡住 1024+）
        whisk.time-limit.max  = TMEMAX s      （单 action 超时上限，默认 5m 会挡住 900s）
  4. container-pool.user-memory / user-cpus
      —— 让 action 容器拿到"按内存比例"的 CPU 硬限额（AWS Lambda 的 memory→vCPU 模型）：
         cpuLimit(mem) = userCpus × mem / userMemory
         例：userMemory=4096m, userCpus=8 → 512MB=1核, 256MB=0.5核（对齐 env MEM_SHARE_MB_PER_CORE=512）。

⚠️ 早期版本写的 `limits-actions-memory-max` 是**空操作**：它经 configKey() 变成
   `whisk-config.limits.actions.memory.max`，全仓库无消费者 → maxActionMemory 仍是 512。
   本脚本会顺手删掉这个残留行。

用法：
  python3 analysis/realtime/patch_ow_config.py                 # 默认路径
  OW_CONF=/path/to/standalone.conf python3 analysis/realtime/patch_ow_config.py
  PM=100000 CONC=200 MEMMAX=2048 TMEMAX=900 UMEM=4096 UCPU=8 python3 .../patch_ow_config.py

改完需要重启 OpenWhisk（`./start_openwhisk.sh`）才生效。
"""
import os
import re
import shutil
import sys

DEFAULT = os.path.expanduser("~/openwhisk/core/standalone/src/main/resources/standalone.conf")
BUILD = os.path.expanduser("~/openwhisk/core/standalone/build/resources/main/standalone.conf")

PM = os.environ.get("PM", "100000")        # invokes/min
CONC = os.environ.get("CONC", "200")       # concurrent invocations
MEMMAX = os.environ.get("MEMMAX", "2048")  # whisk.memory.max（系统级 action 内存上限）
TMEMAX = os.environ.get("TMEMAX", "900")   # whisk.time-limit.max（action 超时上限，秒）
UMEM = os.environ.get("UMEM", "4096")      # container-pool.user-memory (MB)
UCPU = os.environ.get("UCPU", "8")         # container-pool.user-cpus

INJECT = f"""  # >>> injected by analysis/realtime/patch_ow_config.py
  memory {{
    max = {MEMMAX} m
  }}
  time-limit {{
    max = {TMEMAX} s
  }}
  container-pool {{
    user-memory = {UMEM} m
    user-cpus = {UCPU}
  }}
  # <<< injected
"""


def patch_one(path):
    if not os.path.exists(path):
        print(f"  SKIP (不存在): {path}")
        return False
    src = open(path, encoding="utf-8").read()
    orig = src

    # 1) 配额（WhiskConfig 映射，走 whisk-config.* 系统属性）
    src = re.sub(r"limits-actions-invokes-perMinute\s*=\s*\d+",
                 f"limits-actions-invokes-perMinute = {PM}", src)
    src = re.sub(r"limits-actions-invokes-concurrent\s*=\s*\d+",
                 f"limits-actions-invokes-concurrent = {CONC}", src)

    # 1b) 删掉空操作残留行（无效 key）
    src = re.sub(r"\n[ \t]*limits-actions-memory-max[ \t]*=[^\n]*", "", src)

    # 2) 去掉旧的注入块（幂等），再插到 controller 锚点前
    src = re.sub(r"\n  # >>> injected by analysis/realtime/patch_ow_config\.py\n(?:.*\n)*?  # <<< injected\n",
                 "\n", src, count=1)
    anchor = re.search(r"^  controller \{", src, flags=re.M)
    if not anchor:
        print(f"  FAIL 找不到 'controller {{' 锚点: {path}")
        return False
    src = src[:anchor.start()] + INJECT + src[anchor.start():]

    if src == orig:
        print(f"  未变: {path}")
        return False
    shutil.copyfile(path, path + ".bak")
    open(path, "w", encoding="utf-8").write(src)
    print(f"  已改（备份 .bak）: {path}")
    return True


def main():
    conf = os.environ.get("OW_CONF", DEFAULT)
    print(f"改配置: perMinute={PM}  concurrent={CONC}  memory-max={MEMMAX}m  "
          f"time-max={TMEMAX}s  user-memory={UMEM}m  user-cpus={UCPU}")
    n = 0
    targets = [conf]
    if os.environ.get("SKIP_BUILD") != "1" and os.path.exists(BUILD) and BUILD != conf:
        targets.append(BUILD)                     # 同时改 build 副本（若存在）
    for p in targets:
        n += patch_one(p)
    print(f"\n完成（{n} 个文件改动）。**重启 OpenWhisk 才生效**：")
    print("  cd ~/openwhisk && ./start_openwhisk.sh")
    if n == 0:
        print("（没改任何文件——检查路径是否存在、或是否已是目标值）")
        sys.exit(1)


if __name__ == "__main__":
    main()
