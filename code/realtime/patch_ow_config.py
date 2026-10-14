#!/usr/bin/env python3
"""改 OpenWhisk standalone 的配额配置（幂等，自动备份）。

改三件事（都写在 whisk { } 块里）：
  1. config.limits-actions-invokes-perMinute  → 大额度（默认 60 太小）
  2. config.limits-actions-invokes-concurrent → 大额度（默认 30）
  3. 新增 container-pool.user-memory / user-cpus
     —— 让 action 容器拿到"按内存比例"的 CPU 硬限额（AWS Lambda 的 memory→vCPU 模型）：
        cpuLimit(mem) = userCpus × mem / userMemory
        例：userMemory=2048m, userCpus=8 → 512MB=2核, 256MB=1核。

用法：
  python3 analysis/realtime/patch_ow_config.py                 # 默认路径
  OW_CONF=/path/to/standalone.conf python3 analysis/realtime/patch_ow_config.py
  PM=100000 CONC=200 UMEM=2048 UCPU=8 python3 analysis/realtime/patch_ow_config.py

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
UMEM = os.environ.get("UMEM", "2048")      # container-pool.user-memory (MB)
UCPU = os.environ.get("UCPU", "8")         # container-pool.user-cpus
MEMMAX = os.environ.get("MEMMAX", "4096")  # limits-actions-memory-max（默认 512m 会挡住 1024+）

POOL_BLOCK = f"""  container-pool {{
    # >>> injected by analysis/realtime/patch_ow_config.py
    user-memory = {UMEM} m
    user-cpus = {UCPU}
    # <<< injected
  }}
"""


def patch_one(path):
    if not os.path.exists(path):
        print(f"  SKIP (不存在): {path}")
        return False
    src = open(path, encoding="utf-8").read()
    orig = src

    # 1) 配额
    src = re.sub(r"limits-actions-invokes-perMinute\s*=\s*\d+",
                 f"limits-actions-invokes-perMinute = {PM}", src)
    src = re.sub(r"limits-actions-invokes-concurrent\s*=\s*\d+",
                 f"limits-actions-invokes-concurrent = {CONC}", src)

    # 1b) **单 action 内存上限**（默认 512m，会挡住 1024/2048 档）
    if re.search(r"limits-actions-memory-max\s*=", src):
        src = re.sub(r"limits-actions-memory-max\s*=\s*[\d.]+\s*m?",
                     f"limits-actions-memory-max = {MEMMAX} m", src)
    else:
        m = re.search(r"^(\s*)limits-actions-invokes-concurrent\s*=.*$", src, flags=re.M)
        if m:
            src = src[:m.end()] + f"\n{m.group(1)}limits-actions-memory-max = {MEMMAX} m" + src[m.end():]
        else:
            print(f"  WARN 找不到插 memory-max 的锚点: {path}")

    # 2) container-pool 覆盖（幂等：先删旧的注入块）
    src = re.sub(r"\n  container-pool \{\n(?:.*\n)*?  \}\n", "\n", src, count=1)
    anchor = re.search(r"^  controller \{", src, flags=re.M)
    if not anchor:
        print(f"  FAIL 找不到 'controller {{' 锚点: {path}")
        return False
    src = src[:anchor.start()] + POOL_BLOCK + src[anchor.start():]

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
          f"user-memory={UMEM}m  user-cpus={UCPU}")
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
