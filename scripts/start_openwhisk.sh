#!/usr/bin/env bash
# 启动单机 OpenWhisk standalone（真机复现用）。
#
# 前提：① 已 clone OpenWhisk 源码（make ow-setup）② Java 11 ③ Docker 可用
# 用法：OPENWHISK_DIR=~/openwhisk ./scripts/start_openwhisk.sh
# 注意：前台运行；首次会触发 gradle 构建与依赖下载（数分钟）。
set -euo pipefail

# Java 11 路径，可按需修改，或运行时用 JAVA_HOME_11=... 覆盖
JAVA_HOME_11="${JAVA_HOME_11:-/usr/lib/jvm/java-11-openjdk-amd64}"

# OpenWhisk 项目目录，默认取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPENWHISK_DIR="${OPENWHISK_DIR:-$SCRIPT_DIR}"

# 如果默认路径不存在，尝试自动查找 Java 11
if [ ! -x "$JAVA_HOME_11/bin/java" ]; then
  if command -v update-alternatives >/dev/null 2>&1; then
    detected="$(update-alternatives --list java 2>/dev/null \
      | grep -E 'java-11|jdk-11' \
      | head -n1 \
      | sed 's:/bin/java$::' || true)"
    if [ -n "$detected" ] && [ -x "$detected/bin/java" ]; then
      JAVA_HOME_11="$detected"
    fi
  fi
fi

if [ ! -x "$JAVA_HOME_11/bin/java" ]; then
  echo "错误: 找不到 Java 11: $JAVA_HOME_11/bin/java" >&2
  echo "请安装 openjdk-11-jdk，或这样指定路径：" >&2
  echo "  JAVA_HOME_11=/path/to/java11 ./start-openwhisk.sh" >&2
  exit 1
fi

export JAVA_HOME="$JAVA_HOME_11"
export PATH="$JAVA_HOME/bin:$PATH"

echo "使用 JAVA_HOME=$JAVA_HOME"
java -version

# 简单检查 Docker 是否可用
if ! docker info >/dev/null 2>&1; then
  echo "警告: Docker 未运行或当前用户无权访问 Docker，OpenWhisk 可能启动失败。" >&2
fi

cd "$OPENWHISK_DIR"

# 如果有额外参数，全部作为 bootRun 的 --args 传入
# 例如：./start-openwhisk.sh -m runtimes.json
if [ "$#" -gt 0 ]; then
  exec ./gradlew -Dorg.gradle.java.home="$JAVA_HOME" core:standalone:bootRun --args="$*"
else
  exec ./gradlew -Dorg.gradle.java.home="$JAVA_HOME" core:standalone:bootRun
fi
