"""生成 SeBS 测试数据（上游 benchmarks-data 为空目录）。

SeBS 的 210.thumbnailer / 311.compression 需要对象存储里的输入：
    thumbnailer: b/in/img.png          （图片）
    compression: b/in/dir1/*           （一个目录）

上游仓库不带数据，这里**用纯标准库生成**（PNG 手写 + zlib，无需 PIL），
保证 `fetch_corpora.sh` 之后即可跑通，且数据可复现。

尺寸可调：IMG_PX / DIR_FILES / DIR_KB。
"""
import os
import struct
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "corpora", "sebs", "benchmarks-data")
IMG_PX = int(os.environ.get("IMG_PX", "256"))
DIR_FILES = int(os.environ.get("DIR_FILES", "8"))
DIR_KB = int(os.environ.get("DIR_KB", "64"))


def write_png(path, px):
    """纯 stdlib 写一张 RGB PNG（渐变 + 条纹，避免被压缩得过于平凡）。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    raw = bytearray()
    for y in range(px):
        raw.append(0)                                    # filter type 0
        for x in range(px):
            raw += bytes(((x * 255) // px, (y * 255) // px,
                          255 if (x // 16 + y // 16) % 2 else 0))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    hdr = struct.pack(">IIBBBBB", px, px, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", hdr) + \
          chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b"")
    open(path, "wb").write(png)
    return len(png)


def main():
    img = os.path.join(DATA, "b", "in", "img.png")
    n = write_png(img, IMG_PX)
    print(f"  图片  {img}  ({IMG_PX}×{IMG_PX}, {n/1024:.1f} KB)")

    d = os.path.join(DATA, "b", "in", "dir1")
    os.makedirs(d, exist_ok=True)
    tot = 0
    for i in range(DIR_FILES):
        p = os.path.join(d, f"f{i}.bin")
        blob = zlib.compress(os.urandom(1024) * DIR_KB, 0)[:DIR_KB * 1024] or os.urandom(DIR_KB * 1024)
        open(p, "wb").write(blob)
        tot += len(blob)
    print(f"  目录  {d}  ({DIR_FILES} 文件, {tot/1024:.1f} KB)")


if __name__ == "__main__":
    main()
