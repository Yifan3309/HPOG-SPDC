"""Build OpenWhisk action packages for the five paper functions.

Only code + light assets go into the action zip; heavy assets (ResNet model,
ImageNet labels, face sample video) are baked into the runtime image under
/opt/ow_assets by code/realtime/Dockerfile.owpython.
"""
import os
import shutil
import zipfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BUILD = "/tmp/ow_actions_build"
ASSETS = "/opt/ow_assets"

SEBS = os.path.join(ROOT, "corpora/sebs/benchmarks/100.webapps/110.dynamic-html/python")
ENCRYPT = os.path.join(ROOT, "corpora/xfbench/functions/text/encrypt")
RESNET = os.path.join(ROOT, "corpora/xfbench/functions/multimedia/resnet")
FACE = os.path.join(ROOT, "corpora/functionbench/openwhisk/cpu-memory/model_serving/ml_video_face_detection")
FB_MATMUL = os.path.join(ROOT, "corpora/functionbench/openwhisk/cpu-memory/matmul/function.py")

_SERWO_STUB = '''import sys, types

class SerWOObject:
    def __init__(self, body=None, metadata=None, objects=None, basepath="/action/"):
        self._body = body; self._metadata = metadata or {}; self._objects = objects or []
        self._basepath = basepath
    def get_body(self): return self._body
    def get_metadata(self): return self._metadata
    def get_objects(self): return self._objects
    def get_basepath(self): return self._basepath

parts = ["python", "src", "utils", "classes", "commons"]
for i in range(len(parts)):
    name = ".".join(parts[: i + 1])
    m = types.ModuleType(name); m.__path__ = []; sys.modules[name] = m
    if i > 0:
        setattr(sys.modules[".".join(parts[:i])], parts[i], m)
leaf = types.ModuleType("python.src.utils.classes.commons.serwo_objects")
leaf.SerWOObject = SerWOObject
sys.modules["python.src.utils.classes.commons.serwo_objects"] = leaf
setattr(sys.modules["python.src.utils.classes.commons"], "serwo_objects", leaf)
'''

_ENCRYPT_MAIN = _SERWO_STUB + '''
from encrypt import user_function

def main(event):
    return user_function(SerWOObject(body=event)).get_body()
'''

_RESNET_MAIN = _SERWO_STUB + '''
import os
ACTION_DIR = os.path.dirname(os.path.abspath(__file__))
BASE = "/tmp/resnet_deps/"
MODEL = BASE + "dependencies/model/resnet50v2.onnx"
LABELS = BASE + "dependencies/data/imagenet_classes.txt"
os.makedirs(os.path.dirname(MODEL), exist_ok=True)
os.makedirs(os.path.dirname(LABELS), exist_ok=True)
if not os.path.exists(MODEL):
    os.symlink("/opt/ow_assets/resnet50v2.onnx", MODEL)
if not os.path.exists(LABELS):
    os.symlink("/opt/ow_assets/imagenet_classes.txt", LABELS)

from resnet import user_function

def main(event):
    return user_function(SerWOObject(body=event, basepath=BASE)).get_body()
'''

_FACE_MAIN = '''import os, sys, types, shutil
import cv2

DATA = "/opt/ow_assets"
OUT = "/tmp/face_out"

class _S3:
    def download_file(self, bucket, key, path):
        if key.endswith(".xml"):
            src = os.path.join(cv2.data.haarcascades, key)
        else:
            src = os.path.join(DATA, key)
        shutil.copyfile(src, path)
    def upload_file(self, path, bucket, key):
        os.makedirs(OUT, exist_ok=True)
        shutil.copyfile(path, os.path.join(OUT, os.path.basename(key)))

class _Boto3(types.ModuleType):
    def client(self, *a, **k):
        return _S3()

sys.modules["boto3"] = _Boto3("boto3")

from function import main as _main

def main(event):
    return _main(event)
'''

_SEBS_MAIN = '''from function import handler

def main(event):
    out = handler(event)
    return {"html_len": len(out.get("result", ""))}
'''


def _stage(name):
    d = os.path.join(BUILD, name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    return d


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def _zip(src_dir, name):
    out = os.path.join(BUILD, name + ".zip")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(src_dir):
            for f in files:
                p = os.path.join(root, f)
                z.write(p, os.path.relpath(p, src_dir))
    return out


def build(name):
    """Return the deployable path (zip) for a function; build once per process."""
    if name == "fb_matmul":
        return FB_MATMUL
    d = _stage(name)
    if name == "sebs_110_dynamic_html":
        shutil.copy(os.path.join(SEBS, "function.py"), d)
        shutil.copytree(os.path.join(SEBS, "templates"), os.path.join(d, "templates"))
        _write(os.path.join(d, "__main__.py"), _SEBS_MAIN)
    elif name == "xfb_text_encrypt":
        shutil.copy(os.path.join(ENCRYPT, "encrypt.py"), d)
        _write(os.path.join(d, "__main__.py"), _ENCRYPT_MAIN)
    elif name == "xfb_multimedia_resnet":
        shutil.copy(os.path.join(RESNET, "resnet.py"), d)
        _write(os.path.join(d, "__main__.py"), _RESNET_MAIN)
    elif name == "fb_face_detection":
        shutil.copy(os.path.join(FACE, "function.py"), d)
        _write(os.path.join(d, "__main__.py"), _FACE_MAIN)
    else:
        raise KeyError(name)
    return _zip(d, name)
