"""把 HPOG 图转成 torch 张量（不依赖 PyG）。

节点特征 = [kind(3) | op_type(14) | lib(12) | work_size_log, size_known, loop_depth, reach_depth (4)]
边 = 无向（原边 + 反向），边类型暂不入特征。
图级特征 = [log10(n)]（拼在池化后）。
"""
import ast
import math
import os
import sys

import torch

_HP = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "analysis", "hpog"))
if _HP not in sys.path:
    sys.path.insert(0, _HP)
import build_hpog as H  # noqa: E402

OPS = H.OP_TABLE["op_types"]
LIBS = H.OP_TABLE["libs"]
KIND = ["func", "op", "loop"]
NDIM = 3 + len(OPS) + len(LIBS) + 4


def graph_for(path, entry):
    tree = ast.parse(open(path, encoding="utf-8").read())
    aliases = H.build_aliases(tree)
    funcs = H.collect_functions(tree)
    if entry not in funcs:
        entry = "handler" if "handler" in funcs else ("main" if "main" in funcs else next(iter(funcs)))
    hot = H.hot_path(entry, funcs, aliases)
    return H.Builder(funcs, aliases, hot).build(entry)


def to_tensors(g, n):
    nodes = g["nodes"]
    x = torch.zeros(len(nodes), NDIM)
    for i, nd in enumerate(nodes):
        k = nd.get("kind", "op")
        if k in KIND:
            x[i, KIND.index(k)] = 1.0
        ot = nd.get("op_type")
        if ot in OPS:
            x[i, 3 + OPS.index(ot)] = 1.0
        lb = nd.get("lib")
        if lb in LIBS:
            x[i, 3 + len(OPS) + LIBS.index(lb)] = 1.0
        b = 3 + len(OPS) + len(LIBS)
        x[i, b + 0] = float(nd.get("work_size_log", 0.0))
        x[i, b + 1] = float(bool(nd.get("size_known", False)))
        x[i, b + 2] = float(nd.get("loop_depth", 0)) / 5.0
        x[i, b + 3] = float(nd.get("reach_depth", 0)) / 5.0
    e = g["edges"]
    if e:
        src = torch.tensor([d["src"] for d in e], dtype=torch.long)
        dst = torch.tensor([d["dst"] for d in e], dtype=torch.long)
        edge_index = torch.stack([torch.cat([src, dst]), torch.cat([dst, src])])
    else:
        edge_index = torch.zeros(2, 0, dtype=torch.long)
    gfeat = torch.tensor([math.log10(max(n, 1))], dtype=torch.float)
    return x, edge_index, gfeat
