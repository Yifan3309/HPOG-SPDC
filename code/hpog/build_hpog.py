"""HPOG 构造器 v0：把函数源码抽成"热路径操作图"。

定义见 research_state/00_state/hpog_spec.md。
纯标准库（ast + json），不依赖第三方包。

用法:
  python3 build_hpog.py --file <path.py> --entry main [--pretty] [--json out.json]
"""
import argparse
import ast
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OP_TABLE = json.load(open(os.path.join(HERE, "op_table.json")))

# 记帐类调用不是"工作单元"，不进图（否则一半节点是 time.time/uuid/split 噪声）
NOISE = ["time.*", "uuid.*", "format", "len", "int", "float", "str", "bool",
         "list", "dict", "set", "tuple", "print", "enumerate", "zip", "range",
         "*.split", "*.join", "*.strip", "*.lower", "*.upper", "*.format",
         "getattr", "setattr", "isinstance", "type"]  # open 保留(IO)


def is_noise(q):
    return q in (None, "?") or any(_glob(p, q) for p in NOISE)


# ---------- 名称/导入解析 ----------

def build_aliases(tree):
    """把 import 映射成 lib/全名，例如 np->numpy, Image->PIL.Image。"""
    al = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                al[a.asname or a.name.split(".")[0]] = a.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for a in node.names:
                al[a.asname or a.name] = f"{mod}.{a.name}" if mod else a.name
    return al


def qualname(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = qualname(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    if isinstance(node, ast.Call):      # 支持 f(...).fit(...) 这类嵌套调用
        return qualname(node.func)
    return None


def resolve_qualified(q, aliases):
    if not q:
        return q
    parts = q.split(".")
    root = parts[0]
    if root in aliases:
        mapped = aliases[root]
        return ".".join([mapped] + parts[1:])
    return q


def lib_of(q, var_lib=None):
    if not q:
        return "other"
    root = q.split(".")[0]
    if var_lib and root in var_lib:
        return var_lib[root]
    for lib in OP_TABLE["libs"]:
        if q == lib or q.startswith(lib + "."):
            return lib
    return "other"


def op_type_of(q, var_lib=None):
    for rule in OP_TABLE["rules"]:
        if _glob(rule["match"], q):
            return rule["op"]
    return OP_TABLE["default_op_by_lib"].get(lib_of(q, var_lib), "UNKNOWN")


def _glob(pat, s):
    # '*' 匹配任意字符（含 '.'）；无其它元字符
    import re
    return re.fullmatch(re.escape(pat).replace(r"\*", ".*"), s) is not None


# ---------- 规模估计（v0：字面量 + 几个已知模式） ----------

def const_int(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return node.value
    return None


def estimate_size(q, call):
    if q and q.startswith("numpy.random"):
        dims = [const_int(a) for a in call.args]
        if dims and all(d is not None for d in dims):
            p = 1
            for d in dims:
                p *= d
            return p
    return None


def range_bound(node):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "range":
        a = [const_int(x) for x in node.args]
        if a and a[0] is not None:
            # range(stop) 或 range(start, stop)
            return a[-1] if len(a) == 1 else (a[1] - a[0] if a[1] is not None else None)
    return None


# ---------- 热路径（同文件调用图可达闭包） ----------

def collect_functions(tree):
    funcs = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            funcs.setdefault(node.name, node)
    return funcs


def user_calls(funcnode, funcs, aliases):
    out = []
    for node in ast.walk(funcnode):
        if isinstance(node, ast.Call):
            q = qualname(node.func)
            if q and "." not in q and q in funcs:  # 裸名且同文件定义
                out.append(q)
    return out


def hot_path(entry, funcs, aliases):
    seen, queue = {}, [(entry, 0)]
    while queue:
        name, depth = queue.pop(0)
        if name in seen:
            continue
        seen[name] = depth
        for c in user_calls(funcs[name], funcs, aliases):
            if c not in seen:
                queue.append((c, depth + 1))
    return seen  # name -> reach_depth


def scan_var_libs(funcnode, aliases):
    """变量 -> 库：`face_cascade = cv2.CascadeClassifier(...)` 让方法调用也能归库。"""
    m = {}
    for node in ast.walk(funcnode):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            q = resolve_qualified(qualname(node.value.func), aliases)
            if q and "." in q:
                lib = lib_of(q)
                if lib != "other":
                    for t in node.targets:
                        if isinstance(t, ast.Name):
                            m[t.id] = lib
    return m


def digest(g):
    """固定长度手工特征向量（供 L1/L2 基线与 GNN 对照用）。"""
    from collections import Counter
    ops = [n for n in g["nodes"] if n["kind"] == "op"]
    loops = [n for n in g["nodes"] if n["kind"] == "loop"]
    known = [n["work_size_log"] for n in ops if n.get("size_known")]
    return {"n_ops": len(ops), "n_loops": len(loops),
            "max_loop_depth": max([n["loop_depth"] for n in ops] + [0]),
            "n_edges": len(g["edges"]),
            "n_data_edges": sum(1 for e in g["edges"] if e["type"] == "data"),
            "n_size_known": len(known),
            "max_work_size_log": round(max(known), 3) if known else 0.0,
            "sum_work_size_log": round(sum(known), 3),
            "op_types": dict(Counter(n["op_type"] for n in ops)),
            "libs": dict(Counter(n["lib"] for n in ops))}


# ---------- 建图 ----------

class Builder:
    def __init__(self, funcs, aliases, hot):
        self.funcs, self.aliases, self.hot = funcs, aliases, hot
        self.var_lib = {}
        self.var_producer = {}          # 变量 -> 产出它的节点 id（用于数据依赖边）
        self.nodes, self.edges = [], []
        self.func_id = {}
        self._seq = 0

    def add(self, **kw):
        kw["id"] = self._seq
        self._seq += 1
        self.nodes.append(kw)
        return kw["id"]

    def edge(self, s, d, t):
        self.edges.append({"src": s, "dst": d, "type": t})

    def build(self, entry):
        for name, d in self.hot.items():
            self.func_id[name] = self.add(kind="func", name=name, reach_depth=d)
        for name in self.hot:
            self.var_lib[name] = scan_var_libs(self.funcs[name], self.aliases)
        for name in self.hot:
            self.var_producer = {}       # 每个函数内独立
            fn = self.funcs[name]
            self.walk(fn.body, scope=self.func_id[name], func_id=self.func_id[name],
                      fn_name=name, depth=0)
        return {"entry": entry,
                "hot_functions": [{"name": n, "reach_depth": d} for n, d in self.hot.items()],
                "nodes": self.nodes, "edges": self.edges,
                "op_types": OP_TABLE["op_types"], "libs": OP_TABLE["libs"]}

    def walk(self, stmts, scope, func_id, fn_name, depth):
        for s in stmts:
            self.visit(s, scope, func_id, fn_name, depth)

    def visit(self, node, scope, func_id, fn_name, depth):
        # 赋值：记录"哪个变量由哪个节点产出"，供数据依赖边使用
        if isinstance(node, ast.Assign):
            before = self._seq
            self.visit(node.value, scope, func_id, fn_name, depth)
            if self._seq > before:                     # 至少新建了一个节点
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        self.var_producer[t.id] = before
            return

        if isinstance(node, (ast.For, ast.While)):
            size = range_bound(node.iter) if isinstance(node, ast.For) else None
            lid = self.add(kind="loop", func=fn_name, lineno=getattr(node, "lineno", None),
                           loop_kind="for" if isinstance(node, ast.For) else "while",
                           loop_depth=depth, work_size_log=math.log10(size) if size else 0.0,
                           size_known=size is not None)
            self.edge(scope, lid, "control")
            if isinstance(node, ast.For):
                self.visit(node.iter, lid, func_id, fn_name, depth + 1)
            else:
                self.visit(node.test, lid, func_id, fn_name, depth + 1)
            self.walk(node.body, lid, func_id, fn_name, depth + 1)
            self.walk(getattr(node, "orelse", []), scope, func_id, fn_name, depth)
            return

        if isinstance(node, ast.Call):
            q = resolve_qualified(qualname(node.func), self.aliases) or "?"
            bare = q if "." not in q else None
            oid = None
            if bare and bare in self.funcs:          # 同文件用户函数 -> call 边
                if bare in self.func_id:
                    self.edge(func_id, self.func_id[bare], "call")
            elif not is_noise(q):                     # 库/未知调用 -> op 节点（记帐类跳过）
                vl = self.var_lib.get(fn_name, {})
                size = estimate_size(q, node)
                oid = self.add(kind="op", func=fn_name, lineno=getattr(node, "lineno", None),
                               qual=q, lib=lib_of(q, vl), op_type=op_type_of(q, vl),
                               work_size_log=math.log10(size) if size else 0.0,
                               size_known=size is not None, loop_depth=depth)
                self.edge(scope, oid, "control")
            # 数据依赖边：参数里引用的变量若由某节点产出 -> producer -> oid
            if oid is not None:
                for a in list(node.args) + [k.value for k in node.keywords]:
                    for nm in ast.walk(a):
                        if isinstance(nm, ast.Name) and nm.id in self.var_producer:
                            p = self.var_producer[nm.id]
                            if p != oid:
                                self.edge(p, oid, "data")
            for a in node.args:
                self.visit(a, scope, func_id, fn_name, depth)
            for k in node.keywords:
                self.visit(k.value, scope, func_id, fn_name, depth)
            return

        # 矩阵乘算子 @（ast.MatMult）：不是函数调用，HPOG v0 曾漏掉它
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
            oid = self.add(kind="op", func=fn_name, lineno=getattr(node, "lineno", None),
                           qual="operator.matmul", lib="other", op_type="GEMM",
                           work_size_log=0.0, size_known=False, loop_depth=depth)
            self.edge(scope, oid, "control")
            for operand in (node.left, node.right):
                for nm in ast.walk(operand):
                    if isinstance(nm, ast.Name) and nm.id in self.var_producer:
                        p = self.var_producer[nm.id]
                        if p != oid:
                            self.edge(p, oid, "data")
            self.visit(node.left, scope, func_id, fn_name, depth)
            self.visit(node.right, scope, func_id, fn_name, depth)
            return

        for child in ast.iter_child_nodes(node):
            self.visit(child, scope, func_id, fn_name, depth)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--entry", default="main")
    ap.add_argument("--pretty", action="store_true")
    ap.add_argument("--digest", action="store_true")
    ap.add_argument("--json")
    a = ap.parse_args()

    src = open(a.file, encoding="utf-8").read()
    tree = ast.parse(src)
    aliases = build_aliases(tree)
    funcs = collect_functions(tree)
    if a.entry not in funcs:
        raise SystemExit(f"entry {a.entry!r} not found; has: {sorted(funcs)}")
    hot = hot_path(a.entry, funcs, aliases)
    g = Builder(funcs, aliases, hot).build(a.entry)
    g["source"] = a.file

    if a.pretty:
        print(f"source: {a.file}   entry: {a.entry}")
        print(f"hot functions: {g['hot_functions']}")
        print(f"{'id':>3} {'kind':7} {'func':22} {'op_type':10} {'lib':9} {'size':>5} {'lk':>2}  call/qual")
        for n in g["nodes"]:
            if n["kind"] == "op":
                print(f"{n['id']:>3} {n['kind']:7} {n.get('func',''):22} {n['op_type']:10} {n['lib']:9} "
                      f"{('%.2f'%n['work_size_log']) if n['size_known'] else '-':>5} {n['loop_depth']:>2}  {n['qual']}")
            elif n["kind"] == "loop":
                print(f"{n['id']:>3} {n['kind']:7} {n.get('func',''):22} {'loop':10} {'-':9} "
                      f"{('%.2f'%n['work_size_log']) if n['size_known'] else '-':>5} {n['loop_depth']:>2}  {n['loop_kind']}")
            else:
                print(f"{n['id']:>3} {n['kind']:7} {n['name']:22} {'-':10} {'-':9} {'-':>5} {'-':>2}  reach={n['reach_depth']}")
        print(f"edges: {len(g['edges'])}")
        # 操作级摘要（验收关键）
        ops = sorted({n['op_type'] for n in g['nodes'] if n['kind'] == 'op'})
        libs = sorted({n['lib'] for n in g['nodes'] if n['kind'] == 'op'})
        print(f"op_types on hot path: {ops}")
        print(f"libs on hot path:     {libs}")

    if a.json:
        json.dump(g, open(a.json, "w"), indent=2, ensure_ascii=False)
        print(f"wrote {a.json}")

    if a.digest:
        d = {"source": os.path.basename(a.file), "entry": a.entry}
        d.update(digest(g))
        print(json.dumps(d, ensure_ascii=False))


if __name__ == "__main__":
    main()
