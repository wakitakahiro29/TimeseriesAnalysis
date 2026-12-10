"""tsmini の docstring を集めて、README.md と同じディレクトリに docstring.md を書き出す。

使い方（リポジトリの一番上で）：
    .venv/bin/python tsmini/scripts/docstrings.py

公開している名前（tsmini/__init__.py の __all__）だけを、module ごとに書き出す。
source を ast で読むだけで import はしないので、numpy などが無くても動く。
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]                     # README.md のあるディレクトリ
PACKAGE = ROOT / "tsmini"
OUT = ROOT / "docstring.md"


# ============================================================
# 公開している名前と module の順番
# ============================================================

def exports(init: ast.Module) -> dict[str, list[str]]:
    """module 名 → その module から公開している名前（__all__ にあるものだけ）"""
    public = set()
    for node in init.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
            public = set(ast.literal_eval(node.value))
    found: dict[str, list[str]] = {}
    for node in init.body:
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
            found.setdefault(node.module, []).extend(a.name for a in node.names if a.name in public)
    return found


def module_order(init: ast.Module, modules: list[str]) -> list[str]:
    """package の docstring の「module」の一覧の順。一覧に無いものは後ろに名前順で足す"""
    listed = re.findall(r"^  ([a-z_]+)\s{2,}", ast.get_docstring(init) or "", flags=re.MULTILINE)
    order = [m for m in listed if m in modules]
    return order + sorted(set(modules) - set(order))


# ============================================================
# 書き出し
# ============================================================

def signature(node: ast.FunctionDef, method: bool) -> str:
    """name(a: int, b: str = "x", *args, c=1, **kw) -> 型。method なら最初の引数（self / cls）は書かない"""
    a = node.args

    def one(arg: ast.arg, default=None) -> str:
        text = arg.arg + (f": {ast.unparse(arg.annotation)}" if arg.annotation else "")
        if default is not None:
            text += f" = {ast.unparse(default)}" if arg.annotation else f"={ast.unparse(default)}"
        return text

    positional = a.posonlyargs + a.args
    defaults = [None] * (len(positional) - len(a.defaults)) + a.defaults
    parts = [one(arg, d) for arg, d in zip(positional, defaults)]
    if a.posonlyargs:
        parts.insert(len(a.posonlyargs), "/")
    if method and positional:
        parts = parts[1:]
    if a.vararg:
        parts.append("*" + one(a.vararg))
    elif a.kwonlyargs:
        parts.append("*")
    parts += [one(arg, d) for arg, d in zip(a.kwonlyargs, a.kw_defaults)]
    if a.kwarg:
        parts.append("**" + one(a.kwarg))
    out = f"{node.name}({', '.join(parts)})"
    return out + (f" -> {ast.unparse(node.returns)}" if node.returns else "")


def docstring(node) -> list[str]:
    text = ast.get_docstring(node)
    return ["```text", text, "```", ""] if text else ["（docstring なし）", ""]


def source(node: ast.AST, lines: list[str]) -> str:
    """node の source（行末のコメントも含む）"""
    return "\n".join(line.strip() for line in lines[node.lineno - 1:node.end_lineno])


def is_public_method(node: ast.AST) -> bool:
    return isinstance(node, ast.FunctionDef) and (not node.name.startswith("_") or node.name == "__call__")


def kind(node: ast.FunctionDef) -> str:
    names = {ast.unparse(d) for d in node.decorator_list}
    for d in ("property", "cached_property", "staticmethod", "classmethod"):
        if d in names:
            return f"（{d}）"
    return ""


def write_class(node: ast.ClassDef, lines: list[str]) -> list[str]:
    bases = ", ".join(ast.unparse(b) for b in node.bases)
    out = [f"### class `{node.name}`" + (f"（{bases} を継承）" if bases else ""), ""]
    decorators = [f"@{ast.unparse(d)}" for d in node.decorator_list]
    if decorators:
        out += [" ".join(f"`{d}`" for d in decorators), ""]
    out += docstring(node)
    fields = [source(n, lines) for n in node.body
              if (isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and not n.target.id.startswith("_"))
              or (isinstance(n, ast.Assign) and all(isinstance(t, ast.Name) and not t.id.startswith("_")
                                                     for t in n.targets))]
    if fields:
        out += ["フィールドと属性：", "", "```python", *fields, "```", ""]
    for n in node.body:
        if is_public_method(n):
            k = kind(n)
            head = signature(n, method=True)
            if "property" in k:                                  # 属性として使うので () を付けない
                head = n.name + (f" -> {ast.unparse(n.returns)}" if n.returns else "")
            out += [f"#### `{head}`{k}", "", *docstring(n)]
    return out


def write_module(name: str, public: list[str]) -> list[str]:
    path = PACKAGE / f"{name}.py"
    text = path.read_text(encoding="utf-8")
    tree, lines = ast.parse(text), text.splitlines()
    out = [f"## {name}", "", f"`tsmini/{name}.py`", "", *docstring(tree)]
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name in public:
            out += write_class(node, lines)
        elif isinstance(node, ast.FunctionDef) and node.name in public:
            out += [f"### `{signature(node, method=False)}`", "", *docstring(node)]
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                if isinstance(t, ast.Name) and t.id in public:
                    out += [f"### `{t.id}`", "", "```python", source(node, lines), "```", ""]
    return out


def render() -> str:
    init = ast.parse((PACKAGE / "__init__.py").read_text(encoding="utf-8"))
    found = exports(init)
    order = module_order(init, list(found))
    out = ["# tsmini の docstring", "",
           "このファイルは `scripts/docstrings.py` が生成します。手で編集せず、docstring を変えたら作り直してください。", "",
           "```bash", ".venv/bin/python tsmini/scripts/docstrings.py   # リポジトリの一番上で", "```", "",
           "## 目次", ""]
    out += [f"- [{m}](#{m})：" + "、".join(f"`{n}`" for n in found[m]) for m in order]
    out += ["", "## package", "", *docstring(init)]
    for m in order:
        out += write_module(m, found[m])
    return "\n".join(out).rstrip() + "\n"


def main(out: Path = OUT) -> Path:
    out.write_text(render(), encoding="utf-8")
    return out


if __name__ == "__main__":
    print(main(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT))
