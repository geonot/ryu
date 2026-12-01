"""File and directory structural overview helpers."""

from __future__ import annotations

import ast
import json
import re as _re
import stat as _stat
from collections.abc import Callable
from pathlib import Path

import yaml


def _is_regular(path: Path) -> bool:
    """True only for a regular file: opening a FIFO or device blocks or streams forever."""
    try:
        return _stat.S_ISREG(path.stat().st_mode)
    except OSError:
        return False


def file_structure_overview(path: Path) -> str:
    if not _is_regular(path):
        return f"## {path.name}  (special file, not read)"
    content = path.read_text(errors="replace")
    lines = content.splitlines()
    line_count = len(lines)
    size = path.stat().st_size
    header = f"## {path.name}  ({line_count} lines, {size:,} bytes)"
    if path.suffix == ".py":
        return python_overview(path, content, header)
    if path.suffix in (".js", ".ts", ".jsx", ".tsx"):
        return js_overview(content, header)
    if path.suffix == ".rs":
        return rust_overview(content, header)
    if path.suffix in (".json", ".yaml", ".yml", ".toml"):
        return data_file_overview(content, header, path.suffix)
    return generic_overview(content, header)


def python_overview(path: Path, content: str, header: str) -> str:
    try:
        tree = ast.parse(content, filename=str(path))
    except SyntaxError as e:
        return f"{header}\n  (syntax error: {e})\n{generic_overview(content, '')}"

    parts: list[str] = [header]
    imports: list[str] = []
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            names = ", ".join(a.name for a in node.names[:5])
            if len(node.names) > 5:
                names += f" +{len(node.names) - 5}"
            imports.append(f"{mod}: {names}")
    if imports:
        parts.append("  Imports: " + "; ".join(imports[:15]))
        if len(imports) > 15:
            parts.append(f"    ... +{len(imports) - 15} more")

    globals_: list[str] = []
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    globals_.append(f"{target.id} (L{node.lineno})")
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            globals_.append(f"{node.target.id} (L{node.lineno})")
    if globals_:
        parts.append("  Globals: " + ", ".join(globals_[:10]))

    for node in ast.iter_child_nodes(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = ", ".join(a.arg for a in node.args.args[:5])
            end = getattr(node, "end_lineno", node.lineno)
            parts.append(f"  def {node.name}({args})  L{node.lineno}-{end}")
        elif isinstance(node, ast.ClassDef):
            bases = ", ".join(getattr(b, "id", getattr(b, "attr", "?")) for b in node.bases[:3])
            end = getattr(node, "end_lineno", node.lineno)
            parts.append(f"  class {node.name}({bases})  L{node.lineno}-{end}")
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    args = ", ".join(a.arg for a in item.args.args[:5])
                    iend = getattr(item, "end_lineno", item.lineno)
                    parts.append(f"    def {item.name}({args})  L{item.lineno}-{iend}")
                elif isinstance(item, ast.ClassDef):
                    parts.append(f"    class {item.name}  L{item.lineno}")
    return "\n".join(parts)


def js_overview(content: str, header: str) -> str:
    parts: list[str] = [header]
    patterns = [
        (r"^(?:export\s+)?(?:default\s+)?class\s+(\w+)", "class"),
        (r"^(?:export\s+)?(?:async\s+)?function\s+(\w+)", "function"),
        (r"^(?:export\s+)?(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s+)?\(", "fn"),
        (r"^(?:export\s+)?(?:const|let|var)\s+(\w+)\s*=", "const"),
        (r"^import\s+.*from\s+['\"]([^'\"]+)['\"]", "import"),
    ]
    for i, line in enumerate(content.splitlines(), 1):
        stripped = line.strip()
        for pat, kind in patterns:
            m = _re.match(pat, stripped)
            if m:
                parts.append(f"  {kind} {m.group(1)}  L{i}")
                break
    return "\n".join(parts)


def rust_overview(content: str, header: str) -> str:
    parts: list[str] = [header]
    patterns = [
        (r"^\s*(?:pub(?:\(crate\))?\s+)?mod\s+(\w+)", "mod"),
        (r"^\s*(?:pub(?:\(crate\))?\s+)?struct\s+(\w+)", "struct"),
        (r"^\s*(?:pub(?:\(crate\))?\s+)?enum\s+(\w+)", "enum"),
        (r"^\s*(?:pub(?:\(crate\))?\s+)?trait\s+(\w+)", "trait"),
        (r"^\s*(?:pub(?:\(crate\))?\s+)?type\s+(\w+)", "type"),
        (r"^\s*impl(?:<[^>]*>)?\s+(?:(\w+)\s+for\s+)?(\w+)", "impl"),
        (r"^\s*(?:pub(?:\(crate\))?\s+)?(?:async\s+)?(?:unsafe\s+)?fn\s+(\w+)", "fn"),
        (r"^\s*(?:pub(?:\(crate\))?\s+)?(?:static|const)\s+(\w+)", "const"),
        (r"^\s*use\s+(\S+)", "use"),
        (r"^\s*macro_rules!\s+(\w+)", "macro"),
    ]
    for i, line in enumerate(content.splitlines(), 1):
        for pat, kind in patterns:
            m = _re.match(pat, line)
            if m:
                if kind == "impl":
                    trait_name = m.group(1)
                    type_name = m.group(2)
                    label = f"{trait_name} for {type_name}" if trait_name else type_name
                    parts.append(f"  impl {label}  L{i}")
                else:
                    parts.append(f"  {kind} {m.group(1)}  L{i}")
                break
    return "\n".join(parts)


def data_file_overview(content: str, header: str, suffix: str) -> str:
    parts: list[str] = [header]
    if suffix == ".json":
        try:
            data = json.loads(content)
            if isinstance(data, dict):
                parts.append("  Top-level keys: " + ", ".join(list(data.keys())[:20]))
            elif isinstance(data, list):
                parts.append(f"  Array with {len(data)} items")
        except json.JSONDecodeError:
            parts.append("  (invalid JSON)")
    elif suffix in (".yaml", ".yml"):
        try:
            data = yaml.safe_load(content)
            if isinstance(data, dict):
                parts.append("  Top-level keys: " + ", ".join(str(k) for k in list(data.keys())[:20]))
        except yaml.YAMLError:
            parts.append("  (invalid YAML)")
    else:
        for i, line in enumerate(content.splitlines()[:30], 1):
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                parts.append(f"  L{i}: {stripped[:80]}")
    return "\n".join(parts)


def generic_overview(content: str, header: str) -> str:
    lines = content.splitlines()
    parts: list[str] = []
    if header:
        parts.append(header)
    if len(lines) <= 20:
        parts.append("  (small file - full content advisable)")
        return "\n".join(parts)
    parts.append("  First 10 lines:")
    for i, line in enumerate(lines[:10], 1):
        parts.append(f"    {i:>4}: {line[:100]}")
    parts.append(f"  ... ({len(lines) - 20} lines omitted)")
    parts.append("  Last 10 lines:")
    for i, line in enumerate(lines[-10:], len(lines) - 9):
        parts.append(f"    {i:>4}: {line[:100]}")
    return "\n".join(parts)


def dir_overview(
    path: Path, depth: int = 2, include_structure: bool = True, allow: Callable[[str], bool] | None = None
) -> str:
    parts: list[str] = [f"## Directory: {path}"]
    file_count = 0
    max_files = 100

    def _walk(p: Path, d: int, prefix: str) -> None:
        nonlocal file_count
        if d < 0 or file_count >= max_files:
            return
        try:
            entries = sorted(p.iterdir(), key=lambda e: (not e.is_dir(), e.name.lower()))
        except PermissionError:
            parts.append(f"{prefix}  (permission denied)")
            return
        skip = {
            "__pycache__",
            "node_modules",
            ".git",
            "venv",
            ".venv",
            ".ryu",
            "build",
            "dist",
            "target",
            "htmlcov",
            "site-packages",
        }
        if (p / "pyvenv.cfg").is_file():
            skip |= {"bin", "lib", "lib64", "include", "Scripts", "share"}
        for entry in entries:
            if entry.name.startswith(".") and entry.name not in (".env",):
                continue
            if entry.name in skip or entry.name.endswith((".egg-info", ".dist-info")):
                continue
            if allow is not None and not allow(str(entry)):
                continue
            if entry.is_dir():
                parts.append(f"{prefix}{entry.name}/")
                _walk(entry, d - 1, prefix + "  ")
            else:
                file_count += 1
                if file_count > max_files:
                    parts.append(f"{prefix}... (truncated at {max_files} files)")
                    return
                if not _is_regular(entry):
                    parts.append(f"{prefix}{entry.name}  (special file, not read)")
                    continue
                try:
                    size = entry.stat().st_size
                except OSError:
                    size = 0
                try:
                    lc = sum(1 for _ in entry.open(errors="replace"))
                except (UnicodeDecodeError, PermissionError, OSError):
                    lc = 0
                hint = ""
                if include_structure and entry.suffix == ".py" and size < 500_000:
                    try:
                        tree = ast.parse(entry.read_text(errors="replace"), filename=str(entry))
                        classes = [n.name for n in ast.iter_child_nodes(tree) if isinstance(n, ast.ClassDef)]
                        funcs = [
                            n.name
                            for n in ast.iter_child_nodes(tree)
                            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                        ]
                        syms: list[str] = []
                        if classes:
                            syms.append("cls: " + ", ".join(classes[:5]))
                        if funcs:
                            syms.append("fn: " + ", ".join(funcs[:5]))
                        if syms:
                            hint = "  [" + "; ".join(syms) + "]"
                    except (SyntaxError, UnicodeDecodeError):
                        pass
                parts.append(f"{prefix}{entry.name}  ({lc}L, {size:,}B){hint}")

    _walk(path, depth, "  ")
    parts.append(f"\n  Total files shown: {min(file_count, max_files)}")
    return "\n".join(parts)
