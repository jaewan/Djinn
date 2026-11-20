#!/usr/bin/env python3
"""Read-only source/Git census; never imports Djinn or mutates the Git index.

Static imports include conditional and deferred imports. They identify review
edges, not executed routes or proof that a module without inbound edges is dead.
Ignored artifacts, environments and model assets are deliberately not traversed.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import subprocess


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args])


def module_name(path):
    parts = list(Path(path).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def safe_source(root, relative):
    """Reject secret-like paths and symlinks before reading any file content."""
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        return False
    for part in path.parts:
        name = part.lower()
        if (name.startswith(".") or name.startswith(("credentials", "secrets", "private_key"))
                or name in {"token", "tokens", "password", "passwords"}):
            return False
    if any((root / prefix).is_symlink() for prefix in (path, *path.parents)):
        return False
    return (root / path).is_file()


def census(root):
    visible = sorted(set(git(root, "ls-files", "-c", "-o", "--exclude-standard", "-z")
                         .decode().rstrip("\0").split("\0")))
    tracked = set(git(root, "ls-files", "-z").decode().rstrip("\0").split("\0"))
    modified = set(git(root, "diff", "HEAD", "--name-only", "-z")
                   .decode().rstrip("\0").split("\0"))
    paths = [p for p in visible if p.startswith("djinn/") and p.endswith(".py")
             and safe_source(root, p)]
    modules = defaultdict(list)
    for path in paths:
        modules[module_name(path)].append(path)
    rows, imports, dynamic, errors = [], [], [], []
    for path in paths:
        data = (root / path).read_bytes()
        module = module_name(path)
        row = dict(path=path, module=module, sha256=hashlib.sha256(data).hexdigest(),
                   bytes=len(data), lines=len(data.splitlines()),
                   git_state="untracked" if path not in tracked else
                   "modified" if path in modified else "tracked_unchanged")
        rows.append(row)
        try:
            tree = ast.parse(data, filename=path)
        except (SyntaxError, UnicodeError) as exc:
            errors.append(dict(path=path, error=str(exc)))
            continue
        package = module if path.endswith("/__init__.py") else module.rpartition(".")[0]
        parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}

        def deferred(node):
            while node in parents:
                node = parents[node]
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                    return True
            return False

        def add(node, target, kind):
            imports.append(dict(source=module, source_path=path, line=node.lineno,
                                target=target, kind=kind, deferred=deferred(node)))

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    add(node, alias.name, "import")
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    parts = package.split(".")
                    base = ".".join(parts[:len(parts) - node.level + 1])
                    target = ".".join(x for x in (base, node.module) if x)
                else:
                    target = node.module or ""
                add(node, target, "from")
                for alias in node.names:
                    candidate = target + "." + alias.name
                    if candidate in modules:
                        add(node, candidate, "from_submodule")
            elif isinstance(node, ast.Call):
                fn = node.func
                name = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else ""
                if name in ("import_module", "__import__"):
                    literal = (node.args[0].value if node.args and isinstance(node.args[0], ast.Constant)
                               and isinstance(node.args[0].value, str) else None)
                    dynamic.append(dict(path=path, line=node.lineno, function=name, literal=literal))
    internal = [row for row in imports if row["target"].startswith("djinn")]
    inbound = defaultdict(set)
    for edge in internal:
        target = edge["target"]
        while target and target not in modules:
            target = target.rpartition(".")[0]
        if target:
            inbound[target].add(edge["source"])
    for row in rows:
        row["static_inbound_modules"] = sorted(inbound[row["module"]])
    reverse = [e for e in internal if (
        e["source"].startswith("djinn.frontend") and e["target"].startswith("djinn.server")
        or e["source"].startswith("djinn.backend") and e["target"].startswith(("djinn.frontend", "djinn.server"))
        or e["source"].startswith("djinn.wire") and e["target"].startswith(("djinn.frontend", "djinn.server"))
    )]
    evaluation = [e for e in imports if e["target"].startswith(("OSDI_Evaluation", "tests", "scripts"))]
    source_roots = ("djinn/", "tests/", "OSDI_Evaluation/", "scripts/", "docs/")
    suffixes = {".py", ".md", ".toml", ".ini", ".sh"}
    source_paths = [p for p in visible if safe_source(root, p)
                    and (Path(p).suffix in suffixes or
                         Path(p).suffix == ".txt" and Path(p).name.startswith("requirements"))
                    and (p.startswith(source_roots) or "/" not in p)]
    manifest = {p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in source_paths}
    return dict(
        schema="djinn.consolidation-census/1",
        scope="Git-visible selected source/docs only; no ignored assets, environments or runtime import. Not a deployable closure or executed-route proof.",
        capture_consistency="Non-atomic read-only census, not a checkpoint. Use the reviewed exporter and its membership/hash revalidation for a release snapshot.",
        head=git(root, "rev-parse", "HEAD").decode().strip(),
        branch=git(root, "branch", "--show-current").decode().strip(),
        worktrees=git(root, "worktree", "list", "--porcelain").decode(),
        status_porcelain=git(root, "status", "--porcelain=v1", "--untracked-files=all").decode().splitlines(),
        visible_files=len(visible), runtime_files=len(rows),
        runtime_git_states=dict(Counter(row["git_state"] for row in rows)),
        module_path_collisions={m:p for m,p in modules.items() if len(p)>1},
        parse_errors=errors, runtime=rows, imports=imports,
        reverse_dependency_candidates=reverse, evaluation_import_candidates=evaluation,
        dynamic_import_sites=dynamic, source_manifest=manifest,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists; preserve prior census")
    result = census(args.root.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key:result[key] for key in (
        "head", "branch", "visible_files", "runtime_files", "runtime_git_states", "parse_errors",
        "module_path_collisions")}, indent=2))
    print("Reverse-dependency candidates:", len(result["reverse_dependency_candidates"]))
    print("Evaluation-import candidates:", len(result["evaluation_import_candidates"]))


if __name__ == "__main__":
    main()
