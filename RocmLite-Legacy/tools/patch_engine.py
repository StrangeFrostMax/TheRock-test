"""Anchored, idempotent text patching.

Design constraints, in order:

1. A patch never guesses. If the anchor text is absent, the patch is a CONFLICT, not a
   fuzzy match. ROCm sources move; a silently-wrong edit to a compiler runtime is worse
   than a build error.
2. A patch is a no-op on the second run (IDEMPOTENT). `check()` distinguishes "pending"
   from "applied" so `--apply` is safe in a loop and in CI.
3. Everything is diffable and reviewable before it is applied (`unified_diff`).
4. The anchor must be unique in the file. Duplicate anchors are reported as AMBIGUOUS
   instead of editing the first hit.

The engine is deliberately dependency-free so it runs anywhere Python 3.8+ runs, including
inside a ROCm build container that has no site-packages.
"""

from __future__ import annotations

import difflib
import os
import shutil
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Iterable, List, Optional, Sequence


class Op(str, Enum):
    REPLACE = "replace"          # exact literal replacement, anchor must be unique
    INSERT_AFTER = "insert_after"  # insert text after a unique anchor, anchor stays
    CREATE = "create"            # create a file; idempotent if content matches


class State(str, Enum):
    PENDING = "PENDING"        # would change the tree
    APPLIED = "APPLIED"        # already in the desired state
    AMBIGUOUS = "AMBIGUOUS"    # anchor matches more than once: refuse
    CONFLICT = "CONFLICT"      # anchor missing and replacement missing: tree drifted
    MISSING_FILE = "MISSING_FILE"
    MODIFIED_FILE = "MODIFIED_FILE"  # CREATE target exists with different content


@dataclass(frozen=True)
class Edit:
    path: str          # relative to the patch root; POSIX separators
    op: Op
    old: str = ""      # anchor (REPLACE, INSERT_AFTER) or unused (CREATE)
    new: str = ""      # replacement / inserted text / full file body (CREATE)
    note: str = ""     # why this edit exists, printed by --check
    id: str = ""

    def __post_init__(self) -> None:
        if self.op in (Op.REPLACE, Op.INSERT_AFTER) and not self.old:
            raise ValueError(f"{self.path}: {self.op} requires an anchor")
        if self.op in (Op.REPLACE, Op.CREATE) and not self.new:
            raise ValueError(f"{self.path}: {self.op} requires replacement text")
        # An additive edit must be INSERT_AFTER, never REPLACE whose replacement still
        # contains the anchor: such an edit re-applies forever (the anchor survives the
        # replacement, so the edit never reads as APPLIED and every run appends again).
        # This assertion caught exactly that bug in this patch set.
        if self.op is Op.REPLACE and self.old in self.new:
            raise ValueError(
                f"{self.path}: REPLACE whose replacement contains the anchor is not "
                "idempotent; use INSERT_AFTER"
            )

    @property
    def label(self) -> str:
        return self.id or self.path


@dataclass(frozen=True)
class Patch:
    id: str
    title: str
    rationale: str
    edits: Sequence[Edit]
    optional: bool = False       # not applied unless opted in
    sets: Sequence[str] = ()     # e.g. ("dot2",) to select with --with-dot2


@dataclass
class EditResult:
    edit: Edit
    state: State
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.state in (State.PENDING, State.APPLIED)


@dataclass
class PatchResult:
    patch: Patch
    results: List[EditResult] = field(default_factory=list)

    @property
    def state(self) -> State:
        states = {r.state for r in self.results}
        for s in (State.MISSING_FILE, State.AMBIGUOUS, State.CONFLICT, State.MODIFIED_FILE):
            if s in states:
                return s
        return State.PENDING if State.PENDING in states else State.APPLIED

    @property
    def ok(self) -> bool:
        return all(r.ok for r in self.results)


# --------------------------------------------------------------------------- anchors


class ResolutionError(RuntimeError):
    pass


#: Where each supported tree keeps the project this patch set targets. Both layouts are
#: real: `projects/hipblaslt` is the rocm-libraries monorepo (what TheRock builds),
#: `hipblaslt/` is the standalone repo. Checked in this order.
HIPBLASLT_ROOT_CANDIDATES = (
    "projects/hipblaslt",
    "hipblaslt",
    "hipBLASLt",
    ".",
)


def resolve_hipblaslt_root(tree: str | os.PathLike) -> Path:
    """Locate the hipBLASLt project root inside *tree*.

    Raises ResolutionError with the candidates it tried, because "cannot find the tree"
    and "wrong tree" must not be confused with "patch conflict".
    """
    base = Path(tree).expanduser().resolve()
    if not base.is_dir():
        raise ResolutionError(f"not a directory: {base}")
    tried = []
    for cand in HIPBLASLT_ROOT_CANDIDATES:
        root = (base / cand).resolve()
        tried.append(str(root))
        if (root / "library/src/amd_detail/rocblaslt/src/rocblaslt_mat.cpp").is_file():
            return root
    raise ResolutionError(
        "could not find the hipBLASLt source layout under "
        f"{base}; tried:\n  " + "\n  ".join(tried)
    )


def resolve_therock_root(tree: str | os.PathLike) -> Path:
    base = Path(tree).expanduser().resolve()
    if not (base / "cmake/therock_subproject.cmake").is_file():
        raise ResolutionError(
            f"{base} does not look like a TheRock checkout "
            "(missing cmake/therock_subproject.cmake)"
        )
    return base


RESOLVERS = {
    "hipblaslt": resolve_hipblaslt_root,
    "therock": resolve_therock_root,
}


# --------------------------------------------------------------------------- engine


def _read(path: Path) -> str:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return f.read()


def _write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".rll-tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    shutil.copymode(path, tmp)
    os.replace(tmp, path)


def _count(haystack: str, needle: str) -> int:
    if not needle:
        return 0
    n = 0
    start = 0
    while True:
        i = haystack.find(needle, start)
        if i < 0:
            return n
        n += 1
        start = i + 1


def evaluate(root: Path, edit: Edit) -> EditResult:
    target = root / edit.path
    if edit.op is Op.CREATE:
        if not target.exists():
            return EditResult(edit, State.PENDING, "file will be created")
        existing = _read(target)
        if existing == edit.new:
            return EditResult(edit, State.APPLIED, "file already matches")
        return EditResult(
            edit,
            State.MODIFIED_FILE,
            f"file exists with different content ({len(existing)} vs {len(edit.new)} bytes)",
        )

    if not target.is_file():
        return EditResult(edit, State.MISSING_FILE, f"no such file: {edit.path}")

    text = _read(target)
    hits = _count(text, edit.old)

    if edit.op is Op.INSERT_AFTER:
        # The anchor is *supposed* to survive an insertion, so presence of the inserted
        # text is the only reliable "already applied" signal. Checked before the anchor
        # count on purpose: the reverse order re-inserts on every run.
        if edit.new and edit.new in text:
            return EditResult(edit, State.APPLIED, "inserted text already present")
        if hits == 1:
            return EditResult(edit, State.PENDING, "anchor found once")
        if hits > 1:
            return EditResult(edit, State.AMBIGUOUS, f"anchor matches {hits} times")
        return EditResult(edit, State.CONFLICT, "anchor not found and insertion absent")

    if edit.op is Op.REPLACE:
        if hits == 1:
            return EditResult(edit, State.PENDING, "anchor found once")
        if hits > 1:
            return EditResult(edit, State.AMBIGUOUS, f"anchor matches {hits} times")
        # No anchor left: the edit is applied only if its replacement is there.
        if edit.new and edit.new in text:
            return EditResult(edit, State.APPLIED, "replacement text already present")
        return EditResult(edit, State.CONFLICT, "anchor not found and replacement absent")

    raise AssertionError(f"unhandled op {edit.op}")


def check(root: Path, patch: Patch) -> PatchResult:
    return PatchResult(patch, [evaluate(root, e) for e in patch.edits])


def _apply_text(text: str, edit: Edit) -> str:
    if edit.op is Op.REPLACE:
        i = text.index(edit.old)
        return text[:i] + edit.new + text[i + len(edit.old):]
    if edit.op is Op.INSERT_AFTER:
        i = text.index(edit.old) + len(edit.old)
        return text[:i] + edit.new + text[i:]
    raise AssertionError(f"unhandled op {edit.op}")


def apply(root: Path, patch: Patch) -> PatchResult:
    """Apply *patch* to *root*. Applies only edits that are PENDING.

    All edits are evaluated before any is applied, so an AMBIGUOUS or CONFLICT edit
    aborts the whole patch with the tree untouched.
    """
    result = check(root, patch)
    blocking = [r for r in result.results if not r.ok]
    if blocking:
        return result
    for r in result.results:
        if r.state is not State.PENDING:
            continue
        target = root / r.edit.path
        if r.edit.op is Op.CREATE:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(r.edit.new, encoding="utf-8", newline="")
        else:
            _write(target, _apply_text(_read(target), r.edit))
    return check(root, patch)


def unified_diff(root: Path, patch: Patch, context: int = 3) -> str:
    """Unified diff of what *patch* would change. Empty when already applied."""
    chunks: List[str] = []
    for r in check(root, patch).results:
        if r.state is State.APPLIED:
            continue
        target = root / r.edit.path
        rel = r.edit.path
        if r.edit.op is Op.CREATE:
            before = ""
            after = r.edit.new
            chunks.append(f"--- /dev/null\n+++ b/{rel}\n")
        else:
            if not target.is_file():
                chunks.append(f"--- {rel}: MISSING\n")
                continue
            before = _read(target)
            after = _apply_text(before, r.edit) if r.state is State.PENDING else before
        diff = difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=f"a/{rel}",
            tofile=f"b/{rel}",
            n=context,
        )
        chunks.append("".join(diff))
    return "".join(chunks)


def select(
    patches: Iterable[Patch], with_sets: Iterable[str] = (), include_optional: bool = False
) -> List[Patch]:
    """Pick patches: optional ones only when their set is requested or explicitly all."""
    wanted = set(with_sets)
    out = []
    for p in patches:
        if p.optional and not include_optional and not (set(p.sets) & wanted):
            continue
        out.append(p)
    return out
