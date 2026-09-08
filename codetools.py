# ─────────────────────────────────────────────
#  codetools.py  –  Reading, searching and editing code on this machine
#
#  These are the sharpest tools MAVERICK has, and the ones driven by the least
#  reliable component: a 3B model that will occasionally invent a path or
#  misread an instruction. So every operation here is written on the
#  assumption that its caller is sometimes wrong.
#
#    - Everything is confined to WORKSPACE_ROOT. A path that escapes it, by
#      "..", by symlink, or by being absolute, is refused rather than clamped.
#    - Anything that overwrites takes a timestamped backup first.
#    - Edits are exact-match and must be unique, so a vague instruction fails
#      loudly instead of changing the wrong line.
#    - Reads are capped, so one `read_file` on a 200 MB log cannot evict the
#      whole conversation from a 4096-token context.
#    - Shell execution is off unless explicitly enabled in config.
# ─────────────────────────────────────────────

import fnmatch
import os
import re
import shutil
import subprocess
import time
from datetime import datetime

from config import (
    WORKSPACE_ROOT, ALLOW_SHELL, SHELL_TIMEOUT_S, MAX_READ_BYTES,
    MAX_GREP_MATCHES, BACKUP_DIR,
)

# Directories that are never walked. Searching a venv or a 2.3 GB tile cache
# wastes minutes and buries the real hits.
SKIP_DIRS = {
    ".git", "venv", ".venv", "env", "__pycache__", "node_modules",
    ".idea", ".vscode", "dist", "build", ".mypy_cache", ".pytest_cache",
    "map_assets", "jarvis_data", "data", ".cache",
}

# Binary-ish extensions we refuse to read as text.
BINARY_EXT = {
    ".exe", ".dll", ".so", ".dylib", ".pyd", ".jar", ".zip", ".gz", ".tar",
    ".7z", ".rar", ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".webp",
    ".pdf", ".mbtiles", ".sqlite3", ".db", ".onnx", ".bin", ".pbf", ".ttf",
    ".woff", ".woff2", ".mp3", ".mp4", ".wav", ".pyc",
}


class WorkspaceError(Exception):
    """A path that would escape the workspace, or otherwise cannot be used."""


# ══════════════════════════════════════════════════════════════════
#  Path safety
# ══════════════════════════════════════════════════════════════════
def workspace() -> str:
    return os.path.abspath(os.path.expanduser(WORKSPACE_ROOT))


def resolve(path: str, must_exist: bool = False) -> str:
    """Resolve a user- or model-supplied path inside the workspace.

    realpath() before the containment check, not after: without it a symlink
    inside the workspace pointing at C:\\Windows passes a naive prefix test.
    """
    if path is None or not str(path).strip():
        raise WorkspaceError("No path given.")

    root = workspace()
    raw = os.path.expanduser(str(path).strip().strip('"').strip("'"))
    candidate = raw if os.path.isabs(raw) else os.path.join(root, raw)
    real = os.path.realpath(candidate)
    real_root = os.path.realpath(root)

    if real != real_root and not real.startswith(real_root + os.sep):
        raise WorkspaceError(
            f"'{path}' is outside the workspace ({real_root}). "
            "Change WORKSPACE_ROOT in config.py to widen access.")

    if must_exist and not os.path.exists(real):
        raise WorkspaceError(f"'{path}' does not exist.")
    return real


def rel(path: str) -> str:
    """Workspace-relative form, for output the user can act on."""
    try:
        return os.path.relpath(path, workspace()).replace(os.sep, "/")
    except Exception:
        return path


def _is_binary(path: str) -> bool:
    if os.path.splitext(path)[1].lower() in BINARY_EXT:
        return True
    try:
        with open(path, "rb") as f:
            return b"\x00" in f.read(4096)
    except Exception:
        return False


def _walk(root: str):
    """Directory walk that skips the noise directories."""
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames
                       if d not in SKIP_DIRS and not d.startswith(".")]
        yield dirpath, dirnames, filenames


# ══════════════════════════════════════════════════════════════════
#  Backups
# ══════════════════════════════════════════════════════════════════
def backup(path: str) -> str:
    """Copy a file aside before it is changed. Returns the backup path."""
    if not os.path.exists(path):
        return ""
    root = os.path.join(workspace(), BACKUP_DIR)
    os.makedirs(root, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"{os.path.basename(path)}.{stamp}.bak"
    dest = os.path.join(root, name)
    shutil.copy2(path, dest)
    return dest


# ══════════════════════════════════════════════════════════════════
#  Read
# ══════════════════════════════════════════════════════════════════
def read_file(path: str, start_line: int = 1, end_line: int = 0) -> str:
    """Read a text file, optionally a line range. Output is numbered so the
    model can quote a line back when asking for an edit."""
    try:
        p = resolve(path, must_exist=True)
    except WorkspaceError as e:
        return str(e)

    if os.path.isdir(p):
        return f"'{rel(p)}' is a directory. Use list_dir."
    if _is_binary(p):
        return f"'{rel(p)}' looks like a binary file; refusing to read as text."

    size = os.path.getsize(p)
    try:
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
    except Exception as e:
        return f"Could not read '{rel(p)}': {e}"

    total = len(lines)
    start = max(1, int(start_line or 1))
    end = int(end_line or 0) or total
    end = min(end, total)
    if start > total:
        return f"'{rel(p)}' has only {total} lines."

    chunk = lines[start - 1:end]
    out, used = [], 0
    for i, line in enumerate(chunk, start):
        used += len(line)
        if used > MAX_READ_BYTES:
            out.append(f"… truncated at {MAX_READ_BYTES} bytes; "
                       f"ask for a narrower line range.")
            break
        out.append(f"{i:5d}  {line.rstrip()}")

    head = f"{rel(p)}  ({total} lines, {size} bytes)"
    if start > 1 or end < total:
        head += f"  showing {start}-{end}"
    return head + "\n" + "\n".join(out)


def list_dir(path: str = ".") -> str:
    try:
        p = resolve(path, must_exist=True)
    except WorkspaceError as e:
        return str(e)
    if not os.path.isdir(p):
        return f"'{rel(p)}' is a file, not a directory."

    try:
        entries = sorted(os.listdir(p))
    except PermissionError:
        return f"Permission denied: '{rel(p)}'."

    dirs = [e for e in entries if os.path.isdir(os.path.join(p, e))]
    files = [e for e in entries if os.path.isfile(os.path.join(p, e))]
    lines = [f"{rel(p)}/"]
    for d in dirs[:40]:
        lines.append(f"  {d}/")
    for f in files[:60]:
        try:
            sz = os.path.getsize(os.path.join(p, f))
        except OSError:
            sz = 0
        lines.append(f"  {f}  ({sz} B)")
    if len(dirs) > 40 or len(files) > 60:
        lines.append(f"  … {len(dirs)} folders, {len(files)} files total")
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════
#  Find and grep
# ══════════════════════════════════════════════════════════════════
def find_files(pattern: str, path: str = ".") -> str:
    """Locate files by glob, e.g. '*.py' or 'test_*'."""
    try:
        root = resolve(path, must_exist=True)
    except WorkspaceError as e:
        return str(e)

    pat = (pattern or "*").strip()
    if "/" not in pat and "\\" not in pat and "*" not in pat and "." not in pat:
        pat = f"*{pat}*"          # bare word means "name contains"

    hits = []
    for dirpath, _, filenames in _walk(root):
        for fn in filenames:
            if fnmatch.fnmatch(fn, pat) or fnmatch.fnmatch(fn.lower(), pat.lower()):
                hits.append(os.path.join(dirpath, fn))
                if len(hits) >= 200:
                    break
        if len(hits) >= 200:
            break

    if not hits:
        return f"No files matching '{pattern}' under {rel(root)}/."
    hits.sort()
    lines = [f"{len(hits)} match(es) for '{pattern}':"]
    lines += [f"  {rel(h)}" for h in hits[:60]]
    if len(hits) > 60:
        lines.append(f"  … and {len(hits) - 60} more")
    return "\n".join(lines)


def grep(pattern: str, path: str = ".", file_glob: str = "*") -> str:
    """Search file contents for a regular expression."""
    try:
        root = resolve(path, must_exist=True)
    except WorkspaceError as e:
        return str(e)

    try:
        rx = re.compile(pattern, re.IGNORECASE)
    except re.error as e:
        return f"Bad search pattern: {e}"

    targets = []
    if os.path.isfile(root):
        targets = [root]
    else:
        for dirpath, _, filenames in _walk(root):
            for fn in filenames:
                if fnmatch.fnmatch(fn, file_glob or "*"):
                    targets.append(os.path.join(dirpath, fn))

    out, count, scanned = [], 0, 0
    for fp in targets:
        if _is_binary(fp):
            continue
        scanned += 1
        try:
            with open(fp, "r", encoding="utf-8", errors="replace") as f:
                for n, line in enumerate(f, 1):
                    if rx.search(line):
                        out.append(f"  {rel(fp)}:{n}  {line.strip()[:160]}")
                        count += 1
                        if count >= MAX_GREP_MATCHES:
                            break
        except Exception:
            continue
        if count >= MAX_GREP_MATCHES:
            out.append(f"  … stopped at {MAX_GREP_MATCHES} matches")
            break

    if not out:
        return f"No matches for '{pattern}' in {scanned} file(s) under {rel(root)}/."
    return f"{count} match(es) for '{pattern}':\n" + "\n".join(out)


# ══════════════════════════════════════════════════════════════════
#  Write and edit
# ══════════════════════════════════════════════════════════════════
def write_file(path: str, content: str) -> str:
    """Create or overwrite a file. Always backs up an existing one first."""
    try:
        p = resolve(path)
    except WorkspaceError as e:
        return str(e)
    if os.path.isdir(p):
        return f"'{rel(p)}' is a directory."

    existed = os.path.exists(p)
    saved = backup(p) if existed else ""
    try:
        os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
        with open(p, "w", encoding="utf-8", newline="") as f:
            f.write(content or "")
    except Exception as e:
        return f"Could not write '{rel(p)}': {e}"

    n = len((content or "").splitlines())
    msg = f"{'Overwrote' if existed else 'Created'} {rel(p)} ({n} lines)."
    if saved:
        msg += f" Previous version saved to {rel(saved)}."
    return msg


def edit_file(path: str, old_text: str, new_text: str) -> str:
    """Replace an exact snippet, which must appear exactly once.

    Uniqueness is the safety property. A model asked to change "the timeout"
    will happily hand over a string that occurs in six places; refusing is the
    only way to avoid silently rewriting the other five.
    """
    try:
        p = resolve(path, must_exist=True)
    except WorkspaceError as e:
        return str(e)
    if not old_text:
        return "edit_file needs the exact text to replace."
    if _is_binary(p):
        return f"'{rel(p)}' is binary; refusing to edit."

    try:
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            src = f.read()
    except Exception as e:
        return f"Could not read '{rel(p)}': {e}"

    hits = src.count(old_text)
    if hits == 0:
        return (f"That exact text is not in {rel(p)}. Read the file first and "
                "copy the snippet verbatim, including indentation.")
    if hits > 1:
        return (f"That text appears {hits} times in {rel(p)}. Include more "
                "surrounding lines so the match is unique.")

    saved = backup(p)
    try:
        with open(p, "w", encoding="utf-8", newline="") as f:
            f.write(src.replace(old_text, new_text or "", 1))
    except Exception as e:
        return f"Could not write '{rel(p)}': {e}"

    line = src[:src.index(old_text)].count("\n") + 1
    return (f"Edited {rel(p)} at line {line}. "
            f"Previous version saved to {rel(saved)}.")


def restore_backup(name: str = "") -> str:
    """List backups, or restore one by filename."""
    root = os.path.join(workspace(), BACKUP_DIR)
    if not os.path.isdir(root):
        return "No backups have been taken."
    backups = sorted(os.listdir(root), reverse=True)
    if not name:
        if not backups:
            return "No backups have been taken."
        return "Backups (newest first):\n" + "\n".join(f"  {b}" for b in backups[:20])

    match = next((b for b in backups if b == name or b.startswith(name)), None)
    if not match:
        return f"No backup named '{name}'. Use restore_backup() to list them."
    # "foo.py.20260727-181500.bak" -> "foo.py"
    original = match.rsplit(".", 3)[0] if match.endswith(".bak") else match
    target = os.path.join(workspace(), original)
    try:
        shutil.copy2(os.path.join(root, match), target)
    except Exception as e:
        return f"Could not restore: {e}"
    return f"Restored {original} from {match}."


# ══════════════════════════════════════════════════════════════════
#  Shell (opt-in)
# ══════════════════════════════════════════════════════════════════
# Off by default. A 3B model that mis-parses "clean up the build folder" into
# a recursive delete is not a hypothetical, and unlike an edit there is no
# backup to restore from.
_SHELL_DENY = re.compile(
    r"\b(rm\s+-rf|del\s+/[sf]|format\s|mkfs|dd\s+if=|shutdown|reboot|"
    r"rmdir\s+/s|Remove-Item.*-Recurse|reg\s+delete|takeown|icacls|"
    r"net\s+user|schtasks|curl|wget|Invoke-WebRequest|pip\s+install|"
    r"npm\s+install)\b", re.I)


def run_command(command: str) -> str:
    if not ALLOW_SHELL:
        return ("Shell execution is disabled. Set ALLOW_SHELL = True in "
                "config.py to enable it — read the warning there first.")
    cmd = (command or "").strip()
    if not cmd:
        return "No command given."
    if _SHELL_DENY.search(cmd):
        return (f"Refused: '{cmd}' matches a destructive or network pattern. "
                "Run it yourself if you meant it.")

    try:
        r = subprocess.run(cmd, shell=True, cwd=workspace(), capture_output=True,
                           text=True, timeout=SHELL_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return f"Command timed out after {SHELL_TIMEOUT_S}s."
    except Exception as e:
        return f"Could not run command: {e}"

    out = (r.stdout or "") + (("\n" + r.stderr) if r.stderr else "")
    out = out.strip() or "(no output)"
    if len(out) > 4000:
        out = out[:4000] + "\n… output truncated"
    return f"exit {r.returncode}\n{out}"


# ══════════════════════════════════════════════════════════════════
#  Orientation
# ══════════════════════════════════════════════════════════════════
def project_overview() -> str:
    """A quick map of the workspace, for when the user asks what is here."""
    root = workspace()
    if not os.path.isdir(root):
        return f"Workspace {root} does not exist."

    by_ext, total, biggest = {}, 0, []
    for dirpath, _, filenames in _walk(root):
        for fn in filenames:
            ext = os.path.splitext(fn)[1].lower() or "(none)"
            by_ext[ext] = by_ext.get(ext, 0) + 1
            total += 1
            fp = os.path.join(dirpath, fn)
            if ext in (".py", ".js", ".html", ".md"):
                try:
                    biggest.append((os.path.getsize(fp), rel(fp)))
                except OSError:
                    pass

    biggest.sort(reverse=True)
    top = sorted(by_ext.items(), key=lambda kv: -kv[1])[:8]
    lines = [f"Workspace: {root}", f"{total} files (excluding {', '.join(sorted(SKIP_DIRS))})",
             "By type: " + ", ".join(f"{e} x{c}" for e, c in top)]
    if biggest:
        lines.append("Largest source files:")
        lines += [f"  {n}  ({s} B)" for s, n in biggest[:10]]
    return "\n".join(lines)
