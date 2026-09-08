# ─────────────────────────────────────────────
#  skills.py  –  Everything MAVERICK can *do*
# ─────────────────────────────────────────────

import os
import re
import glob
import math
import subprocess
import datetime
import psutil

import codetools
import survival

# ── Tool schema for Ollama (OpenAI-compatible format) ───────────────────────

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Return the current time of day.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_date",
            "description": "Return today's date and day of the week.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_application",
            "description": (
                "Open an application or program on Windows. "
                "Examples: notepad, calculator, chrome, explorer, vscode, cmd."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "app_name": {
                        "type": "string",
                        "description": "Name of the application to open.",
                    }
                },
                "required": ["app_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": (
                "Evaluate a mathematical expression. "
                "Supports: +, -, *, /, sqrt(), sin(), cos(), log(), pow(), "
                "pi, e, and '15% of 200' style percentage queries."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The expression to evaluate, e.g. 'sqrt(144)' or '12 * 8'.",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_system_info",
            "description": "Get current CPU usage, RAM usage, and disk space.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files and folders in a directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "directory": {
                        "type": "string",
                        "description": "Path to list. Use '~' for the home folder.",
                    }
                },
                "required": ["directory"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Search for files by name or wildcard pattern (e.g. '*.pdf').",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {
                        "type": "string",
                        "description": "Filename or glob pattern to search for.",
                    },
                    "directory": {
                        "type": "string",
                        "description": "Root directory to search in (optional, defaults to home folder).",
                    },
                },
                "required": ["filename"],
            },
        },
    },
    # ── Code tools ───────────────────────────────────────────────────────
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read a text or source file and return it with line numbers. "
                "Use this before editing anything, so you can copy the exact "
                "snippet to replace. Pass start_line/end_line for a large file."),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string",
                             "description": "File path, relative to the workspace."},
                    "start_line": {"type": "integer", "description": "First line (1-based)."},
                    "end_line": {"type": "integer", "description": "Last line. 0 = to the end."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_files",
            "description": (
                "Locate files by name or glob, e.g. '*.py', 'test_*', or a bare "
                "word to match any filename containing it."),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Glob or partial filename."},
                    "path": {"type": "string", "description": "Folder to search. Default: workspace root."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": (
                "Search file CONTENTS for a regular expression, and report each "
                "match with its file and line number. Use this to find where "
                "something is defined or used."),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regular expression to search for."},
                    "path": {"type": "string", "description": "Folder or file to search."},
                    "file_glob": {"type": "string", "description": "Limit to matching filenames, e.g. '*.py'."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": (
                "Replace an exact snippet in a file. The old text must appear "
                "EXACTLY ONCE — read the file first and copy it verbatim, "
                "including indentation. The previous version is backed up."),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File to edit."},
                    "old_text": {"type": "string", "description": "Exact text to replace, copied from the file."},
                    "new_text": {"type": "string", "description": "Replacement text."},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": (
                "Create a new file, or overwrite an existing one entirely. "
                "Prefer edit_file for changing part of a file. Any existing "
                "version is backed up first."),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File to write."},
                    "content": {"type": "string", "description": "Full contents of the file."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List the folders and files in a directory of the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory. Default: workspace root."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "project_overview",
            "description": (
                "Summarise the workspace: how many files, of what types, and "
                "the largest source files. Use when asked what a project is or "
                "what is in it."),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": (
                "Run a shell command in the workspace. Disabled unless the user "
                "has turned it on in config; destructive and network commands "
                "are always refused."),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "The command line to run."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "map_coverage",
            "description": (
                "Report what the offline map actually covers: geographic "
                "bounds, zoom levels and how many settlements are indexed. "
                "Use when asked which regions are available or whether a "
                "place should be findable."),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "remember_fact",
            "description": "Save an important fact about the user to long-term memory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "fact": {
                        "type": "string",
                        "description": "The fact to save.",
                    }
                },
                "required": ["fact"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recall_facts",
            "description": "Search and retrieve facts previously saved to long-term memory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "What to look up in memory.",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "assess_survival_priority",
            "description": (
                "Triage a survival or emergency situation into the rule-of-threes "
                "priority order (air, shelter, water, food). Use whenever the user "
                "describes being stranded, injured, exposed, or in a disaster."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "situation": {
                        "type": "string",
                        "description": "The situation as the user described it.",
                    }
                },
                "required": ["situation"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "survival_protocol",
            "description": (
                "Look up verified survival doctrine on one topic. Topics: "
                "priorities, water, shelter, signal, bleeding, medical, "
                "navigation, disaster, food."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": "Topic name or a keyword such as 'hypothermia'.",
                    }
                },
                "required": ["topic"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_model_status",
            "description": (
                "Report which local models MAVERICK has routed to each debate role, "
                "the current RAM tier, and why. Use when the user asks what model "
                "is running or how model switching decided."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]

# ── Implementations ──────────────────────────────────────────────────────────

def get_current_time() -> str:
    return f"The current time is {datetime.datetime.now().strftime('%I:%M %p')}."


def get_current_date() -> str:
    return f"Today is {datetime.datetime.now().strftime('%A, %B %d, %Y')}."


def open_application(app_name: str) -> str:
    app_map = {
        "notepad":          "notepad.exe",
        "calculator":       "calc.exe",
        "calc":             "calc.exe",
        "paint":            "mspaint.exe",
        "explorer":         "explorer.exe",
        "file explorer":    "explorer.exe",
        "cmd":              "cmd.exe",
        "command prompt":   "cmd.exe",
        "terminal":         "cmd.exe",
        "chrome":           "chrome.exe",
        "google chrome":    "chrome.exe",
        "browser":          "chrome.exe",
        "edge":             "msedge.exe",
        "firefox":          "firefox.exe",
        "word":             "winword.exe",
        "excel":            "excel.exe",
        "powerpoint":       "powerpnt.exe",
        "vscode":           "code.exe",
        "visual studio code": "code.exe",
        "task manager":     "taskmgr.exe",
        "spotify":          "spotify.exe",
        "discord":          "discord.exe",
    }
    exe = app_map.get(app_name.lower().strip(), app_name)
    try:
        subprocess.Popen(exe, shell=True)
        return f"Opened {app_name}."
    except Exception as e:
        return f"Could not open '{app_name}': {e}"


def calculate(expression: str) -> str:
    try:
        # Handle "X% of Y" naturally
        match = re.match(r"(\d+\.?\d*)\s*%\s*of\s*(\d+\.?\d*)", expression, re.IGNORECASE)
        if match:
            pct, val = float(match.group(1)), float(match.group(2))
            return f"{pct}% of {val} = {(pct / 100) * val}"

        safe = {k: getattr(math, k) for k in dir(math) if not k.startswith("_")}
        safe.update({"abs": abs, "round": round})
        result = eval(expression, {"__builtins__": {}}, safe)
        return f"{expression} = {result}"
    except ZeroDivisionError:
        return "Error: division by zero."
    except Exception as e:
        return f"Could not evaluate '{expression}': {e}"


def get_system_info() -> str:
    try:
        cpu  = psutil.cpu_percent(interval=1)
        ram  = psutil.virtual_memory()
        drive = os.path.splitdrive(os.path.abspath("."))[0] + "\\"
        try:
            disk = psutil.disk_usage(drive)
            disk_line = (f"Disk ({drive}): "
                         f"{disk.used/(1024**3):.1f} GB / {disk.total/(1024**3):.1f} GB "
                         f"({disk.percent}% used)")
        except Exception:
            disk_line = "Disk: unavailable"

        return (
            f"CPU: {cpu}%\n"
            f"RAM: {ram.used/(1024**3):.1f} GB / {ram.total/(1024**3):.1f} GB ({ram.percent}% used)\n"
            f"{disk_line}"
        )
    except Exception as e:
        return f"Error fetching system info: {e}"


def list_files(directory: str) -> str:
    try:
        path = os.path.expanduser(directory)
        if not os.path.exists(path):
            return f"'{directory}' does not exist."
        if not os.path.isdir(path):
            return f"'{directory}' is not a directory."

        items = os.listdir(path)
        dirs  = sorted(f for f in items if os.path.isdir(os.path.join(path, f)))
        files = sorted(f for f in items if os.path.isfile(os.path.join(path, f)))

        lines = [f"Contents of {path}:"]
        if dirs:
            lines.append(f"  Folders ({len(dirs)}): " + ", ".join(dirs[:15]))
        if files:
            lines.append(f"  Files   ({len(files)}): " + ", ".join(files[:15]))
        if not dirs and not files:
            lines.append("  (empty)")
        return "\n".join(lines)
    except PermissionError:
        return f"Permission denied: '{directory}'."
    except Exception as e:
        return f"Error listing '{directory}': {e}"


def search_files(filename: str, directory: str = None) -> str:
    try:
        root = os.path.expanduser(directory) if directory else os.path.expanduser("~")
        if not os.path.exists(root):
            return f"Search root '{root}' does not exist."

        matches = glob.glob(os.path.join(root, "**", filename), recursive=True)[:15]
        if not matches:
            return f"No files matching '{filename}' found under {root}."

        lines = [f"Found {len(matches)} match(es) for '{filename}':"]
        lines += [f"  {m}" for m in matches]
        return "\n".join(lines)
    except Exception as e:
        return f"Search error: {e}"


# ── MAVERICK-specific skills ─────────────────────────────────────────────────

def pin_model(model: str = "") -> str:
    """Force every debate role onto one model, so a same-weights baseline can
    be produced for comparison against the normal cross-family routing."""
    from model_router import ROUTER
    name = (model or "").strip()
    installed = ROUTER.decision.installed
    if not name:
        return "Usage: /pin <model>. Installed: " + ", ".join(installed)
    match = next((m for m in installed if m == name or m.startswith(name)), None)
    if match is None:
        return f"'{name}' is not installed. Available: " + ", ".join(installed)
    ROUTER.pin(match)
    return f"Pinned {match} for every role.\n\n" + ROUTER.status()


def unpin_model() -> str:
    from model_router import ROUTER
    ROUTER.pin(None)
    return "Unpinned — RAM-aware routing restored.\n\n" + ROUTER.status()


def session_metrics() -> str:
    import metrics
    return metrics.report()


def complexity() -> str:
    import metrics
    return metrics.complexity_table()


def map_coverage() -> str:
    import geo
    return geo.coverage()


def assess_survival_priority(situation: str) -> str:
    return survival.assess_priority(situation)


def survival_protocol(topic: str) -> str:
    return survival.protocol(topic)


def get_model_status() -> str:
    # Imported lazily so skills.py stays importable without a live Ollama.
    from model_router import ROUTER
    return ROUTER.status()


# ── Dispatcher (memory-dependent tools are handled in brain.py) ──────────────

SKILL_MAP = {
    # Code tools live in codetools.py, which enforces the workspace sandbox,
    # the backup-before-write rule and the unique-match rule for edits.
    "read_file":                codetools.read_file,
    "find_files":               codetools.find_files,
    "grep":                     codetools.grep,
    "edit_file":                codetools.edit_file,
    "write_file":               codetools.write_file,
    "list_dir":                 codetools.list_dir,
    "project_overview":         codetools.project_overview,
    "run_command":              codetools.run_command,
    "restore_backup":           codetools.restore_backup,
    "map_coverage":             map_coverage,
    "session_metrics":          session_metrics,
    "complexity":               complexity,
    "pin_model":                pin_model,
    "unpin_model":              unpin_model,

    "get_current_time":         get_current_time,
    "get_current_date":         get_current_date,
    "open_application":         open_application,
    "calculate":                calculate,
    "get_system_info":          get_system_info,
    "list_files":               list_files,
    "search_files":             search_files,
    "assess_survival_priority": assess_survival_priority,
    "survival_protocol":        survival_protocol,
    "get_model_status":         get_model_status,
}


def execute_skill(name: str, args: dict) -> str:
    fn = SKILL_MAP.get(name)
    if fn is None:
        return f"Unknown skill: '{name}'"
    try:
        return fn(**args)
    except TypeError as e:
        return f"Bad arguments for '{name}': {e}"
