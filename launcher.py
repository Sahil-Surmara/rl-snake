#!/usr/bin/env python3
"""
RL Snake Project — Pre-Flight Checker & GUI Launcher.
Run from the project folder with:
  macOS/Linux: python3 launcher.py   (or: python launcher.py inside .venv)
  Windows:     python launcher.py
"""
from __future__ import annotations

import importlib.metadata
import importlib.util
import os
from pathlib import Path
import platform
import queue
import subprocess
import sys
import threading
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent

REQUIRED_PACKAGES: List[Tuple[str, str, bool]] = [
    # (import_name, pip_display_name, is_critical)
    ("torch", "torch", True),
    ("numpy", "numpy", True),
    ("pygame", "pygame-ce", True),
    ("matplotlib", "matplotlib", False),
    ("PIL", "pillow", False),
    ("pytest", "pytest", False),
]

MODEL_CHECKPOINTS: Dict[str, Path] = {
    "basic": PROJECT_ROOT / "runs/dqn_10feat_v1/best_model.pth",
    "spatial": PROJECT_ROOT / "runs/dqn_spatial_v1/best_model.pth",
    "maze": PROJECT_ROOT / "runs/dueling_maze_v1/best_model.pth",
    "cnn_v1": PROJECT_ROOT / "runs/cnn_ppo_v1/best_model.pth",
    "cnn_v2": PROJECT_ROOT / "runs/cnn_ppo_v2/best_model.pth",
    "cnn_v2_2": PROJECT_ROOT / "runs/cnn_ppo_v2_2/best_model.pth",
    "hybrid": PROJECT_ROOT / "runs/hybrid_ppo_v1/best_model.pth",
}

FIXED_12X12_AGENTS = {"cnn_v2", "cnn_v2_2", "hybrid"}


def _get_pkg_version(import_name: str, pip_name: str) -> Optional[str]:
    if importlib.util.find_spec(import_name) is None:
        return None
    candidates = [pip_name, import_name]
    if import_name == "pygame":
        candidates = ["pygame-ce", "pygame"]
    elif import_name == "PIL":
        candidates = ["pillow", "Pillow"]
    for dist in candidates:
        try:
            return importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            continue
    return "installed"


def _play_py_supports_all_models() -> bool:
    play_file = PROJECT_ROOT / "src" / "play.py"
    if not play_file.exists():
        return False
    try:
        text = play_file.read_text(encoding="utf-8", errors="ignore")
        return '"hybrid"' in text and '"cnn_v2_2"' in text
    except OSError:
        return False


def run_health_checks() -> Dict[str, object]:
    """Inspects directory, Python version, venv, packages, scripts, and model files."""
    checks: List[Dict[str, str]] = []
    mac_cmds: List[str] = []
    win_cmds: List[str] = []
    plain_steps: List[str] = []

    critical_fail = False
    has_warnings = False

    # 1. Working directory check
    cwd = Path.cwd().resolve()
    if cwd == PROJECT_ROOT:
        checks.append({
            "name": "Project Folder",
            "status": "PASS",
            "detail": f"Running inside {PROJECT_ROOT.name}/",
        })
    else:
        has_warnings = True
        checks.append({
            "name": "Project Folder",
            "status": "WARN",
            "detail": f"Terminal is in '{cwd.name}', expected '{PROJECT_ROOT.name}' (launcher will auto-fix paths)",
        })
        mac_cmds.append(f'cd "{PROJECT_ROOT}"')
        win_cmds.append(f'cd "{PROJECT_ROOT}"')
        plain_steps.append(f"Open your terminal inside the '{PROJECT_ROOT.name}' folder before running commands.")

    # 2. Python version check
    ver = sys.version_info
    ver_str = f"{ver.major}.{ver.minor}.{ver.micro}"
    if ver >= (3, 10):
        checks.append({
            "name": "Python Version",
            "status": "PASS",
            "detail": f"Python {ver_str} (requires 3.10+)",
        })
    else:
        critical_fail = True
        checks.append({
            "name": "Python Version",
            "status": "FAIL",
            "detail": f"Python {ver_str} is too old — install Python 3.10 or newer",
        })
        plain_steps.append("Install Python 3.10+ from https://www.python.org/downloads/ (on Windows, tick 'Add Python to PATH').")

    # 3. Virtual environment check
    in_venv = (sys.prefix != sys.base_prefix) or bool(os.environ.get("VIRTUAL_ENV"))
    venv_dir = PROJECT_ROOT / ".venv"
    if in_venv:
        checks.append({
            "name": "Virtual Env (.venv)",
            "status": "PASS",
            "detail": f"Active ({Path(sys.prefix).name})",
        })
    else:
        has_warnings = True
        if venv_dir.exists():
            checks.append({
                "name": "Virtual Env (.venv)",
                "status": "WARN",
                "detail": "Found .venv folder, but it is NOT activated",
            })
            mac_cmds.append("source .venv/bin/activate")
            win_cmds.append(r".venv\Scripts\Activate.ps1")
            plain_steps.append("Activate the existing .venv environment, then re-run 'python launcher.py'.")
        else:
            checks.append({
                "name": "Virtual Env (.venv)",
                "status": "WARN",
                "detail": "Not using a virtual environment (.venv not created yet)",
            })
            mac_cmds.extend(["python3 -m venv .venv", "source .venv/bin/activate"])
            win_cmds.extend(["python -m venv .venv", r".venv\Scripts\Activate.ps1"])
            plain_steps.append("Create and activate a .venv virtual environment so packages stay isolated.")

    # 4. Dependencies check
    missing_pkgs: List[str] = []
    installed_summary: List[str] = []
    for imp_name, pip_name, is_crit in REQUIRED_PACKAGES:
        pkg_ver = _get_pkg_version(imp_name, pip_name)
        if pkg_ver is None:
            missing_pkgs.append(pip_name)
            if is_crit:
                critical_fail = True
            else:
                has_warnings = True
        else:
            installed_summary.append(f"{pip_name} {pkg_ver}")

    if not missing_pkgs:
        checks.append({
            "name": "Dependencies",
            "status": "PASS",
            "detail": ", ".join(installed_summary),
        })
    else:
        checks.append({
            "name": "Dependencies",
            "status": "FAIL" if critical_fail else "WARN",
            "detail": f"Missing: {', '.join(missing_pkgs)}",
        })
        req_file = PROJECT_ROOT / "requirements.txt"
        install_cmd = (
            "pip install -r requirements.txt"
            if req_file.exists()
            else f"pip install {' '.join(missing_pkgs)}"
        )
        mac_cmds.append(install_cmd)
        win_cmds.append(install_cmd)
        plain_steps.append(
            f"Install the missing Python libraries ({', '.join(missing_pkgs)}) using pip."
        )

    # 5. Core scripts check
    core_files = ["src/snake_env.py", "src/showcase.py", "src/final_eval.py", "src/play.py"]
    missing_core = [f for f in core_files if not (PROJECT_ROOT / f).exists()]
    has_extra = (PROJECT_ROOT / "src" / "extra_policies.py").exists()
    play_updated = _play_py_supports_all_models()

    if missing_core:
        critical_fail = True
        checks.append({
            "name": "Project Scripts",
            "status": "FAIL",
            "detail": f"Missing core files: {', '.join(missing_core)}",
        })
        plain_steps.append("Make sure you downloaded/extracted the entire 'rl-snake' folder including 'src/'.")
    elif not play_updated or not has_extra:
        has_warnings = True
        notes = []
        if not play_updated:
            notes.append("src/play.py needs update for Models 3-5")
            plain_steps.append("Update src/play.py with the latest code so Models 3, 4, and 5 can run individually.")
        if not has_extra:
            notes.append("src/extra_policies.py not added yet")
            plain_steps.append("Add src/extra_policies.py to enable Shortcut Hamiltonian and Compact Filler.")
        checks.append({
            "name": "Project Scripts",
            "status": "WARN",
            "detail": " | ".join(notes),
        })
    else:
        checks.append({
            "name": "Project Scripts",
            "status": "PASS",
            "detail": "All scripts present & play.py supports Models 1–5",
        })

    # 6. Trained model checkpoints check
    found_models = [k for k, p in MODEL_CHECKPOINTS.items() if p.exists()]
    missing_models = [k for k, p in MODEL_CHECKPOINTS.items() if not p.exists()]
    if len(found_models) == len(MODEL_CHECKPOINTS):
        checks.append({
            "name": "Trained Models",
            "status": "PASS",
            "detail": f"All {len(found_models)}/7 trained checkpoints found in runs/",
        })
    elif found_models:
        has_warnings = True
        checks.append({
            "name": "Trained Models",
            "status": "WARN",
            "detail": f"{len(found_models)}/7 found (missing: {', '.join(missing_models)})",
        })
        plain_steps.append(f"Some model checkpoints are missing ({', '.join(missing_models)}). Available models still work.")
    else:
        has_warnings = True
        checks.append({
            "name": "Trained Models",
            "status": "WARN",
            "detail": "0/7 checkpoints found in runs/ (only non-ML baselines will run)",
        })
        plain_steps.append("Copy the 'runs/' folder containing the .pth model weights into the project directory.")

    if mac_cmds:
        mac_cmds.append("python launcher.py")
    if win_cmds:
        win_cmds.append("python launcher.py")

    return {
        "checks": checks,
        "critical_fail": critical_fail,
        "has_warnings": has_warnings,
        "all_good": (not critical_fail and not has_warnings),
        "mac_cmd": "\n".join(mac_cmds) if mac_cmds else "# Everything looks good! No commands needed.",
        "win_cmd": "\n".join(win_cmds) if win_cmds else "# Everything looks good! No commands needed.",
        "plain_steps": plain_steps,
        "play_updated": play_updated,
        "has_extra": has_extra,
    }


try:
    import tkinter as tk
    from tkinter import scrolledtext, ttk
except ImportError:
    print("ERROR: Tkinter GUI is not available in this Python build.")
    print("Running terminal health check instead:\n")
    report = run_health_checks()
    for item in report["checks"]:
        print(f"  [{item['status']:<4}] {item['name']:<20}: {item['detail']}")
    if not report["all_good"]:
        print("\n--- Fix Steps ---")
        for i, s in enumerate(report["plain_steps"], 1):
            print(f"  {i}. {s}")
        print("\nmacOS / Linux commands:\n" + str(report["mac_cmd"]))
        print("\nWindows (PowerShell) commands:\n" + str(report["win_cmd"]))
    sys.exit(1)


# Dark theme palette (uses ttk 'clam' so colors work cleanly on macOS AND Windows)
C_BG = "#10131C"
C_CARD = "#171B26"
C_CARD_BORDER = "#2A3246"
C_BTN = "#22293A"
C_BTN_HOVER = "#2F3A52"
C_BTN_ACCENT = "#1E7A4C"
C_BTN_ACCENT_HOVER = "#269A60"
C_BTN_DANGER = "#8E2B2B"
C_BTN_DANGER_HOVER = "#B23636"
C_TEXT = "#EDF2FA"
C_MUTED = "#98A4BC"
C_GREEN = "#38D984"
C_AMBER = "#FFC13B"
C_RED = "#EF5350"
C_CYAN = "#40D6F0"


class SnakeLauncherApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("RL Snake — Pre-Flight Check & Model Launcher")
        self.geometry("1080x740")
        self.minsize(960, 660)
        self.configure(bg=C_BG)

        self.active_proc: Optional[subprocess.Popen] = None
        self.log_queue: "queue.Queue[str]" = queue.Queue()
        self.health: Dict[str, object] = {}

        # Launch parameters
        self.seed_var = tk.StringVar(value="1000")
        self.fps_var = tk.StringVar(value="Auto")
        self.grid_var = tk.StringVar(value="12")
        self.no_starv_var = tk.BooleanVar(value=False)
        self.same_seed_var = tk.BooleanVar(value=False)

        self._setup_styles()

        self.container = tk.Frame(self, bg=C_BG)
        self.container.pack(fill="both", expand=True)

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._poll_logs()

        # Run initial pre-flight check
        self.health = run_health_checks()
        if self.health["all_good"]:
            self.show_menu_screen(banner_msg="All pre-flight checks passed — ready to launch!")
        else:
            self.show_check_screen()

    def _setup_styles(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")

        style.configure("TFrame", background=C_BG)
        style.configure("Card.TFrame", background=C_CARD)
        style.configure("TLabel", background=C_BG, foreground=C_TEXT, font=("Menlo", 11))
        style.configure("Card.TLabel", background=C_CARD, foreground=C_TEXT, font=("Menlo", 10))
        style.configure("Muted.TLabel", background=C_CARD, foreground=C_MUTED, font=("Menlo", 9))

        style.configure(
            "Launch.TButton",
            background=C_BTN,
            foreground=C_TEXT,
            borderwidth=1,
            focusthickness=0,
            padding=(10, 7),
            font=("Menlo", 10, "bold"),
            anchor="w",
        )
        style.map(
            "Launch.TButton",
            background=[("disabled", "#181C26"), ("active", C_BTN_HOVER)],
            foreground=[("disabled", "#556078"), ("active", "#FFFFFF")],
        )

        style.configure(
            "Accent.TButton",
            background=C_BTN_ACCENT,
            foreground="#FFFFFF",
            borderwidth=0,
            padding=(12, 8),
            font=("Menlo", 10, "bold"),
            anchor="w",
        )
        style.map(
            "Accent.TButton",
            background=[("disabled", "#1B3B2B"), ("active", C_BTN_ACCENT_HOVER)],
            foreground=[("disabled", "#6C8A7A")],
        )

        style.configure(
            "Small.TButton",
            background=C_BTN,
            foreground=C_TEXT,
            borderwidth=1,
            padding=(8, 4),
            font=("Menlo", 9, "bold"),
        )
        style.map("Small.TButton", background=[("active", C_BTN_HOVER)])

        style.configure(
            "Danger.TButton",
            background=C_BTN_DANGER,
            foreground="#FFFFFF",
            borderwidth=0,
            padding=(8, 4),
            font=("Menlo", 9, "bold"),
        )
        style.map("Danger.TButton", background=[("active", C_BTN_DANGER_HOVER)])

        style.configure(
            "Dark.TCheckbutton",
            background=C_CARD,
            foreground=C_TEXT,
            font=("Menlo", 10),
        )
        style.map("Dark.TCheckbutton", background=[("active", C_CARD)])

        style.configure(
            "Dark.TCombobox",
            fieldbackground=C_BTN,
            background=C_BTN,
            foreground=C_TEXT,
            arrowcolor=C_TEXT,
        )

    def _clear_container(self) -> None:
        for widget in self.container.winfo_children():
            widget.destroy()

    # =========================================================================
    # SCREEN 1: PRE-FLIGHT SYSTEM CHECK
    # =========================================================================
    def show_check_screen(self) -> None:
        self._clear_container()
        self.health = run_health_checks()

        # Header
        hdr = tk.Frame(self.container, bg="#0B0E15", pady=14, padx=20)
        hdr.pack(fill="x")
        tk.Label(
            hdr,
            text="RL SNAKE — PRE-FLIGHT ENVIRONMENT CHECK",
            bg="#0B0E15",
            fg=C_TEXT,
            font=("Menlo", 15, "bold"),
        ).pack(side="left")
        tk.Label(
            hdr,
            text=f"OS: {platform.system()} ({platform.machine()})",
            bg="#0B0E15",
            fg=C_CYAN,
            font=("Menlo", 10, "bold"),
        ).pack(side="right")

        body = tk.Frame(self.container, bg=C_BG, padx=20, pady=14)
        body.pack(fill="both", expand=True)

        # Status list card
        card = tk.Frame(body, bg=C_CARD, highlightbackground=C_CARD_BORDER, highlightthickness=1, padx=16, pady=12)
        card.pack(fill="x", pady=(0, 12))

        tk.Label(
            card,
            text="Environment Diagnostics",
            bg=C_CARD,
            fg=C_CYAN,
            font=("Menlo", 11, "bold"),
        ).pack(anchor="w", pady=(0, 8))

        for chk in self.health["checks"]:
            row = tk.Frame(card, bg=C_CARD, pady=3)
            row.pack(fill="x")
            st = chk["status"]
            st_col = C_GREEN if st == "PASS" else (C_AMBER if st == "WARN" else C_RED)
            tk.Label(
                row, text=f"[{st:<4}]", bg=C_CARD, fg=st_col, font=("Menlo", 10, "bold"), width=7, anchor="w"
            ).pack(side="left")
            tk.Label(
                row, text=f"{chk['name']}:", bg=C_CARD, fg=C_TEXT, font=("Menlo", 10, "bold"), width=21, anchor="w"
            ).pack(side="left")
            tk.Label(
                row, text=chk["detail"], bg=C_CARD, fg=C_MUTED if st == "PASS" else C_TEXT, font=("Menlo", 10), anchor="w"
            ).pack(side="left", fill="x", expand=True)

        # Plain-English steps + OS commands
        if not self.health["all_good"]:
            steps_card = tk.Frame(body, bg=C_CARD, highlightbackground=C_CARD_BORDER, highlightthickness=1, padx=16, pady=10)
            steps_card.pack(fill="x", pady=(0, 12))
            tk.Label(
                steps_card,
                text="How to Fix (Plain English)",
                bg=C_CARD,
                fg=C_AMBER,
                font=("Menlo", 11, "bold"),
            ).pack(anchor="w", pady=(0, 4))
            for i, step in enumerate(self.health["plain_steps"], 1):
                tk.Label(
                    steps_card,
                    text=f"  {i}. {step}",
                    bg=C_CARD,
                    fg=C_TEXT,
                    font=("Menlo", 10),
                    justify="left",
                    anchor="w",
                ).pack(fill="x", pady=1)

            cmd_grid = tk.Frame(body, bg=C_BG)
            cmd_grid.pack(fill="both", expand=True, pady=(0, 12))
            cmd_grid.columnconfigure(0, weight=1)
            cmd_grid.columnconfigure(1, weight=1)

            self._build_cmd_box(cmd_grid, 0, "macOS / Linux Terminal Commands", str(self.health["mac_cmd"]))
            self._build_cmd_box(cmd_grid, 1, "Windows (PowerShell) Commands", str(self.health["win_cmd"]))
        else:
            ok_card = tk.Frame(body, bg=C_CARD, highlightbackground=C_GREEN, highlightthickness=1, padx=16, pady=18)
            ok_card.pack(fill="x", pady=(6, 14))
            tk.Label(
                ok_card,
                text="Everything is configured properly! Click 'Open Launcher Menu' below to run the models.",
                bg=C_CARD,
                fg=C_GREEN,
                font=("Menlo", 11, "bold"),
            ).pack(anchor="w")

        # Action bar
        footer = tk.Frame(body, bg=C_BG)
        footer.pack(fill="x", side="bottom")

        ttk.Button(footer, text="Re-Check Environment", style="Small.TButton", command=self.show_check_screen).pack(
            side="left", padx=(0, 10)
        )

        if self.health["critical_fail"]:
            ttk.Button(
                footer,
                text="Fix Required Dependencies Before Launching",
                style="Accent.TButton",
                state="disabled",
            ).pack(side="right")
        else:
            lbl = "Open Launcher Menu ->" if self.health["all_good"] else "Continue to Menu Anyway ->"
            ttk.Button(
                footer,
                text=lbl,
                style="Accent.TButton",
                command=lambda: self.show_menu_screen(),
            ).pack(side="right")

    def _build_cmd_box(self, parent: tk.Frame, col: int, title: str, cmd_text: str) -> None:
        pad = (0, 6) if col == 0 else (6, 0)
        frame = tk.Frame(parent, bg=C_CARD, highlightbackground=C_CARD_BORDER, highlightthickness=1, padx=12, pady=10)
        frame.grid(row=0, column=col, sticky="nsew", padx=pad)

        top = tk.Frame(frame, bg=C_CARD)
        top.pack(fill="x", pady=(0, 6))
        tk.Label(top, text=title, bg=C_CARD, fg=C_CYAN, font=("Menlo", 10, "bold")).pack(side="left")

        copy_btn = ttk.Button(top, text="Copy", style="Small.TButton")
        copy_btn.configure(command=lambda b=copy_btn, t=cmd_text: self._copy_text(t, b))
        copy_btn.pack(side="right")

        box = tk.Text(
            frame,
            height=7,
            bg="#0D1018",
            fg=C_GREEN,
            insertbackground=C_TEXT,
            relief="flat",
            font=("Menlo", 10),
            padx=8,
            pady=6,
        )
        box.insert("1.0", cmd_text)
        box.configure(state="disabled")
        box.pack(fill="both", expand=True)

    def _copy_text(self, text: str, btn: ttk.Button) -> None:
        self.clipboard_clear()
        self.clipboard_append(text)
        btn.configure(text="Copied!")
        self.after(1400, lambda: btn.configure(text="Copy") if btn.winfo_exists() else None)

    # =========================================================================
    # SCREEN 2: MAIN MODEL LAUNCHER MENU
    # =========================================================================
    def show_menu_screen(self, banner_msg: str = "") -> None:
        self._clear_container()
        self.health = run_health_checks()
        play_updated = bool(self.health["play_updated"])
        has_extra = bool(self.health["has_extra"])

        # Top header
        hdr = tk.Frame(self.container, bg="#0B0E15", pady=12, padx=18)
        hdr.pack(fill="x")
        tk.Label(
            hdr,
            text="RL SNAKE — INTERACTIVE MODEL LAUNCHER",
            bg="#0B0E15",
            fg=C_TEXT,
            font=("Menlo", 15, "bold"),
        ).pack(side="left")

        right_hdr = tk.Frame(hdr, bg="#0B0E15")
        right_hdr.pack(side="right")
        ttk.Button(right_hdr, text="System Check", style="Small.TButton", command=self.show_check_screen).pack(
            side="right"
        )

        # Settings bar
        ctrl = tk.Frame(self.container, bg=C_CARD, highlightbackground=C_CARD_BORDER, highlightthickness=1, padx=16, pady=8)
        ctrl.pack(fill="x", padx=16, pady=(10, 8))

        tk.Label(ctrl, text="Seed:", bg=C_CARD, fg=C_MUTED, font=("Menlo", 10, "bold")).pack(side="left")
        tk.Entry(
            ctrl,
            textvariable=self.seed_var,
            width=7,
            bg=C_BTN,
            fg=C_TEXT,
            insertbackground=C_TEXT,
            relief="flat",
            font=("Menlo", 10),
        ).pack(side="left", padx=(4, 14))

        tk.Label(ctrl, text="FPS:", bg=C_CARD, fg=C_MUTED, font=("Menlo", 10, "bold")).pack(side="left")
        ttk.Combobox(
            ctrl,
            textvariable=self.fps_var,
            values=("Auto", "15", "25", "40", "60", "90"),
            width=6,
            state="readonly",
            style="Dark.TCombobox",
        ).pack(side="left", padx=(4, 14))

        tk.Label(ctrl, text="Grid:", bg=C_CARD, fg=C_MUTED, font=("Menlo", 10, "bold")).pack(side="left")
        ttk.Combobox(
            ctrl,
            textvariable=self.grid_var,
            values=("12", "16", "20"),
            width=4,
            state="readonly",
            style="Dark.TCombobox",
        ).pack(side="left", padx=(4, 16))

        ttk.Checkbutton(ctrl, text="No Starvation (play.py)", variable=self.no_starv_var, style="Dark.TCheckbutton").pack(
            side="left", padx=(0, 14)
        )
        ttk.Checkbutton(ctrl, text="Same Seed (Arena)", variable=self.same_seed_var, style="Dark.TCheckbutton").pack(
            side="left"
        )

        # Main 3-column grid
        grid = tk.Frame(self.container, bg=C_BG, padx=16)
        grid.pack(fill="both", expand=True)
        for c in range(3):
            grid.columnconfigure(c, weight=1, uniform="col")
        grid.rowconfigure(0, weight=1)

        # --- Column 1: Showcases & Benchmarks ---
        col1 = self._make_card(grid, 0, "Showcases & Benchmarks", C_CYAN)
        self._add_btn(
            col1,
            "8-Model Live Projector Arena",
            "All models racing side-by-side (4x2)",
            lambda: self._launch_showcase("arena"),
            accent=True,
        )
        self._add_btn(
            col1,
            "20-Board Generation Evolution",
            "Model 5 climbing Gen 1 -> Champion",
            lambda: self._launch_showcase("evolution"),
            accent=True,
        )
        self._add_btn(
            col1,
            "Run 200-Game Test Benchmark",
            "Generates table + charts in runs/final_report/",
            lambda: self._run_command([sys.executable, "src/final_eval.py"], "200-Game Benchmark"),
        )

        tips = tk.Frame(col1, bg="#111520", highlightbackground=C_CARD_BORDER, highlightthickness=1, padx=10, pady=8)
        tips.pack(fill="x", side="bottom", pady=(10, 0))
        tk.Label(tips, text="In-Game Hotkeys", bg="#111520", fg=C_AMBER, font=("Menlo", 9, "bold")).pack(anchor="w")
        for line in (
            "Space : Pause / Resume",
            "+ / - : Faster / Slower",
            "V     : Toggle NN Graph / Heatmap",
            "R / N : Replay / Next Seed or Gen",
            "P     : Save Screenshot   |  ESC: Quit",
        ):
            tk.Label(tips, text=line, bg="#111520", fg=C_MUTED, font=("Menlo", 8)).pack(anchor="w")

        # --- Column 2: RL Models (One-by-One) ---
        col2 = self._make_card(grid, 1, "RL Models (Live Brain Viewer)", C_GREEN)
        rl_specs = [
            ("basic", "M1: Basic Double DQN", "10 sensors | 26.9 avg", False),
            ("spatial", "M2: Spatial Flood-Fill DQN", "19 sensors | 103.4 avg", False),
            ("maze", "M3: Dueling Maze DQN", "25 sensors | 97.7 avg", False),
            ("cnn_v1", "M4 v1: Pure Vision CNN", "Scratch 4x4 pool | 59.9 avg", False),
            ("cnn_v2", "M4 v2: ResNet (BC Overfit)", "Distilled | 65.6 avg", False),
            ("cnn_v2_2", "M4 v2.2: ResNet (BC Fixed)", "Distilled fixed | 70.9 avg", False),
            ("hybrid", "M5: Hybrid Vision + Maze PPO", "BEST — 120.7 avg | 56.5% Wins", True),
        ]
        for key, title, sub, is_best in rl_specs:
            ckpt_ok = MODEL_CHECKPOINTS[key].exists()
            needs_new_play = key not in ("basic", "spatial") and not play_updated
            enabled = ckpt_ok and not needs_new_play
            if not ckpt_ok:
                sub = "Checkpoint missing in runs/"
            elif needs_new_play:
                sub = "Update src/play.py to unlock"
            self._add_btn(
                col2,
                title,
                sub,
                lambda k=key: self._launch_play(k),
                accent=is_best,
                enabled=enabled,
            )

        # --- Column 3: Baselines, Algorithmic Policies & Play Yourself ---
        col3 = self._make_card(grid, 2, "Baselines, Algo & Play Yourself", C_AMBER)
        self._add_btn(col3, "Play Manually (Human)", "Arrow Keys or W/A/S/D", lambda: self._launch_play("human"))
        self._add_btn(col3, "BFS Shortest Path", "38.9 avg | greedy trap-prone", lambda: self._launch_play("bfs"))
        self._add_btn(col3, "Greedy-Safe Baseline", "19.6 avg | 1-step lookahead", lambda: self._launch_play("greedy"))
        self._add_btn(
            col3,
            "Hamiltonian Cycle (Plain)",
            "100% wins | slow full-board loop",
            lambda: self._launch_play("hamiltonian"),
        )
        self._add_btn(
            col3,
            "Shortcut Hamiltonian (Cheat Code)",
            "100% wins | dynamic fast shortcuts" if has_extra else "Add src/extra_policies.py to unlock",
            lambda: self._launch_extra("shortcut"),
            enabled=has_extra,
        )
        self._add_btn(
            col3,
            "Compact Sector-Filler",
            "Wall-hugging heuristic (no loop)" if has_extra else "Add src/extra_policies.py to unlock",
            lambda: self._launch_extra("compact"),
            enabled=has_extra,
        )
        self._add_btn(col3, "Random Baseline", "0.2 avg | sanity floor", lambda: self._launch_play("random"))

        # --- Bottom Output Console ---
        console_frame = tk.Frame(
            self.container, bg=C_CARD, highlightbackground=C_CARD_BORDER, highlightthickness=1, padx=12, pady=8
        )
        console_frame.pack(fill="x", padx=16, pady=(8, 12))

        cbar = tk.Frame(console_frame, bg=C_CARD)
        cbar.pack(fill="x", pady=(0, 4))
        self.status_lbl = tk.Label(
            cbar,
            text=banner_msg or "Ready. Pick any mode above to launch.",
            bg=C_CARD,
            fg=C_GREEN if banner_msg else C_MUTED,
            font=("Menlo", 9, "bold"),
        )
        self.status_lbl.pack(side="left")

        ttk.Button(cbar, text="Stop Running", style="Danger.TButton", command=self._stop_active).pack(
            side="right", padx=(6, 0)
        )
        ttk.Button(cbar, text="Clear Log", style="Small.TButton", command=self._clear_log).pack(side="right")

        self.log_box = scrolledtext.ScrolledText(
            console_frame,
            height=6,
            bg="#0B0E16",
            fg=C_TEXT,
            relief="flat",
            font=("Menlo", 9),
            state="disabled",
        )
        self.log_box.pack(fill="x")

    def _make_card(self, parent: tk.Frame, col: int, title: str, title_color: str) -> tk.Frame:
        pad = (0, 6) if col == 0 else ((6, 0) if col == 2 else (6, 6))
        outer = tk.Frame(parent, bg=C_CARD, highlightbackground=C_CARD_BORDER, highlightthickness=1, padx=12, pady=10)
        outer.grid(row=0, column=col, sticky="nsew", padx=pad)
        tk.Label(outer, text=title, bg=C_CARD, fg=title_color, font=("Menlo", 11, "bold")).pack(
            anchor="w", pady=(0, 8)
        )
        return outer

    def _add_btn(
        self,
        parent: tk.Frame,
        title: str,
        subtitle: str,
        command,
        accent: bool = False,
        enabled: bool = True,
    ) -> None:
        style_name = "Accent.TButton" if (accent and enabled) else "Launch.TButton"
        label = f"{title}\n  {subtitle}"
        btn = ttk.Button(
            parent,
            text=label,
            style=style_name,
            command=command,
            state=("normal" if enabled else "disabled"),
        )
        btn.pack(fill="x", pady=3)

    # =========================================================================
    # PROCESS LAUNCHING & LOG STREAMING
    # =========================================================================
    def _parse_seed(self) -> int:
        try:
            return int(self.seed_var.get().strip())
        except ValueError:
            self.seed_var.set("1000")
            return 1000

    def _parse_fps(self, default_fps: int) -> int:
        val = self.fps_var.get().strip()
        if val == "Auto":
            return default_fps
        try:
            return max(2, int(val))
        except ValueError:
            return default_fps

    def _launch_play(self, agent: str) -> None:
        grid = int(self.grid_var.get())
        if grid != 12 and agent in FIXED_12X12_AGENTS:
            self._append_log(
                f"[NOTE] '{agent}' uses a fixed 12x12 zero-pooling CNN head. "
                f"Resetting Grid to 12 (use M1, M2, M3, M4 v1, or baselines for {grid}x{grid}).\n"
            )
            grid = 12
            self.grid_var.set("12")

        seed = self._parse_seed()
        fps = self._parse_fps(0)
        cmd = [sys.executable, "src/play.py", "--agent", agent, "--seed", str(seed), "--grid-size", str(grid)]
        if fps > 0:
            cmd += ["--fps", str(fps)]
        if self.no_starv_var.get():
            cmd.append("--no-starvation")
        self._run_command(cmd, f"play.py ({agent})")

    def _launch_showcase(self, mode: str) -> None:
        seed = self._parse_seed()
        default_fps = 28 if mode == "arena" else 45
        fps = self._parse_fps(default_fps)
        cmd = [sys.executable, "src/showcase.py", "--mode", mode, "--seed", str(seed), "--fps", str(fps)]
        if mode == "arena" and self.same_seed_var.get():
            cmd.append("--same-seed")
        self._run_command(cmd, f"showcase.py ({mode})")

    def _launch_extra(self, policy: str) -> None:
        seed = self._parse_seed()
        grid = int(self.grid_var.get())
        if policy == "shortcut" and grid % 2 != 0:
            grid = 12
        fps = self._parse_fps(45 if policy == "shortcut" else 35)
        cmd = [
            sys.executable,
            "src/extra_policies.py",
            "--policy",
            policy,
            "--mode",
            "watch",
            "--grid-size",
            str(grid),
            "--seed",
            str(seed),
            "--fps",
            str(fps),
        ]
        self._run_command(cmd, f"extra_policies.py ({policy})")

    def _run_command(self, cmd: List[str], label: str) -> None:
        self._stop_active(quiet=True)
        pretty = " ".join(cmd[1:])
        self._append_log(f"\n>>> Launching {label}: python {pretty}\n")
        if hasattr(self, "status_lbl") and self.status_lbl.winfo_exists():
            self.status_lbl.configure(text=f"Running: {label}...", fg=C_CYAN)

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"

        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(PROJECT_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=env,
            )
            self.active_proc = proc
        except Exception as exc:
            self._append_log(f"[ERROR] Failed to launch: {exc}\n")
            return

        def _reader() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                self.log_queue.put(line)
            rc = proc.wait()
            self.log_queue.put(f"[Finished '{label}' with exit code {rc}]\n")

        threading.Thread(target=_reader, daemon=True).start()

    def _stop_active(self, quiet: bool = False) -> None:
        proc = self.active_proc
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
            if not quiet:
                self._append_log("[Stopped active process]\n")
        self.active_proc = None
        if hasattr(self, "status_lbl") and self.status_lbl.winfo_exists() and not quiet:
            self.status_lbl.configure(text="Stopped. Ready.", fg=C_AMBER)

    def _append_log(self, msg: str) -> None:
        if not hasattr(self, "log_box") or not self.log_box.winfo_exists():
            return
        self.log_box.configure(state="normal")
        self.log_box.insert("end", msg)
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def _clear_log(self) -> None:
        if hasattr(self, "log_box") and self.log_box.winfo_exists():
            self.log_box.configure(state="normal")
            self.log_box.delete("1.0", "end")
            self.log_box.configure(state="disabled")

    def _poll_logs(self) -> None:
        try:
            while True:
                line = self.log_queue.get_nowait()
                self._append_log(line)
                if line.startswith("[Finished ") and hasattr(self, "status_lbl") and self.status_lbl.winfo_exists():
                    self.status_lbl.configure(text="Ready.", fg=C_GREEN)
        except queue.Empty:
            pass
        self.after(100, self._poll_logs)

    def _on_close(self) -> None:
        self._stop_active(quiet=True)
        self.destroy()


if __name__ == "__main__":
    app = SnakeLauncherApp()
    app.mainloop()
