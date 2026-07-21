"""Windows desktop client for the local AI Auto Path service.

The client deliberately uses only loopback HTTP. It can start a packaged engine
process, submit an image, preview the generated Bezier path and hand the finished
image/path pair to Photoshop through the backend bridge.
"""
from __future__ import annotations

import base64
import json
import os
import secrets
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import cv2
import numpy as np


APP_NAME = "AI Auto Path"
SUPPORTED_IMAGES = [("Image files", "*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp"), ("All files", "*.*")]
BG = "#17191d"
PANEL = "#22252b"
PANEL_2 = "#2a2e35"
TEXT = "#f4f6f8"
MUTED = "#a6adb7"
BLUE = "#3b82f6"
GREEN = "#22c55e"
RED = "#ef4444"


class ApiError(RuntimeError):
    pass


class AutoPathDesktop:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("AI Auto Path · Desktop")
        self.root.geometry("1180x760")
        self.root.minsize(980, 660)
        self.root.configure(bg=BG)

        self.source_path: Path | None = None
        self.source_bgr: np.ndarray | None = None
        self.preview_bgr: np.ndarray | None = None
        self.preview_photo: tk.PhotoImage | None = None
        self.preview_scale = 1.0
        self.preview_offset = (0.0, 0.0)
        self.result: dict | None = None
        self.job_id: str | None = None
        self.engine_process: subprocess.Popen | None = None
        self.engine_stop_requested = False
        self.processing = False

        self.service_url = tk.StringVar(value="http://127.0.0.1:8766")
        self.token = tk.StringVar(value=secrets.token_urlsafe(32))
        self.engine_exe = tk.StringVar(value=str(self._default_engine_exe()))
        self.profile = tk.StringVar(value="jp-client-exact")
        self.accuracy = tk.StringVar(value="maximum")
        self.density = tk.StringVar(value="normal")
        self.keep_holes = tk.BooleanVar(value=True)
        self.offset = tk.DoubleVar(value=0.0)
        self.status_text = tk.StringVar(value="Chọn ảnh để bắt đầu.")
        self.engine_text = tk.StringVar(value="ENGINE OFFLINE")
        self.file_text = tk.StringVar(value="Chưa có ảnh")
        self.quality_text = tk.StringVar(value="Path chưa được tạo")
        self.progress_value = tk.DoubleVar(value=0)

        self._load_settings()
        self._configure_styles()
        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(500, self.check_engine)

    @staticmethod
    def _settings_path() -> Path:
        base = Path(os.environ.get("APPDATA", Path.home())) / "AI Auto Path"
        return base / "desktop.json"

    @staticmethod
    def _default_engine_exe() -> Path:
        if getattr(sys, "frozen", False):
            return Path(sys.executable).resolve().with_name("AI-Auto-Path-Engine.exe")
        return Path(__file__).resolve().parents[1] / "dist" / "AI-Auto-Path" / "AI-Auto-Path-Engine.exe"

    def _load_settings(self) -> None:
        try:
            value = json.loads(self._settings_path().read_text(encoding="utf-8"))
            self.service_url.set(value.get("serviceUrl", self.service_url.get()))
            self.token.set(value.get("token", self.token.get()))
            self.engine_exe.set(value.get("engineExe", self.engine_exe.get()))
        except (OSError, ValueError, TypeError):
            pass

    def _save_settings(self) -> None:
        path = self._settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "serviceUrl": self.service_url.get().strip(),
            "token": self.token.get().strip(),
            "engineExe": self.engine_exe.get().strip(),
        }, indent=2), encoding="utf-8")

    def _configure_styles(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TFrame", background=BG)
        style.configure("Panel.TFrame", background=PANEL)
        style.configure("TLabel", background=BG, foreground=TEXT, font=("Segoe UI", 10))
        style.configure("Panel.TLabel", background=PANEL, foreground=TEXT, font=("Segoe UI", 10))
        style.configure("Muted.TLabel", background=PANEL, foreground=MUTED, font=("Segoe UI", 9))
        style.configure("Title.TLabel", background=PANEL, foreground=TEXT, font=("Segoe UI Semibold", 19))
        style.configure("Section.TLabel", background=PANEL, foreground=TEXT, font=("Segoe UI Semibold", 11))
        style.configure("Badge.TLabel", background=PANEL_2, foreground=MUTED, padding=(9, 5), font=("Segoe UI Semibold", 8))
        style.configure("TButton", background=PANEL_2, foreground=TEXT, borderwidth=0, padding=(12, 9), font=("Segoe UI Semibold", 10))
        style.map("TButton", background=[("active", "#353a43"), ("disabled", "#292c32")], foreground=[("disabled", "#747b85")])
        style.configure("Primary.TButton", background=BLUE, foreground="#ffffff", padding=(14, 11))
        style.map("Primary.TButton", background=[("active", "#2563eb"), ("disabled", "#273a5d")])
        style.configure("Import.TButton", background=GREEN, foreground="#07170c", padding=(14, 11))
        style.map("Import.TButton", background=[("active", "#16a34a"), ("disabled", "#254131")])
        style.configure("TEntry", fieldbackground="#121418", foreground=TEXT, insertcolor=TEXT, bordercolor="#3b4049", padding=7)
        style.configure("TCombobox", fieldbackground="#121418", background="#121418", foreground=TEXT, arrowcolor=TEXT, bordercolor="#3b4049", padding=6)
        style.configure("TCheckbutton", background=PANEL, foreground=TEXT)
        style.map("TCheckbutton", background=[("active", PANEL)])
        style.configure("Horizontal.TProgressbar", background=BLUE, troughcolor="#30343b", borderwidth=0, thickness=7)

    def _build_ui(self) -> None:
        outer = ttk.Frame(self.root, padding=16)
        outer.pack(fill="both", expand=True)
        outer.columnconfigure(0, weight=0, minsize=320)
        outer.columnconfigure(1, weight=1)
        outer.rowconfigure(0, weight=1)

        sidebar = ttk.Frame(outer, style="Panel.TFrame", padding=18)
        sidebar.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        sidebar.columnconfigure(0, weight=1)
        viewer = ttk.Frame(outer, style="Panel.TFrame")
        viewer.grid(row=0, column=1, sticky="nsew")
        viewer.columnconfigure(0, weight=1)
        viewer.rowconfigure(1, weight=1)

        ttk.Label(sidebar, text="AI AUTO PATH", style="Title.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(sidebar, text="Desktop workflow · Local API · Photoshop", style="Muted.TLabel").grid(row=1, column=0, sticky="w", pady=(1, 14))

        engine_header = ttk.Frame(sidebar, style="Panel.TFrame")
        engine_header.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        engine_header.columnconfigure(0, weight=1)
        ttk.Label(engine_header, text="LOCAL ENGINE", style="Section.TLabel").grid(row=0, column=0, sticky="w")
        self.engine_badge = ttk.Label(engine_header, textvariable=self.engine_text, style="Badge.TLabel")
        self.engine_badge.grid(row=0, column=1, sticky="e")

        self._field(sidebar, 3, "Engine URL", self.service_url)
        self._field(sidebar, 4, "Token", self.token, show="•")
        exe_row = ttk.Frame(sidebar, style="Panel.TFrame")
        exe_row.grid(row=5, column=0, sticky="ew", pady=(2, 8))
        exe_row.columnconfigure(0, weight=1)
        ttk.Entry(exe_row, textvariable=self.engine_exe).grid(row=0, column=0, sticky="ew")
        ttk.Button(exe_row, text="…", width=3, command=self.browse_engine).grid(row=0, column=1, padx=(6, 0))
        engine_buttons = ttk.Frame(sidebar, style="Panel.TFrame")
        engine_buttons.grid(row=6, column=0, sticky="ew", pady=(0, 14))
        engine_buttons.columnconfigure((0, 1), weight=1)
        self.start_button = ttk.Button(engine_buttons, text="Khởi chạy EXE", command=self.start_engine)
        self.start_button.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.stop_button = ttk.Button(engine_buttons, text="Dừng", command=self.stop_engine)
        self.stop_button.grid(row=0, column=1, sticky="ew", padx=(4, 0))

        ttk.Separator(sidebar).grid(row=7, column=0, sticky="ew", pady=(0, 14))
        ttk.Label(sidebar, text="TẠO PATH", style="Section.TLabel").grid(row=8, column=0, sticky="w", pady=(0, 8))
        self.add_button = ttk.Button(sidebar, text="＋  Thêm ảnh", command=self.choose_image)
        self.add_button.grid(row=9, column=0, sticky="ew", pady=(0, 7))
        ttk.Label(sidebar, textvariable=self.file_text, style="Muted.TLabel", wraplength=282).grid(row=10, column=0, sticky="w", pady=(0, 10))

        options = ttk.Frame(sidebar, style="Panel.TFrame")
        options.grid(row=11, column=0, sticky="ew")
        options.columnconfigure((0, 1), weight=1)
        self._combo(options, 0, 0, "Chất lượng", self.accuracy, ("maximum", "balanced", "fast"))
        self._combo(options, 0, 1, "Mật độ anchor", self.density, ("normal", "sparse", "dense"))
        self._combo(options, 2, 0, "Path profile", self.profile, ("jp-client-exact", "compact"), span=2)
        ttk.Checkbutton(options, text="Giữ vùng rỗng (holes)", variable=self.keep_holes).grid(row=4, column=0, columnspan=2, sticky="w", pady=(3, 9))

        self.process_button = ttk.Button(sidebar, text="Tạo Vector Path", style="Primary.TButton", command=self.process_image, state="disabled")
        self.process_button.grid(row=12, column=0, sticky="ew", pady=(1, 9))
        self.import_button = ttk.Button(sidebar, text="Import ảnh + Path vào Photoshop", style="Import.TButton", command=self.import_photoshop, state="disabled")
        self.import_button.grid(row=13, column=0, sticky="ew")

        sidebar.rowconfigure(14, weight=1)
        footer = ttk.Frame(sidebar, style="Panel.TFrame")
        footer.grid(row=15, column=0, sticky="sew", pady=(16, 0))
        footer.columnconfigure(0, weight=1)
        ttk.Progressbar(footer, variable=self.progress_value, maximum=100).grid(row=0, column=0, sticky="ew")
        ttk.Label(footer, textvariable=self.status_text, style="Muted.TLabel", wraplength=282).grid(row=1, column=0, sticky="w", pady=(8, 0))

        viewer_top = ttk.Frame(viewer, style="Panel.TFrame", padding=(16, 13))
        viewer_top.grid(row=0, column=0, sticky="ew")
        viewer_top.columnconfigure(0, weight=1)
        ttk.Label(viewer_top, text="PATH PREVIEW", style="Section.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(viewer_top, textvariable=self.quality_text, style="Muted.TLabel").grid(row=0, column=1, sticky="e")

        self.canvas = tk.Canvas(viewer, bg="#0f1115", highlightthickness=0, cursor="arrow")
        self.canvas.grid(row=1, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", lambda _event: self._render_preview())
        self._draw_empty_state()

    def _field(self, parent: ttk.Frame, row: int, label: str, variable: tk.StringVar, show: str | None = None) -> None:
        box = ttk.Frame(parent, style="Panel.TFrame")
        box.grid(row=row, column=0, sticky="ew", pady=(0, 8))
        box.columnconfigure(0, weight=1)
        ttk.Label(box, text=label, style="Muted.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 3))
        ttk.Entry(box, textvariable=variable, show=show or "").grid(row=1, column=0, sticky="ew")

    def _combo(self, parent: ttk.Frame, row: int, column: int, label: str, variable: tk.StringVar, values: tuple[str, ...], span: int = 1) -> None:
        box = ttk.Frame(parent, style="Panel.TFrame")
        box.grid(row=row, column=column, columnspan=span, sticky="ew", padx=(0, 5) if span == 1 and column == 0 else (5, 0) if span == 1 else 0, pady=(0, 8))
        box.columnconfigure(0, weight=1)
        ttk.Label(box, text=label, style="Muted.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 3))
        ttk.Combobox(box, textvariable=variable, values=values, state="readonly").grid(row=1, column=0, sticky="ew")

    def browse_engine(self) -> None:
        value = filedialog.askopenfilename(title="Chọn AI Engine EXE", filetypes=[("Executable", "*.exe"), ("All files", "*.*")])
        if value:
            self.engine_exe.set(value)
            self._save_settings()

    def choose_image(self) -> None:
        value = filedialog.askopenfilename(title="Chọn ảnh cần tạo path", filetypes=SUPPORTED_IMAGES)
        if not value:
            return
        encoded = np.fromfile(value, dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if image is None:
            messagebox.showerror(APP_NAME, "Không thể đọc định dạng ảnh này.")
            return
        self.source_path = Path(value).resolve()
        self.source_bgr = image
        self.preview_bgr = image
        self.result = None
        self.job_id = None
        height, width = image.shape[:2]
        self.file_text.set(f"{self.source_path.name}  ·  {width} × {height} px")
        self.quality_text.set("Path chưa được tạo")
        self.status_text.set("Ảnh đã sẵn sàng. Nhấn Tạo Vector Path.")
        self.progress_value.set(0)
        self.process_button.configure(state="normal")
        self.import_button.configure(state="disabled")
        self._render_preview()

    def _draw_empty_state(self) -> None:
        self.canvas.delete("all")
        width = max(500, self.canvas.winfo_width())
        height = max(400, self.canvas.winfo_height())
        self.canvas.create_text(width / 2, height / 2 - 12, text="THÊM ẢNH ĐỂ XEM PATH", fill="#6f7782", font=("Segoe UI Semibold", 15))
        self.canvas.create_text(width / 2, height / 2 + 18, text="PNG · JPG · TIFF · WEBP", fill="#464c55", font=("Segoe UI", 9))

    def _render_preview(self) -> None:
        if self.preview_bgr is None:
            self._draw_empty_state()
            return
        canvas_w = max(100, self.canvas.winfo_width())
        canvas_h = max(100, self.canvas.winfo_height())
        height, width = self.preview_bgr.shape[:2]
        scale = min((canvas_w - 36) / width, (canvas_h - 36) / height, 1.0)
        show_w = max(1, int(round(width * scale)))
        show_h = max(1, int(round(height * scale)))
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_NEAREST
        shown = cv2.resize(self.preview_bgr, (show_w, show_h), interpolation=interpolation)
        ok, png = cv2.imencode(".png", shown)
        if not ok:
            return
        self.preview_photo = tk.PhotoImage(data=base64.b64encode(png.tobytes()).decode("ascii"))
        left = (canvas_w - show_w) / 2
        top = (canvas_h - show_h) / 2
        self.preview_scale = scale
        self.preview_offset = (left, top)
        self.canvas.delete("all")
        self.canvas.create_rectangle(left - 1, top - 1, left + show_w + 1, top + show_h + 1, outline="#3b4049")
        self.canvas.create_image(left, top, image=self.preview_photo, anchor="nw")
        if self.result:
            self._draw_paths(self.result)

    def _draw_paths(self, result: dict) -> None:
        left, top = self.preview_offset
        scale = self.preview_scale
        for path in result.get("paths", []):
            points = path.get("points", [])
            if len(points) < 2:
                continue
            sampled: list[float] = []
            for index, current in enumerate(points):
                following = points[(index + 1) % len(points)]
                p0 = current["anchor"]
                p1 = current["right"]
                p2 = following["left"]
                p3 = following["anchor"]
                for step in range(13):
                    t = step / 12
                    u = 1 - t
                    x = u**3 * p0[0] + 3 * u**2 * t * p1[0] + 3 * u * t**2 * p2[0] + t**3 * p3[0]
                    y = u**3 * p0[1] + 3 * u**2 * t * p1[1] + 3 * u * t**2 * p2[1] + t**3 * p3[1]
                    sampled.extend((left + x * scale, top + y * scale))
            color = "#ff4d67" if path.get("operation") == "subtract" else "#4ade80"
            if len(sampled) >= 4:
                self.canvas.create_line(*sampled, fill="#07130b", width=4, smooth=False)
                self.canvas.create_line(*sampled, fill=color, width=2, smooth=False)
            for point in points:
                x, y = point["anchor"]
                size = 2 if len(points) > 180 else 3
                cx, cy = left + x * scale, top + y * scale
                self.canvas.create_oval(cx - size, cy - size, cx + size, cy + size, fill="#ffffff", outline="#111827")

    def _validate_loopback(self) -> tuple[str, int]:
        value = self.service_url.get().strip().rstrip("/")
        parsed = urlparse(value)
        if parsed.scheme != "http" or parsed.hostname != "127.0.0.1" or parsed.path not in ("", "/"):
            raise ApiError("Engine URL phải là HTTP loopback 127.0.0.1.")
        return value, parsed.port or 80

    def _api(
        self,
        method: str,
        path: str,
        body: dict | None = None,
        authenticated: bool = True,
        timeout: float = 60,
        *,
        base_url: str | None = None,
        auth_token: str | None = None,
    ) -> dict:
        base = base_url or self._validate_loopback()[0]
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        if authenticated:
            token = auth_token if auth_token is not None else self.token.get().strip()
            if not token:
                raise ApiError("Token không được để trống.")
            headers["X-Auto-Path-Token"] = token
        request = Request(base + path, data=data, headers=headers, method=method)
        try:
            with urlopen(request, timeout=timeout) as response:
                raw = response.read()
                return json.loads(raw.decode("utf-8")) if raw else {}
        except HTTPError as error:
            raw = error.read().decode("utf-8", errors="replace")
            try:
                detail = json.loads(raw).get("detail", raw)
            except ValueError:
                detail = raw
            raise ApiError(f"Engine HTTP {error.code}: {detail}") from error
        except (URLError, TimeoutError, OSError) as error:
            raise ApiError(f"Không kết nối được AI Engine: {error}") from error

    def _background(self, task, success=None, failure=None) -> None:
        def runner() -> None:
            try:
                value = task()
                if success:
                    self.root.after(0, lambda: success(value))
            except Exception as error:
                callback = failure or self._show_error
                self.root.after(0, lambda captured=error: callback(captured))
        threading.Thread(target=runner, daemon=True).start()

    def check_engine(self) -> None:
        def success(health: dict) -> None:
            self.engine_text.set("ENGINE ONLINE")
            self.engine_badge.configure(foreground=GREEN)
            self.start_button.configure(state="normal")
            self.status_text.set(f"Engine sẵn sàng · {health.get('model', 'unknown')}")
        def failure(_error: Exception) -> None:
            if self.engine_process and self.engine_process.poll() is None:
                self.engine_text.set("ENGINE STARTING")
                self.engine_badge.configure(foreground="#fbbf24")
                self.start_button.configure(state="disabled")
                self.root.after(750, self.check_engine)
            else:
                exit_code = self.engine_process.poll() if self.engine_process else None
                self.engine_text.set("ENGINE OFFLINE")
                self.engine_badge.configure(foreground=MUTED)
                self.start_button.configure(state="normal")
                if exit_code is not None:
                    self.status_text.set(f"Engine đã dừng với mã {exit_code}. Hãy kiểm tra cấu hình hoặc EXE.")
        try:
            base_url = self._validate_loopback()[0]
        except Exception as error:
            failure(error)
            return
        self._background(
            lambda: self._api("GET", "/v1/health", authenticated=False, timeout=2, base_url=base_url),
            success,
            failure,
        )

    def start_engine(self) -> None:
        try:
            base_url, port = self._validate_loopback()
            executable = Path(self.engine_exe.get().strip()).expanduser().resolve()
            if not executable.is_file():
                raise FileNotFoundError(f"Không tìm thấy engine EXE:\n{executable}")
            if self.engine_process and self.engine_process.poll() is None:
                self.status_text.set("Đang chờ Engine EXE sẵn sàng…")
                self.root.after(100, self.check_engine)
                return
            self._save_settings()
            self.engine_stop_requested = False
            self.engine_process = self._spawn_engine(executable, port, self.token.get().strip())
            self.engine_text.set("ENGINE STARTING")
            self.engine_badge.configure(foreground="#fbbf24")
            self.start_button.configure(state="disabled")
            self.status_text.set("Đang khởi động Engine EXE; lần đầu có thể mất vài giây…")

            def ready(health: dict) -> None:
                self.engine_text.set("ENGINE ONLINE")
                self.engine_badge.configure(foreground=GREEN)
                self.start_button.configure(state="normal")
                self.status_text.set(f"Engine sẵn sàng · {health.get('model', 'unknown')}")

            def failed(error: Exception) -> None:
                self.engine_text.set("ENGINE OFFLINE")
                self.engine_badge.configure(foreground=RED)
                self.start_button.configure(state="normal")
                if not self.engine_stop_requested:
                    self._show_error(error)

            process = self.engine_process
            self._background(lambda: self._wait_for_engine(base_url, process), ready, failed)
        except Exception as error:
            self._show_error(error)

    @staticmethod
    def _spawn_engine(executable: Path, port: int, token: str) -> subprocess.Popen:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        return subprocess.Popen(
            [str(executable), "--port", str(port), "--token", token],
            cwd=str(executable.parent),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=flags,
        )

    def _wait_for_engine(self, base_url: str, process: subprocess.Popen | None, timeout: float = 45) -> dict:
        deadline = time.monotonic() + timeout
        last_error: Exception | None = None
        while time.monotonic() < deadline:
            if process is not None and process.poll() is not None:
                raise ApiError(
                    f"Engine EXE tự dừng với mã {process.returncode}. "
                    "Hãy kiểm tra model/checkpoint hoặc chạy EXE bằng PowerShell để xem log."
                )
            try:
                return self._api(
                    "GET",
                    "/v1/health",
                    authenticated=False,
                    timeout=2,
                    base_url=base_url,
                )
            except ApiError as error:
                last_error = error
                time.sleep(0.35)
        raise ApiError(f"Engine không sẵn sàng sau {int(timeout)} giây: {last_error or 'không có phản hồi'}")

    def stop_engine(self) -> None:
        self.engine_stop_requested = True
        if self.engine_process and self.engine_process.poll() is None:
            self._terminate_engine(self.engine_process)
            self.status_text.set("Đã dừng tiến trình Engine do ứng dụng khởi chạy.")
        self.engine_process = None
        self.start_button.configure(state="normal")
        self.root.after(300, self.check_engine)

    @staticmethod
    def _terminate_engine(process: subprocess.Popen) -> None:
        if process.poll() is not None:
            return
        if os.name == "nt":
            subprocess.run(
                ["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                check=False,
            )
        else:
            process.terminate()

    def process_image(self) -> None:
        if self.processing or self.source_path is None or self.source_bgr is None:
            return
        try:
            base_url, engine_port = self._validate_loopback()
            auth_token = self.token.get().strip()
            if not auth_token:
                raise ApiError("Token không được để trống.")
            engine_executable = Path(self.engine_exe.get().strip()).expanduser().resolve()
        except Exception as error:
            self._show_error(error)
            return
        self.processing = True
        self.engine_stop_requested = False
        self.result = None
        self.job_id = None
        self.process_button.configure(state="disabled")
        self.add_button.configure(state="disabled")
        self.import_button.configure(state="disabled")
        self.progress_value.set(2)
        self.status_text.set("Đang gửi ảnh tới local API…")
        self._save_settings()
        source_path = self.source_path
        image = self.source_bgr
        vector_options = {
            "offsetPx": self.offset.get(),
            "anchorDensity": self.density.get(),
            "accuracy": self.accuracy.get(),
            "keepHoles": self.keep_holes.get(),
            "minComponentArea": 1 if self.profile.get() == "jp-client-exact" else 48,
            "pathProfile": self.profile.get(),
        }
        requested_accuracy = self.accuracy.get()

        def api(method: str, path: str, body: dict | None = None, timeout: float = 60) -> dict:
            return self._api(
                method,
                path,
                body,
                timeout=timeout,
                base_url=base_url,
                auth_token=auth_token,
            )

        def update(message: str, progress: float) -> None:
            self.root.after(0, lambda: (self.status_text.set(message), self.progress_value.set(progress)))

        def poll(job_id: str, desired: str, base_progress: float, weight: float) -> dict:
            deadline = time.monotonic() + 300
            while time.monotonic() < deadline:
                job = api("GET", f"/v1/jobs/{job_id}")
                update(job.get("message", job.get("status", "Đang xử lý…")), base_progress + float(job.get("progress", 0)) * weight)
                if job.get("status") == "failed":
                    raise ApiError(job.get("error") or "AI Engine xử lý thất bại.")
                if job.get("status") == desired:
                    return job
                time.sleep(0.4)
            raise ApiError("AI Engine quá thời gian xử lý 5 phút.")

        def task() -> dict:
            update("Đang kiểm tra AI Engine…", 2)
            try:
                health = self._api("GET", "/v1/health", authenticated=False, timeout=2, base_url=base_url)
            except ApiError:
                process = self.engine_process
                if process is None or process.poll() is not None:
                    if not engine_executable.is_file():
                        raise ApiError(
                            "Engine đang offline và không tìm thấy Engine EXE tại:\n"
                            f"{engine_executable}"
                        )
                    update("Engine đang offline — tự khởi chạy EXE…", 2)
                    process = self._spawn_engine(engine_executable, engine_port, auth_token)
                    self.engine_process = process
                update("Đang chờ Engine khởi động…", 3)
                health = self._wait_for_engine(base_url, process)
                self.root.after(0, lambda: (
                    self.engine_text.set("ENGINE ONLINE"),
                    self.engine_badge.configure(foreground=GREEN),
                    self.start_button.configure(state="normal"),
                    self.status_text.set(f"Engine sẵn sàng · {health.get('model', 'unknown')}")
                ))
            maximum_edge = {"fast": 1280, "balanced": 2048, "maximum": 4096}[requested_accuracy]
            if str(health.get("model", "")).startswith("opencv-"):
                # GrabCut scales poorly above ~2 MP and can otherwise keep an
                # 18 MP desktop upload busy for many minutes. The result is
                # mapped back to original document coordinates by the engine.
                maximum_edge = min(maximum_edge, 1280)
            update(f"Đang chuẩn bị ảnh phân tích tối đa {maximum_edge} px…", 4)
            analysis_image = image
            height, width = image.shape[:2]
            if max(width, height) > maximum_edge:
                scale = maximum_edge / max(width, height)
                analysis_image = cv2.resize(
                    image,
                    (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
                    interpolation=cv2.INTER_AREA,
                )
            effective_vector_options = dict(vector_options)
            document_scale = max(
                width / analysis_image.shape[1],
                height / analysis_image.shape[0],
            )
            if effective_vector_options["pathProfile"] == "jp-client-exact" and document_scale > 1.15:
                effective_vector_options["pathProfile"] = "compact"
                effective_vector_options["minComponentArea"] = 48
                self.root.after(0, lambda: self.profile.set("compact"))
                update(
                    f"Ảnh được giảm {document_scale:.2f}× — dùng Compact Path để bảo toàn tính hợp lệ…",
                    4,
                )
            encoded_ok, encoded_image = cv2.imencode(".jpg", analysis_image, [cv2.IMWRITE_JPEG_QUALITY, 94])
            if not encoded_ok:
                raise ApiError("Không thể tạo ảnh phân tích để gửi tới Engine.")
            update(
                f"Đang gửi ảnh phân tích {analysis_image.shape[1]} × {analysis_image.shape[0]} px…",
                5,
            )
            job = api("POST", "/v1/jobs/file", {
                "imageBase64": base64.b64encode(encoded_image.tobytes()).decode("ascii"),
                "originalWidth": width,
                "originalHeight": height,
                "analysisMaxEdge": maximum_edge,
                "mode": "auto",
                "points": [],
                "preset": "maximum",
            }, timeout=120)
            self.job_id = job["id"]
            poll(job["id"], "ready", 5, 45)
            update("Đang chuyển mask thành Bezier Path…", 52)
            api("POST", f"/v1/jobs/{job['id']}/vectorize", effective_vector_options)
            poll(job["id"], "completed", 52, 46)
            return api("GET", f"/v1/jobs/{job['id']}/result")

        self._background(task, self._processing_done, self._processing_failed)

    def _processing_done(self, result: dict) -> None:
        self.processing = False
        self.result = result
        quality = result.get("quality", {})
        self.quality_text.set(
            f"Quality {quality.get('qualityScore', '—')}  ·  {quality.get('anchorCount', 0)} anchors  ·  P95 {quality.get('boundaryErrorP95', '—')} px"
        )
        self.status_text.set("Vector Path hoàn tất. Có thể import vào Photoshop.")
        self.progress_value.set(100)
        self.process_button.configure(state="normal")
        self.add_button.configure(state="normal")
        self.import_button.configure(state="normal")
        self._render_preview()

    def _processing_failed(self, error: Exception) -> None:
        self.processing = False
        self.process_button.configure(state="normal" if self.source_path else "disabled")
        self.add_button.configure(state="normal")
        self.import_button.configure(state="disabled")
        self.progress_value.set(0)
        self._show_error(error)

    def import_photoshop(self) -> None:
        if not self.result or not self.job_id or not self.source_path:
            return
        self.import_button.configure(state="disabled")
        self.status_text.set("Đang mở ảnh và ghi Path vào Photoshop…")
        try:
            base_url = self._validate_loopback()[0]
            auth_token = self.token.get().strip()
        except Exception as error:
            self.import_button.configure(state="normal")
            self._show_error(error)
            return

        def task() -> dict:
            return self._api(
                "POST",
                f"/v1/jobs/{self.job_id}/apply-photoshop",
                {"imagePath": str(self.source_path)},
                timeout=60,
                base_url=base_url,
                auth_token=auth_token,
            )

        def success(value: dict) -> None:
            self.import_button.configure(state="normal")
            self.status_text.set(f"Đã import ‘{value.get('pathName', 'AI Auto Path')}’ vào Photoshop.")
            messagebox.showinfo(APP_NAME, "Ảnh đã được mở trong Photoshop và native Path đã được tạo thành công.")

        def failure(error: Exception) -> None:
            self.import_button.configure(state="normal")
            self._show_error(error)

        self._background(task, success, failure)

    def _show_error(self, error: Exception) -> None:
        message = str(error)
        self.status_text.set(f"Lỗi: {message}")
        messagebox.showerror(APP_NAME, message)

    def _on_close(self) -> None:
        try:
            self._save_settings()
        except OSError:
            pass
        if self.engine_process and self.engine_process.poll() is None:
            self._terminate_engine(self.engine_process)
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    AutoPathDesktop(root)
    root.mainloop()


if __name__ == "__main__":
    main()
