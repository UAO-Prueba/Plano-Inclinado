import cv2
import os
import csv
import json
import subprocess
import threading
import datetime
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk, ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ─────────────────────────────────────────────
#  FACTOR DE AJUSTE INTERNO (L y H)
#  Las medidas ingresadas se multiplican por este
#  factor internamente para los cálculos, pero
#  se muestran en pantalla y gráficas con valores originales.
# ─────────────────────────────────────────────
SCALE_FACTOR = 2.3


# ─────────────────────────────────────────────
#  GIT
# ─────────────────────────────────────────────
def _find_git() -> str:
    import shutil
    g = shutil.which("git")
    if g: return g
    for c in [
        r"C:\Program Files\Git\cmd\git.exe",
        r"C:\Program Files\Git\bin\git.exe",
        r"C:\Program Files (x86)\Git\bin\git.exe",
    ]:
        if os.path.isfile(c): return c
    return "git"

def git_auto_commit(exp_dir: str, message: str):
    log = []
    try:
        git = _find_git()
        root = os.path.dirname(os.path.abspath(__file__))
        log.append(f"git exe  : {git}")
        log.append(f"repo root: {root}")

        def run(args):
            full = [git] + args
            log.append("$ " + " ".join(full))
            r = subprocess.run(full, cwd=root, capture_output=True,
                               text=True, encoding="utf-8", errors="replace")
            if r.stdout.strip(): log.append("  out: " + r.stdout.strip())
            if r.stderr.strip(): log.append("  err: " + r.stderr.strip())
            log.append(f"  code: {r.returncode}")
            return r

        run(["init"])
        run(["config", "user.email", "plano-inclinado@lab"])
        run(["config", "user.name",  "Plano Inclinado"])

        gi = os.path.join(root, ".gitignore")
        if not os.path.exists(gi):
            open(gi, "w").write("__pycache__/\n*.pyc\n")
            run(["add", ".gitignore"])

        run(["add", "-A"])
        sr = run(["status", "--short"])
        if sr.stdout.strip():
            for l in sr.stdout.strip().splitlines():
                log.append(f"  stage: {l}")

        cr = run(["commit", "-m", message])
        out = (cr.stdout + cr.stderr).lower()
        if cr.returncode != 0 and "nothing to commit" not in out:
            log.append("COMMIT FALLÓ"); return False, "\n".join(log)
        log.append("COMMIT OK")

        rr = run(["remote", "-v"])
        if not rr.stdout.strip():
            log.append("Sin remote — push omitido"); return True, "\n".join(log)

        br = run(["rev-parse", "--abbrev-ref", "HEAD"])
        branch = br.stdout.strip() or "main"
        pr = run(["push", "origin", branch])
        if pr.returncode == 0:
            log.append("PUSH OK")
        else:
            run(["push", "--set-upstream", "origin", branch])
        return True, "\n".join(log)
    except FileNotFoundError:
        log.append("Git no encontrado"); return False, "\n".join(log)
    except Exception as e:
        log.append(str(e)); return False, "\n".join(log)


# ─────────────────────────────────────────────
#  CARPETA EXPERIMENTO ÚNICA
# ─────────────────────────────────────────────
def next_experiment_folder(base: str) -> str:
    os.makedirs(base, exist_ok=True)
    nums = []
    for d in os.listdir(base):
        if d.startswith("experimento_"):
            try: nums.append(int(d.split("_")[1]))
            except: pass
    n = max(nums) + 1 if nums else 1
    return os.path.join(base, f"experimento_{n:03d}")


# ─────────────────────────────────────────────
#  GRÁFICA DE ANÁLISIS
#  Usa valores ORIGINALES (sin factor) para mostrar en gráficas
# ─────────────────────────────────────────────
def generate_analysis_image(result: dict, out_path: str):
    t      = np.array(result["t"])
    s      = np.array(result["s"])
    coef   = result["coef"]
    a      = result["a_plano"]
    g_exp  = result["g_exp"]
    # Mostrar ángulo y medidas originales (sin factor)
    theta  = result["theta_deg"]
    L_orig = result["L_original"]
    h_orig = result["h_original"]

    v_num = np.gradient(s, t)
    v_fit = 2 * coef[0] * t + coef[1]
    t_fit = np.linspace(t[0], t[-1], 300)
    s_fit = np.polyval(coef, t_fit)

    fig, axes = plt.subplots(2, 1, figsize=(10, 9), sharex=True)
    fig.patch.set_facecolor("#0d0d0d")
    for ax in axes:
        ax.set_facecolor("#1a1a2e")
        for sp in ax.spines.values(): sp.set_color("#333366")
        ax.tick_params(colors="#aaaacc", labelsize=8)
        ax.yaxis.label.set_color("#aaaacc")
        ax.xaxis.label.set_color("#aaaacc")
        ax.title.set_color("#e0e0ff")

    axes[0].plot(t, s, 'o', ms=4, color="#66ccff", alpha=0.8, label="Datos experimentales")
    axes[0].plot(t_fit, s_fit, '-', lw=2, color="#00ffcc",
                 label=f"Ajuste: {coef[0]:.4f}t² + {coef[1]:.4f}t + {coef[2]:.4f}")
    axes[0].set_ylabel("Desplazamiento (m)")
    axes[0].set_title(
        f"Posición sobre el plano  |  θ={theta:.1f}°  |  "
        f"L={L_orig:.4f}m  |  h={h_orig:.4f}m  |  "
        f"a={a:.4f} m/s²  |  g={g_exp:.4f} m/s²"
    )
    axes[0].legend(facecolor="#1a1a2e", edgecolor="#444488", labelcolor="#ccccff", fontsize=8)
    axes[0].grid(True, alpha=0.2)

    axes[1].plot(t, v_num, 'o', ms=4, color="#ff9966", alpha=0.8, label="Velocidad experimental")
    axes[1].plot(t, v_fit, '-', lw=2, color="#ffdd00",
                 label=f"Velocidad ajuste  (slope={2*coef[0]:.4f} m/s²)")
    axes[1].set_xlabel("Tiempo (s)")
    axes[1].set_ylabel("Velocidad (m/s)")
    axes[1].set_title("Velocidad sobre el plano")
    axes[1].legend(facecolor="#1a1a2e", edgecolor="#444488", labelcolor="#ccccff", fontsize=8)
    axes[1].grid(True, alpha=0.2)

    fig.suptitle(
        f"Plano Inclinado  —  {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}",
        color="#ffffff", fontsize=13, fontweight="bold", y=0.99
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


# ─────────────────────────────────────────────
#  IMAGEN DE EVIDENCIA (sin screenshot)
#  Muestra medidas ORIGINALES (sin factor)
# ─────────────────────────────────────────────
def save_evidence_image(frame_bgr: np.ndarray, result: dict,
                        exp_name: str, out_path: str):
    TARGET_H = 900
    fh, fw = frame_bgr.shape[:2]
    scale = TARGET_H / fh
    fw2 = int(fw * scale)
    frame_rs = cv2.resize(frame_bgr, (fw2, TARGET_H))
    frame_rgb = cv2.cvtColor(frame_rs, cv2.COLOR_BGR2RGB)
    frame_pil = Image.fromarray(frame_rgb)

    PANEL_W = 440
    BG = (13, 13, 35); ACC = (0, 255, 180); YEL = (255, 220, 0)
    RED = (255, 80, 100); SUB = (130, 130, 160); WHT = (210, 210, 255)
    BLU = (100, 170, 255); PUR = (190, 120, 255)

    g_col = ACC if result.get("error_pct", 99) < 5 else RED

    panel = Image.new("RGB", (PANEL_W, TARGET_H), BG)
    draw  = ImageDraw.Draw(panel)

    try:
        from PIL import ImageFont
        try:
            fb  = ImageFont.truetype("cour.ttf", 50)
            fm  = ImageFont.truetype("cour.ttf", 26)
            fs  = ImageFont.truetype("cour.ttf", 20)
            ft  = ImageFont.truetype("cour.ttf", 16)
            ftt = ImageFont.truetype("cour.ttf", 30)
        except:
            fb = fm = fs = ft = ftt = ImageFont.load_default()
    except:
        fb = fm = fs = ft = ftt = None

    def t(text, y, col, fnt, x=18):
        draw.text((x, y), str(text), fill=col, font=fnt)
    def sep(y):
        draw.line([(8, y), (PANEL_W-8, y)], fill=(50, 50, 100), width=1)

    y = 18
    t("PLANO INCLINADO",         y, ACC, ftt);  y += 40
    t("Analizador de gravedad",  y, SUB, ft);   y += 26
    sep(y); y += 14

    t("ARCHIVO",                 y, SUB, ft);   y += 18
    t(result.get("video","")[:30], y, WHT, fs); y += 30
    sep(y); y += 14

    t("FRAMES",                  y, SUB, ft);   y += 18
    t(f"Inicio: {result.get('frame_inicio','—')}   Fin: {result.get('frame_fin','—')}",
                                 y, BLU, fs);   y += 30
    sep(y); y += 14

    t("ANGULO DEL PLANO",        y, SUB, ft);   y += 18
    t(f"{result.get('theta_deg',0):.2f} deg",
                                 y, WHT, fm);   y += 36
    # Mostrar medidas ORIGINALES (sin factor de ajuste)
    t("HIPOTENUSA (L)",          y, SUB, ft);   y += 18
    t(f"{result.get('L_original', result.get('L',0)):.4f} m",
                                 y, WHT, fm);   y += 36
    t("ALTURA PLANO (h)",        y, SUB, ft);   y += 18
    t(f"{result.get('h_original', result.get('h_plano',0)):.4f} m",
                                 y, WHT, fm);   y += 36
    sep(y); y += 14

    t("ACELERACION EN PLANO",    y, SUB, ft);   y += 18
    t(f"{result.get('a_plano',0):.5f} m/s2",
                                 y, YEL, fm);   y += 36
    sep(y); y += 14

    t("g  (m/s2)",               y, ACC, ft);   y += 18
    t(f"{result.get('g_exp',0):.5f}",
                                 y, g_col, fb); y += 58
    t("ERROR vs 9.81",           y, SUB, ft);   y += 18
    t(f"{result.get('error_pct',0):.3f} %",
                                 y, g_col, fm); y += 36
    sep(y); y += 14

    t("PUNTOS TRACKING",         y, SUB, ft);   y += 18
    t(str(result.get("n_puntos", "—")),
                                 y, PUR, fm);   y += 34
    t("EXPERIMENTO",             y, SUB, ft);   y += 18
    t(exp_name,                  y, ACC, fs);   y += 28
    t("FECHA",                   y, SUB, ft);   y += 18
    ts = result.get("timestamp","")[:19].replace("T","  ")
    t(ts,                        y, SUB, ft);

    draw.line([(0,0),(0,TARGET_H)], fill=(0,200,150), width=3)

    total_w = fw2 + PANEL_W
    out = Image.new("RGB", (total_w, TARGET_H), BG)
    out.paste(frame_pil, (0, 0))
    out.paste(panel, (fw2, 0))
    out.save(out_path, quality=95)


# ─────────────────────────────────────────────
#  APP PRINCIPAL
# ─────────────────────────────────────────────
class PlanoApp(tk.Tk):

    BG     = "#0d0d0d"
    PANEL  = "#121228"
    CARD   = "#1a1a2e"
    ACCENT = "#00ffcc"
    ACC2   = "#7b61ff"
    TEXT   = "#e0e0ff"
    SUB    = "#888899"
    RED    = "#ff4466"
    YELLOW = "#ffdd00"
    BLUE   = "#66aaff"
    PURP   = "#cc88ff"

    # ── Pasos del flujo ──
    STEPS = ["video", "frames", "roi", "calibracion", "tracking", "resultados"]

    def __init__(self):
        super().__init__()
        self.title("📐  Analizador Plano Inclinado")
        self.configure(bg=self.BG)
        self.geometry("1300x860")
        self.state("zoomed")

        # Estado
        self.cap            = None
        self.video_path     = ""
        self.total_frames   = 0
        self.fps            = 30.0
        self.current_frame  = 0
        self.frame_inicio   = None
        self.frame_fin      = None
        self._video_rotation = 0
        self._slider_updating = False

        # ROI / color
        self.roi            = None
        self.hsv_lower      = None
        self.hsv_upper      = None
        self.roi_selecting  = False
        self.roi_start      = None
        self.roi_rect       = None

        # Calibración
        self.puntos_cal     = []   # 2 puntos en px
        self.cal_mode       = False
        self.L_real         = 0.0  # valor original ingresado por usuario
        self.h_plano        = 0.0  # valor original ingresado por usuario
        self.L_calc         = 0.0  # valor con factor aplicado (usado en cálculos)
        self.h_calc         = 0.0  # valor con factor aplicado (usado en cálculos)
        self.escala         = 0.0
        self.u_plano        = None
        self.theta          = 0.0

        # Resultados
        self.datos             = []   # lista (t, s)
        self.result            = {}
        self._tracking_running = False
        self._track_trail      = []

        # Experimento
        self.base_results   = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultados")
        self.exp_dir        = None
        self.experiments    = []

        self.step           = "video"

        self._build_ui()
        self._new_experiment()

    # ══════════════════════════════════════════
    #  UI
    # ══════════════════════════════════════════
    def _build_ui(self):
        self.columnconfigure(0, weight=0)
        self.columnconfigure(1, weight=1)
        self.columnconfigure(2, weight=0)
        self.rowconfigure(0, weight=1)
        self._build_sidebar()
        self._build_canvas_area()
        self._build_right_panel()

    # ── Sidebar con scroll ────────────────────
    def _build_sidebar(self):
        # Contenedor externo fijo
        sb_outer = tk.Frame(self, bg=self.PANEL, width=280)
        sb_outer.grid(row=0, column=0, sticky="ns")
        sb_outer.grid_propagate(False)
        sb_outer.columnconfigure(0, weight=1)
        sb_outer.rowconfigure(0, weight=1)

        # Canvas + scrollbar para hacer scroll en la sidebar
        sb_canvas = tk.Canvas(sb_outer, bg=self.PANEL, highlightthickness=0, width=280)
        sb_canvas.grid(row=0, column=0, sticky="nsew")

        sb_scroll = ttk.Scrollbar(sb_outer, orient="vertical", command=sb_canvas.yview)
        sb_scroll.grid(row=0, column=1, sticky="ns")
        sb_canvas.configure(yscrollcommand=sb_scroll.set)

        # Frame interior que contiene todo el contenido
        sb = tk.Frame(sb_canvas, bg=self.PANEL)
        sb_win = sb_canvas.create_window((0, 0), window=sb, anchor="nw")

        def _on_sb_configure(e):
            sb_canvas.configure(scrollregion=sb_canvas.bbox("all"))
        def _on_canvas_resize(e):
            sb_canvas.itemconfig(sb_win, width=e.width)

        sb.bind("<Configure>", _on_sb_configure)
        sb_canvas.bind("<Configure>", _on_canvas_resize)

        # Scroll con rueda del mouse
        def _on_mousewheel(e):
            sb_canvas.yview_scroll(int(-1*(e.delta/120)), "units")
        sb_canvas.bind_all("<MouseWheel>", _on_mousewheel)

        # ── Contenido de la sidebar ──
        sb.columnconfigure(0, weight=1)

        tk.Label(sb, text="📐", font=("Courier New", 28),
                 bg=self.PANEL, fg=self.ACCENT).grid(row=0, column=0, pady=(18,0))
        tk.Label(sb, text="PLANO INCLINADO", font=("Courier New", 10, "bold"),
                 bg=self.PANEL, fg=self.TEXT).grid(row=1, column=0)
        tk.Label(sb, text="Analizador de gravedad", font=("Courier New", 7),
                 bg=self.PANEL, fg=self.SUB).grid(row=2, column=0, pady=(0,10))

        ttk.Separator(sb, orient="horizontal").grid(row=3, column=0, sticky="ew", padx=14)

        # Experimento
        tk.Label(sb, text="EXPERIMENTO ACTIVO", font=("Courier New", 6, "bold"),
                 bg=self.PANEL, fg=self.SUB).grid(row=4, column=0, sticky="w", padx=16, pady=(10,1))
        self.lbl_exp = tk.Label(sb, text="—", font=("Courier New", 9, "bold"),
                                bg=self.PANEL, fg=self.ACCENT, wraplength=250, anchor="w")
        self.lbl_exp.grid(row=5, column=0, sticky="ew", padx=16, pady=(0,4))
        self._sbtn(sb, 6, "＋  Nuevo Experimento", self._new_experiment, self.CARD, self.TEXT)

        ttk.Separator(sb, orient="horizontal").grid(row=7, column=0, sticky="ew", padx=14, pady=6)

        # Paso indicador
        tk.Label(sb, text="FLUJO DE TRABAJO", font=("Courier New", 6, "bold"),
                 bg=self.PANEL, fg=self.SUB).grid(row=8, column=0, sticky="w", padx=16, pady=(4,4))

        self.step_labels = {}
        step_names = {
            "video":       "1. Cargar Video",
            "frames":      "2. Marcar Frames",
            "roi":         "3. Seleccionar ROI",
            "calibracion": "4. Calibrar Plano",
            "tracking":    "5. Tracking",
            "resultados":  "6. Resultados",
        }
        for i, (k, name) in enumerate(step_names.items()):
            lbl = tk.Label(sb, text=f"  {name}", font=("Courier New", 8),
                           bg=self.PANEL, fg=self.SUB, anchor="w")
            lbl.grid(row=9+i, column=0, sticky="ew", padx=14, pady=1)
            self.step_labels[k] = lbl

        ttk.Separator(sb, orient="horizontal").grid(row=15, column=0, sticky="ew", padx=14, pady=6)

        # Acciones principales
        tk.Label(sb, text="VIDEO", font=("Courier New", 6, "bold"),
                 bg=self.PANEL, fg=self.SUB).grid(row=16, column=0, sticky="w", padx=16, pady=(2,1))
        self._sbtn(sb, 17, "📂  Cargar Video", self._load_video, self.CARD, self.TEXT)
        self.lbl_video = tk.Label(sb, text="Sin video", font=("Courier New", 7),
                                  bg=self.PANEL, fg=self.SUB, wraplength=250, anchor="w")
        self.lbl_video.grid(row=18, column=0, sticky="ew", padx=16)

        ttk.Separator(sb, orient="horizontal").grid(row=19, column=0, sticky="ew", padx=14, pady=5)

        # Nav frames
        tk.Label(sb, text="NAVEGACIÓN", font=("Courier New", 6, "bold"),
                 bg=self.PANEL, fg=self.SUB).grid(row=20, column=0, sticky="w", padx=16, pady=(2,2))
        nf = tk.Frame(sb, bg=self.PANEL)
        nf.grid(row=21, column=0, sticky="ew", padx=14)
        nf.columnconfigure((0,1,2), weight=1)
        for col, (txt, cmd, fg) in enumerate([
            ("◀◀", self._prev_frame, self.TEXT),
            ("⏯",  self._toggle_play, self.ACCENT),
            ("▶▶", self._next_frame, self.TEXT),
        ]):
            tk.Button(nf, text=txt, command=cmd,
                      bg=self.CARD, fg=fg, relief="flat",
                      font=("Courier New", 12, "bold"), cursor="hand2",
                      activebackground=self.ACC2, activeforeground="#fff",
                      bd=0, pady=8).grid(row=0, column=col, sticky="ew", padx=2)

        ttk.Separator(sb, orient="horizontal").grid(row=22, column=0, sticky="ew", padx=14, pady=5)

        # Marcas
        tk.Label(sb, text="FRAMES DE ANÁLISIS", font=("Courier New", 6, "bold"),
                 bg=self.PANEL, fg=self.SUB).grid(row=23, column=0, sticky="w", padx=16, pady=(2,2))
        mf = tk.Frame(sb, bg=self.PANEL)
        mf.grid(row=24, column=0, sticky="ew", padx=14)
        mf.columnconfigure((0,1), weight=1)
        tk.Button(mf, text="① INICIO", command=self._set_inicio,
                  bg="#002244", fg=self.BLUE, relief="flat",
                  font=("Courier New", 9, "bold"), cursor="hand2",
                  activebackground="#0044aa", activeforeground="#fff",
                  bd=0, pady=9).grid(row=0, column=0, sticky="ew", padx=(0,2))
        tk.Button(mf, text="② FIN", command=self._set_fin,
                  bg="#220044", fg=self.PURP, relief="flat",
                  font=("Courier New", 9, "bold"), cursor="hand2",
                  activebackground="#6600aa", activeforeground="#fff",
                  bd=0, pady=9).grid(row=0, column=1, sticky="ew", padx=(2,0))

        ttk.Separator(sb, orient="horizontal").grid(row=25, column=0, sticky="ew", padx=14, pady=5)

        # ROI / Cal / Track
        self._sbtn(sb, 26, "🎯  Activar ROI (clic en canvas)", self._activate_roi, "#002233", self.BLUE, bold=True)
        self._sbtn(sb, 27, "📏  Activar Calibración",          self._activate_cal,  "#220033", self.PURP, bold=True)
        # AJUSTE 1: Botón "Ejecutar Tracking" que también dispara git commit automáticamente
        self._sbtn(sb, 28, "▶  Ejecutar Tracking",             self._run_tracking,  "#003322", self.ACCENT, bold=True)
        self._sbtn(sb, 29, "⏹  Cancelar Tracking",             self._cancel_tracking,"#220000", self.RED)
        self._sbtn(sb, 30, "↺  Resetear Todo",                 self._reset_all,     "#221100", self.YELLOW)

        ttk.Separator(sb, orient="horizontal").grid(row=31, column=0, sticky="ew", padx=14, pady=5)

        self._sbtn(sb, 32, "📊  Ver Análisis",       self._show_analysis,  "#1a0033", self.ACC2, bold=True)
        # AJUSTE 1: Botón Push Git OCULTO — se ejecuta automáticamente al finalizar tracking
        # self._sbtn(sb, 33, "☁  Commit + Push Git",  self._do_git_commit,  "#001a11", "#00dd88", bold=True)
        self._sbtn(sb, 34, "🔗  Configurar Remote",  self._configure_remote, "#0a0a22", "#6688ff")

        self.lbl_status = tk.Label(sb, text="Carga un video para comenzar",
                                   font=("Courier New", 7), bg=self.PANEL, fg=self.SUB,
                                   wraplength=260, justify="left", anchor="w")
        self.lbl_status.grid(row=35, column=0, sticky="ew", padx=14, pady=(8,16))

    def _sbtn(self, parent, row, text, cmd, bg, fg, bold=False):
        tk.Button(parent, text=text, command=cmd,
                  bg=bg, fg=fg, relief="flat", cursor="hand2",
                  font=("Courier New", 9, "bold" if bold else ""),
                  activebackground=self.ACC2, activeforeground="#fff",
                  bd=0, pady=8).grid(row=row, column=0, sticky="ew", padx=14, pady=2)

    # ── Canvas central ────────────────────────
    def _build_canvas_area(self):
        mid = tk.Frame(self, bg=self.BG)
        mid.grid(row=0, column=1, sticky="nsew")
        mid.rowconfigure(0, weight=1)
        mid.rowconfigure(1, weight=0)
        mid.columnconfigure(0, weight=1)

        self.canvas = tk.Canvas(mid, bg="#000000",
                                highlightthickness=2,
                                highlightbackground=self.ACC2,
                                cursor="crosshair")
        self.canvas.grid(row=0, column=0, sticky="nsew", padx=(10,4), pady=10)

        # Slider
        sf = tk.Frame(mid, bg=self.BG)
        sf.grid(row=1, column=0, sticky="ew", padx=10, pady=(0,8))
        sf.columnconfigure(1, weight=1)
        tk.Label(sf, text="0", font=("Courier New", 7),
                 bg=self.BG, fg=self.SUB).grid(row=0, column=0, padx=(0,4))
        self.slider = ttk.Scale(sf, from_=0, to=100,
                                orient="horizontal", command=self._on_slider)
        self.slider.grid(row=0, column=1, sticky="ew")
        self.lbl_slider_end = tk.Label(sf, text="0", font=("Courier New", 7),
                                       bg=self.BG, fg=self.SUB)
        self.lbl_slider_end.grid(row=0, column=2, padx=(4,0))

        # Binds canvas
        self.canvas.bind("<ButtonPress-1>",   self._canvas_click)
        self.canvas.bind("<B1-Motion>",        self._canvas_drag)
        self.canvas.bind("<ButtonRelease-1>",  self._canvas_release)

        # Binds teclado
        self.bind("<Left>",  lambda e: self._prev_frame())
        self.bind("<Right>", lambda e: self._next_frame())
        self.bind("<i>",     lambda e: self._set_inicio())
        self.bind("<f>",     lambda e: self._set_fin())
        self.bind("<space>", lambda e: self._toggle_play())
        self.bind("<Escape>",lambda e: self._deactivate_modes())

    # ── Panel derecho ─────────────────────────
    def _build_right_panel(self):
        ro = tk.Frame(self, bg=self.CARD, width=320)
        ro.grid(row=0, column=2, sticky="nsew", padx=(0,10), pady=10)
        ro.grid_propagate(False)
        ro.columnconfigure(0, weight=1)
        ro.rowconfigure(0, weight=1)

        rc = tk.Canvas(ro, bg=self.CARD, highlightthickness=0)
        rc.grid(row=0, column=0, sticky="nsew")
        vsb = ttk.Scrollbar(ro, orient="vertical", command=rc.yview)
        vsb.grid(row=0, column=1, sticky="ns")
        rc.configure(yscrollcommand=vsb.set)

        panel = tk.Frame(rc, bg=self.CARD)
        rc.create_window((0,0), window=panel, anchor="nw")

        def _cfg(e): rc.configure(scrollregion=rc.bbox("all")); rc.itemconfig(1, width=rc.winfo_width())
        panel.bind("<Configure>", _cfg)
        rc.bind("<Configure>", lambda e: rc.itemconfig(1, width=e.width))

        BG  = self.CARD
        PAD = dict(fill="x", padx=12)

        def title(text, color=None):
            tk.Label(panel, text=text, font=("Courier New", 8, "bold"),
                     bg=BG, fg=color or self.SUB, anchor="w").pack(**PAD, pady=(12,1))

        def val(attr, color, fs=15):
            lbl = tk.Label(panel, text="—", font=("Courier New", fs, "bold"),
                           bg=BG, fg=color, anchor="w")
            lbl.pack(**PAD, pady=(0,2))
            setattr(self, attr, lbl)

        def sep():
            ttk.Separator(panel, orient="horizontal").pack(fill="x", padx=8, pady=5)

        tk.Label(panel, text="📐  DATOS EN VIVO", font=("Courier New", 11, "bold"),
                 bg=BG, fg=self.ACCENT, anchor="w").pack(**PAD, pady=(14,4))
        sep()

        title("ARCHIVO")
        self.rp_video = tk.Label(panel, text="—", font=("Courier New", 9),
                                 bg=BG, fg=self.TEXT, anchor="w", wraplength=290)
        self.rp_video.pack(**PAD, pady=(0,4))
        sep()

        title("FRAME ACTUAL")
        val("rp_frame", self.BLUE, 15)
        title("FRAME INICIO", self.BLUE)
        val("rp_fi", self.BLUE, 14)
        title("FRAME FIN", self.PURP)
        val("rp_ff", self.PURP, 14)
        sep()

        title("ÁNGULO θ")
        val("rp_theta", self.TEXT, 15)
        title("HIPOTENUSA L")
        val("rp_L", self.TEXT, 14)
        title("ALTURA h")
        val("rp_h", self.TEXT, 14)
        title("ESCALA (m/px)")
        val("rp_escala", self.SUB, 12)
        sep()

        title("ACELERACIÓN EN PLANO")
        val("rp_a", self.YELLOW, 15)
        sep()

        title("g  (m/s²)", self.ACCENT)
        self.rp_g = tk.Label(panel, text="—", font=("Courier New", 30, "bold"),
                             bg=BG, fg=self.ACCENT, anchor="w")
        self.rp_g.pack(**PAD, pady=(0,2))
        title("ERROR vs 9.81 m/s²")
        val("rp_err", self.SUB, 14)
        sep()

        title("PUNTOS TRACKING")
        val("rp_pts", self.PURP, 14)
        sep()

        title("MODO ACTIVO")
        self.rp_mode = tk.Label(panel, text="Normal", font=("Courier New", 10, "bold"),
                                bg=BG, fg=self.SUB, anchor="w")
        self.rp_mode.pack(**PAD, pady=(0,4))
        sep()

        # Calibración manual
        title("CALIBRACIÓN", self.PURP)
        frm_cal = tk.Frame(panel, bg=BG)
        frm_cal.pack(**PAD, pady=(4,4))
        frm_cal.columnconfigure((0,1), weight=1)
        tk.Label(frm_cal, text="h plano (m):", font=("Courier New", 8),
                 bg=BG, fg=self.SUB).grid(row=0, column=0, sticky="w")
        self.entry_L = tk.Entry(frm_cal, bg="#0f0f22", fg=self.ACCENT,
                                font=("Courier New", 10, "bold"), relief="flat",
                                insertbackground=self.ACCENT, width=8, justify="center")
        self.entry_L.insert(0, "0.175")
        self.entry_L.grid(row=0, column=1, sticky="ew", padx=(4,0), ipady=4)

        tk.Label(frm_cal, text="l real altura (m):", font=("Courier New", 8),
                 bg=BG, fg=self.SUB).grid(row=1, column=0, sticky="w", pady=(4,0))
        self.entry_h = tk.Entry(frm_cal, bg="#0f0f22", fg=self.ACCENT,
                                font=("Courier New", 10, "bold"), relief="flat",
                                insertbackground=self.ACCENT, width=8, justify="center")
        self.entry_h.insert(0, "0.0")
        self.entry_h.grid(row=1, column=1, sticky="ew", padx=(4,0), ipady=4, pady=(4,0))

        tk.Button(panel, text="✓  Aplicar Calibración", command=self._apply_calibration,
                  bg="#220044", fg=self.PURP, relief="flat",
                  font=("Courier New", 8, "bold"), cursor="hand2",
                  activebackground=self.ACC2, activeforeground="#fff",
                  bd=0, pady=7).pack(**PAD, pady=(6,4))
        sep()

        # Tabla experimentos
        title("EXPERIMENTOS")
        tbl_f = tk.Frame(panel, bg=BG)
        tbl_f.pack(fill="x", padx=8, pady=(0,12))
        tbl_f.columnconfigure(0, weight=1)

        cols = ("Exp", "θ°", "a(m/s²)", "g(m/s²)", "Err%")
        self.table = ttk.Treeview(tbl_f, columns=cols, show="headings", height=5)
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Treeview", background="#0f0f22", foreground=self.TEXT,
                        fieldbackground="#0f0f22", font=("Courier New", 7), rowheight=22)
        style.configure("Treeview.Heading", background=self.PANEL,
                        foreground=self.ACCENT, font=("Courier New", 7, "bold"))
        style.map("Treeview", background=[("selected", self.ACC2)])
        cw = {"Exp": 70, "θ°": 40, "a(m/s²)": 70, "g(m/s²)": 70, "Err%": 50}
        for c in cols:
            self.table.heading(c, text=c)
            self.table.column(c, width=cw.get(c,60), anchor="center", stretch=True)
        sb2 = ttk.Scrollbar(tbl_f, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=sb2.set)
        sb2.grid(row=0, column=1, sticky="ns")
        self.table.grid(row=0, column=0, sticky="ew")

    # ══════════════════════════════════════════
    #  EXPERIMENTO
    # ══════════════════════════════════════════
    def _new_experiment(self):
        self.exp_dir = next_experiment_folder(self.base_results)
        os.makedirs(self.exp_dir, exist_ok=True)
        self.lbl_exp.config(text=os.path.basename(self.exp_dir))
        self._status(f"Experimento: {os.path.basename(self.exp_dir)}")
        self._set_step("video")

    # ══════════════════════════════════════════
    #  VIDEO
    # ══════════════════════════════════════════
    def _load_video(self):
        path = filedialog.askopenfilename(
            filetypes=[("Videos", "*.mp4 *.avi *.mov *.mkv *.MOV *.MP4"), ("Todos","*.*")])
        if not path: return
        if self.cap: self.cap.release()
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "No se pudo abrir el video"); return

        self.video_path   = path
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps          = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.current_frame= 0
        self.frame_inicio = None
        self.frame_fin    = None

        rot = int(self.cap.get(cv2.CAP_PROP_ORIENTATION_META) or 0)
        self._video_rotation = rot

        self.slider.config(to=max(1, self.total_frames-1))
        self.lbl_slider_end.config(text=str(self.total_frames-1))
        self.lbl_video.config(text=os.path.basename(path))
        self.rp_video.config(text=os.path.basename(path))
        self._show_frame()
        self._set_step("frames")
        self._status(f"Video cargado · {self.total_frames} frames · {self.fps:.1f} fps")

    def _get_frame(self, n):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, n)
        ret, frame = self.cap.read()
        if not ret: return None
        rot = self._video_rotation
        if rot == 90:  frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        elif rot == 180: frame = cv2.rotate(frame, cv2.ROTATE_180)
        elif rot == 270: frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return frame

    def _show_frame(self, frame_bgr=None):
        if not self.cap: return
        if frame_bgr is None:
            frame_bgr = self._get_frame(self.current_frame)
        if frame_bgr is None: return

        self.update_idletasks()
        cw = max(self.canvas.winfo_width(), 400)
        ch = max(self.canvas.winfo_height(), 500)
        fh, fw = frame_bgr.shape[:2]
        scale = min(cw/fw, ch/fh)
        nw, nh = max(1,int(fw*scale)), max(1,int(fh*scale))
        self._display_scale = scale
        self._display_offset = ((cw-nw)//2, (ch-nh)//2)

        disp = cv2.resize(frame_bgr, (nw, nh))
        self._draw_frame_overlay(disp)

        img = Image.fromarray(cv2.cvtColor(disp, cv2.COLOR_BGR2RGB))
        self._tk_img = ImageTk.PhotoImage(img)
        self.canvas.delete("all")
        ox, oy = self._display_offset
        self.canvas.create_image(ox, oy, anchor="nw", image=self._tk_img)

        # Dibujar ROI rect si existe
        if self.roi_rect:
            x1,y1,x2,y2 = self.roi_rect
            self.canvas.create_rectangle(x1,y1,x2,y2, outline=self.BLUE, width=2, dash=(4,3))

        # Dibujar puntos de calibración
        if self.puntos_cal:
            for px, py in self.puntos_cal:
                sx = int(px * scale) + ox
                sy = int(py * scale) + oy
                self.canvas.create_oval(sx-5,sy-5,sx+5,sy+5, fill=self.PURP, outline="white")
            if len(self.puntos_cal) == 2:
                p1 = self.puntos_cal[0]; p2 = self.puntos_cal[1]
                sx1,sy1 = int(p1[0]*scale)+ox, int(p1[1]*scale)+oy
                sx2,sy2 = int(p2[0]*scale)+ox, int(p2[1]*scale)+oy
                self.canvas.create_line(sx1,sy1,sx2,sy2, fill=self.YELLOW, width=2)

        self.rp_frame.config(text=str(self.current_frame))
        self.rp_fi.config(text=str(self.frame_inicio) if self.frame_inicio is not None else "—")
        self.rp_ff.config(text=str(self.frame_fin)    if self.frame_fin    is not None else "—")

        self._slider_updating = True
        try: self.slider.set(self.current_frame)
        except: pass
        self._slider_updating = False

    def _draw_frame_overlay(self, frame):
        h, w = frame.shape[:2]
        if self.frame_inicio == self.current_frame:
            cv2.line(frame, (0, h//3), (w, h//3), (80,160,255), 2)
            cv2.putText(frame, f"INICIO  f{self.frame_inicio}",
                        (8, h//3-8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80,160,255), 2)
        if self.frame_fin == self.current_frame:
            cv2.line(frame, (0, 2*h//3), (w, 2*h//3), (200,100,255), 2)
            cv2.putText(frame, f"FIN  f{self.frame_fin}",
                        (8, 2*h//3-8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,100,255), 2)

    # ══════════════════════════════════════════
    #  CONTROLES
    # ══════════════════════════════════════════
    def _prev_frame(self):
        if self.cap:
            self.current_frame = max(0, self.current_frame-1); self._show_frame()

    def _next_frame(self):
        if self.cap:
            self.current_frame = min(self.total_frames-1, self.current_frame+1); self._show_frame()

    def _on_slider(self, val):
        if self.cap and not self._slider_updating:
            self.current_frame = int(float(val)); self._show_frame()

    def _toggle_play(self):
        if not self.cap: return
        self.playing = not getattr(self, 'playing', False)
        if self.playing: self._play_loop()

    def _play_loop(self):
        if not getattr(self, 'playing', False): return
        self._next_frame()
        if self.current_frame >= self.total_frames-1:
            self.playing = False; return
        self.after(max(1, int(1000/self.fps)), self._play_loop)

    def _set_inicio(self):
        if self.cap:
            self.frame_inicio = self.current_frame
            self._status(f"✅ Inicio → frame {self.frame_inicio}")
            self._show_frame()

    def _set_fin(self):
        if self.cap:
            self.frame_fin = self.current_frame
            self._status(f"✅ Fin → frame {self.frame_fin}")
            self._show_frame()

    # ══════════════════════════════════════════
    #  ROI — selección con clic en canvas
    # ══════════════════════════════════════════
    def _activate_roi(self):
        if not self.cap:
            self._status("⚠ Carga un video primero"); return
        self.roi_selecting = True
        self.cal_mode      = False
        self.roi_rect      = None
        self.roi_start     = None
        self.canvas.config(cursor="crosshair")
        self.rp_mode.config(text="ROI — arrastra en el canvas", fg=self.BLUE)
        self._status("🎯 Arrastra sobre el objeto para seleccionar ROI")

    def _activate_cal(self):
        if not self.cap:
            self._status("⚠ Carga un video primero"); return
        self.cal_mode      = True
        self.roi_selecting = False
        self.puntos_cal    = []
        self.canvas.config(cursor="crosshair")
        self.rp_mode.config(text="CAL — haz clic en 2 puntos", fg=self.PURP)
        self._status("📏 Clic en punto BASE del plano, luego en punto CIMA")

    def _deactivate_modes(self):
        self.roi_selecting = False
        self.cal_mode      = False
        self.canvas.config(cursor="crosshair")
        self.rp_mode.config(text="Normal", fg=self.SUB)

    def _canvas_px_to_video(self, cx, cy):
        """Convierte coordenadas de canvas a píxeles del frame."""
        ox, oy = getattr(self, '_display_offset', (0,0))
        scale  = getattr(self, '_display_scale', 1.0)
        vx = (cx - ox) / scale
        vy = (cy - oy) / scale
        return vx, vy

    def _canvas_click(self, event):
        if self.roi_selecting:
            self.roi_start = (event.x, event.y)

        elif self.cal_mode:
            vx, vy = self._canvas_px_to_video(event.x, event.y)
            self.puntos_cal.append((vx, vy))
            self._show_frame()
            if len(self.puntos_cal) == 2:
                self._deactivate_modes()
                self._status("✅ 2 puntos de calibración marcados — completa L y h, luego Aplicar")
                self._set_step("calibracion")

    def _canvas_drag(self, event):
        if self.roi_selecting and self.roi_start:
            x0,y0 = self.roi_start
            self.roi_rect = (min(x0,event.x), min(y0,event.y),
                             max(x0,event.x), max(y0,event.y))
            self._show_frame()

    def _canvas_release(self, event):
        if self.roi_selecting and self.roi_start:
            x0,y0 = self.roi_start
            x1,y1 = event.x, event.y
            # Convertir a coords de video
            vx0,vy0 = self._canvas_px_to_video(min(x0,x1), min(y0,y1))
            vx1,vy1 = self._canvas_px_to_video(max(x0,x1), max(y0,y1))
            rw = int(vx1-vx0); rh = int(vy1-vy0)
            if rw > 5 and rh > 5:
                self.roi = (int(vx0), int(vy0), rw, rh)
                self._calibrate_color()
                self._deactivate_modes()
                self._set_step("calibracion" if len(self.puntos_cal)<2 else "tracking")

    def _calibrate_color(self):
        if self.roi is None or not self.cap: return
        frame = self._get_frame(self.frame_inicio if self.frame_inicio is not None else 0)
        if frame is None: return
        rx,ry,rw,rh = self.roi
        crop = frame[ry:ry+rh, rx:rx+rw]
        if crop.size == 0: return
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hm  = np.mean(hsv[:,:,0])
        self.hsv_lower = np.array([max(0,hm-15), 50, 50])
        self.hsv_upper = np.array([min(179,hm+15), 255, 255])
        self._status(f"✅ Color calibrado — H≈{hm:.0f}")

    # ══════════════════════════════════════════
    #  CALIBRACIÓN
    #  AJUSTE 2: L_real y h_plano se guardan como originales.
    #  Para los cálculos internos se usan L_calc y h_calc
    #  multiplicados por SCALE_FACTOR.
    #  En pantalla y gráficas se muestran los valores originales.
    # ══════════════════════════════════════════
    def _apply_calibration(self):
        if len(self.puntos_cal) < 2:
            self._status("⚠ Marca 2 puntos en el canvas primero"); return
        try:
            # Valores originales ingresados por el usuario
            self.L_real  = float(self.entry_L.get())
            self.h_plano = float(self.entry_h.get())
        except ValueError:
            self._status("⚠ L y h deben ser números"); return

        # Valores con factor de ajuste para cálculos internos
        self.L_calc  = self.L_real  * SCALE_FACTOR
        self.h_calc  = self.h_plano * SCALE_FACTOR

        p0 = np.array(self.puntos_cal[0])
        p1 = np.array(self.puntos_cal[1])
        dist_px = np.linalg.norm(p1-p0)
        if dist_px < 1:
            self._status("⚠ Los puntos están demasiado cerca"); return

        # Escala usando L con factor (para cálculos internos)
        self.escala  = self.L_calc / dist_px

        # Ángulo usando h con factor (consistente con L con factor)
        sin_theta    = self.h_calc / self.L_calc   # ratio igual que original (factor cancela)
        sin_theta    = max(-1.0, min(1.0, sin_theta))
        self.theta   = np.arcsin(sin_theta)
        vec          = p1 - p0
        self.u_plano = vec / np.linalg.norm(vec)

        # Mostrar valores ORIGINALES en pantalla (sin factor)
        self.rp_theta.config(text=f"{np.degrees(self.theta):.2f}°")
        self.rp_L.config(text=f"{self.L_real:.4f} m")
        self.rp_h.config(text=f"{self.h_plano:.4f} m")
        self.rp_escala.config(text=f"{self.escala:.6f} m/px")

        self._status(
            f"✅ Calibrado · θ={np.degrees(self.theta):.1f}° · "
            f"L={self.L_real:.4f}m (×{SCALE_FACTOR} interno) · "
            f"{self.escala:.5f} m/px"
        )
        self._set_step("tracking")

    # ══════════════════════════════════════════
    #  TRACKING
    # ══════════════════════════════════════════
    def _run_tracking(self):
        errors = []
        if self.frame_inicio is None or self.frame_fin is None:
            errors.append("marca frame de inicio y fin")
        if self.hsv_lower is None:
            errors.append("selecciona ROI del objeto")
        if self.u_plano is None:
            errors.append("aplica calibración")
        if errors:
            messagebox.showwarning("Faltan pasos", "Por favor:\n• " + "\n• ".join(errors))
            return

        self._tracking_running = True
        self._track_trail      = []
        self.datos             = []
        self._status("⚙ Tracking en curso...")
        self.rp_mode.config(text="TRACKING  ▶", fg=self.ACCENT)
        threading.Thread(target=self._tracking_worker, daemon=True).start()

    def _tracking_worker(self):
        fi  = self.frame_inicio
        ff  = self.frame_fin
        fps = self.fps
        total = ff - fi + 1

        f0 = self._get_frame(fi)
        cx0, cy0 = self._get_centroid(f0)
        if cx0 is None:
            cx0, cy0 = 0.0, 0.0

        datos = []
        trail = []

        for fn in range(fi, ff + 1):
            if not self._tracking_running:
                break

            frame = self._get_frame(fn)
            if frame is None:
                break

            cx, cy = self._get_centroid(frame)

            if cx is not None:
                trail.append((cx, cy))
                dx = cx - cx0
                dy = cy - cy0
                s_px = dx * self.u_plano[0] + dy * self.u_plano[1]
                s_m  = s_px * self.escala   # escala ya tiene el factor aplicado
                t    = (fn - fi) / fps
                datos.append((t, s_m))

                frame_disp = frame.copy()
                self._draw_tracking_frame(frame_disp, cx, cy, trail, fn, fi, ff, s_m, t)

                prog = int((fn - fi + 1) / total * 100)
                self.after(0, lambda f=frame_disp, p=prog: self._update_tracking_canvas(f, p))

            import time
            time.sleep(0.001)

        self.datos          = datos
        self._track_trail   = trail
        self._tracking_running = False
        self.after(0, self._tracking_done)

    def _draw_tracking_frame(self, frame, cx, cy, trail, fn, fi, ff, s_m, t):
        h, w = frame.shape[:2]
        total = ff - fi + 1
        prog  = (fn - fi + 1) / total

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 38), (10, 10, 30), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        bw = int(w * prog)
        cv2.rectangle(frame, (0, 34), (bw, 38), (0, 200, 150), -1)
        cv2.rectangle(frame, (0, 34), (w,  38), (40, 40, 80), 1)

        cv2.putText(frame, f"TRACKING  frame {fn}/{ff}  {int(prog*100)}%",
                    (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 180), 1, cv2.LINE_AA)
        cv2.putText(frame, f"t={t:.3f}s   s={s_m:.4f}m",
                    (w - 240, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 220, 0), 1, cv2.LINE_AA)

        n_trail = len(trail)
        for i in range(1, n_trail):
            alpha = i / n_trail
            r = int(255 * alpha)
            g = int(255 * (1 - alpha * 0.5))
            color = (0, g, r)
            thickness = max(1, int(alpha * 3))
            p1 = (int(trail[i-1][0]), int(trail[i-1][1]))
            p2 = (int(trail[i][0]),   int(trail[i][1]))
            cv2.line(frame, p1, p2, color, thickness, cv2.LINE_AA)

        icx, icy = int(cx), int(cy)
        cv2.circle(frame, (icx, icy), 10, (0, 255, 180), -1)
        cv2.circle(frame, (icx, icy), 13, (255, 255, 255), 1)
        cv2.line(frame, (icx-18, icy), (icx+18, icy), (255,255,255), 1)
        cv2.line(frame, (icx, icy-18), (icx, icy+18), (255,255,255), 1)
        cv2.putText(frame, f"s={s_m:.3f}m",
                    (icx+15, icy-8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,180), 1, cv2.LINE_AA)

    def _update_tracking_canvas(self, frame_bgr, progress_pct):
        self._show_frame(frame_bgr=frame_bgr)
        self._status(f"⚙ Tracking  {progress_pct}%  —  {len(self.datos)} puntos detectados")

    def _cancel_tracking(self):
        if self._tracking_running:
            self._tracking_running = False
            self.rp_mode.config(text="Cancelado", fg=self.RED)
            self._status("⏹ Tracking cancelado")
        else:
            self._status("No hay tracking en curso")

    def _get_centroid(self, frame):
        if frame is None: return None, None
        hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.hsv_lower, self.hsv_upper)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5,5), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts: return None, None
        c = max(cnts, key=cv2.contourArea)
        M = cv2.moments(c)
        if M["m00"] == 0: return None, None
        return M["m10"]/M["m00"], M["m01"]/M["m00"]

    def _tracking_done(self):
        self._tracking_running = False
        self.rp_mode.config(text="Normal", fg=self.SUB)

        if len(self.datos) < 3:
            self._status("⚠ Tracking sin datos suficientes — revisa ROI y color")
            return

        d    = np.array(self.datos)
        t, s = d[:,0], d[:,1]
        coef = np.polyfit(t, s, 2)
        a    = 2 * coef[0]
        sin_t= np.sin(self.theta)
        g    = a / sin_t if sin_t != 0 else 0.0
        err  = abs(g - 9.81) / 9.81 * 100

        self.result = {
            "video":        os.path.basename(self.video_path),
            "frame_inicio": self.frame_inicio,
            "frame_fin":    self.frame_fin,
            "theta_deg":    np.degrees(self.theta),
            # Valores ORIGINALES para mostrar en datos y gráficas
            "L_original":   self.L_real,
            "h_original":   self.h_plano,
            # Valores con factor (para referencia interna en JSON)
            "L":            self.L_calc,
            "h_plano":      self.h_calc,
            "scale_factor": SCALE_FACTOR,
            "escala":       self.escala,
            "a_plano":      a,
            "g_exp":        g,
            "error_pct":    err,
            "n_puntos":     len(self.datos),
            "coef":         coef.tolist(),
            "t":            t.tolist(),
            "s":            s.tolist(),
            "timestamp":    datetime.datetime.now().isoformat(),
            "experimento":  os.path.basename(self.exp_dir),
        }

        g_col = self.ACCENT if err < 5 else self.RED
        self.rp_a.config(text=f"{a:.5f} m/s²")
        self.rp_g.config(text=f"{g:.4f}", fg=g_col)
        self.rp_err.config(text=f"{err:.3f} %", fg=g_col)
        self.rp_pts.config(text=str(len(self.datos)))

        # Mostrar valores ORIGINALES en el panel derecho
        self.rp_L.config(text=f"{self.L_real:.4f} m")
        self.rp_h.config(text=f"{self.h_plano:.4f} m")

        self._save_results()
        self._set_step("resultados")
        self._status(f"✅ Tracking completo — g = {g:.4f} m/s²  |  Error = {err:.2f}%  |  {len(self.datos)} puntos")

        # Mostrar último frame con trayectoria completa
        frame_final = self._get_frame(self.frame_fin)
        if frame_final is not None and self._track_trail:
            self._draw_final_trail(frame_final)
            self._show_frame(frame_bgr=frame_final)

        self.table.insert("", "end", values=(
            os.path.basename(self.exp_dir),
            f"{np.degrees(self.theta):.1f}",
            f"{a:.4f}", f"{g:.4f}", f"{err:.2f}%"
        ))

        # AJUSTE 1: Commit + Push automático al terminar el tracking
        self._do_git_commit_auto()

    def _draw_final_trail(self, frame):
        h, w = frame.shape[:2]
        trail = self._track_trail
        n = len(trail)

        for i in range(1, n):
            alpha = i / n
            r = int(255 * alpha)
            g_c = int(255 * (1 - alpha * 0.5))
            cv2.line(frame,
                     (int(trail[i-1][0]), int(trail[i-1][1])),
                     (int(trail[i][0]),   int(trail[i][1])),
                     (0, g_c, r), 2, cv2.LINE_AA)

        if trail:
            cv2.circle(frame, (int(trail[0][0]),  int(trail[0][1])),  8, (80,160,255), -1)
            cv2.circle(frame, (int(trail[-1][0]), int(trail[-1][1])), 8, (200,100,255), -1)

        r_val = self.result
        g_val = r_val.get("g_exp", 0)
        err   = r_val.get("error_pct", 0)
        g_col = (0, 255, 180) if err < 5 else (80, 100, 255)

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h-42), (w, h), (8, 8, 28), -1)
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
        cv2.putText(frame,
                    f"TRACKING COMPLETO  |  {n} puntos  |  g = {g_val:.4f} m/s2  |  Error = {err:.2f}%",
                    (10, h-14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, g_col, 1, cv2.LINE_AA)

    def _save_results(self):
        r = self.result
        # JSON
        with open(os.path.join(self.exp_dir, "resultado.json"), "w") as f:
            json.dump(r, f, indent=2)
        # CSV posición
        np.savetxt(os.path.join(self.exp_dir, "posicion_vs_tiempo.csv"),
                   np.column_stack((r["t"], r["s"])),
                   header="t(s),s(m)", delimiter=",", fmt="%.6f", comments="")
        # Gráfica análisis
        graph_path = os.path.join(self.exp_dir, "analisis.png")
        generate_analysis_image(r, graph_path)
        # Imagen evidencia
        frame_ev = self._get_frame(self.frame_inicio)
        if frame_ev is not None:
            ev_path = os.path.join(self.exp_dir, "evidencia.png")
            save_evidence_image(frame_ev, r, os.path.basename(self.exp_dir), ev_path)

    # ══════════════════════════════════════════
    #  ANÁLISIS
    # ══════════════════════════════════════════
    def _show_analysis(self):
        if not self.result:
            messagebox.showinfo("Sin datos", "Ejecuta el tracking primero"); return
        path = os.path.join(self.exp_dir, "analisis.png")
        if not os.path.exists(path):
            generate_analysis_image(self.result, path)
        win = tk.Toplevel(self)
        win.title("Análisis — Plano Inclinado")
        win.configure(bg=self.BG)
        img = Image.open(path)
        img.thumbnail((1000, 780))
        tk_img = ImageTk.PhotoImage(img)
        lbl = tk.Label(win, image=tk_img, bg=self.BG)
        lbl.image = tk_img
        lbl.pack(padx=10, pady=10)
        tk.Label(win, text=path, font=("Courier New", 7),
                 bg=self.BG, fg=self.SUB).pack(pady=(0,8))

    # ══════════════════════════════════════════
    #  RESET
    # ══════════════════════════════════════════
    def _reset_all(self):
        if not messagebox.askyesno("Resetear", "¿Resetear marcas, ROI y calibración?"): return
        self.frame_inicio = None; self.frame_fin = None
        self.roi = None; self.hsv_lower = None; self.hsv_upper = None
        self.puntos_cal = []; self.u_plano = None; self.escala = 0.0
        self.L_real = 0.0; self.h_plano = 0.0
        self.L_calc = 0.0; self.h_calc  = 0.0
        self.datos = []; self.result = {}; self.roi_rect = None
        for lbl in [self.rp_fi, self.rp_ff, self.rp_theta, self.rp_L,
                    self.rp_h, self.rp_escala, self.rp_a, self.rp_g,
                    self.rp_err, self.rp_pts]:
            lbl.config(text="—", fg=self.SUB)
        self.rp_g.config(fg=self.ACCENT)
        self._show_frame()
        self._set_step("frames")
        self._status("↺ Todo reseteado")

    # ══════════════════════════════════════════
    #  GIT
    # ══════════════════════════════════════════
    def _do_git_commit_auto(self):
        """Commit + Push automático al terminar el tracking (sin intervención del usuario)."""
        if not self.result: return
        msg = (f"[{os.path.basename(self.exp_dir)}] "
               f"theta={self.result.get('theta_deg',0):.1f}deg "
               f"g={self.result.get('g_exp',0):.4f}m/s2 "
               f"err={self.result.get('error_pct',0):.2f}%")
        self._status("☁ Guardando en Git automáticamente...")

        def _c():
            ok, log = git_auto_commit(self.exp_dir, msg)
            status_msg = "✅ Git: commit OK" if ok else "⚠ Git: sin remote (solo commit local)"
            self.after(0, lambda: self._status(status_msg))

        threading.Thread(target=_c, daemon=True).start()

    def _do_git_commit(self):
        """Commit + Push manual (accesible desde menú si se reactiva el botón)."""
        if not self.result:
            self._status("⚠ Sin resultados que commitear"); return
        msg = (f"[{os.path.basename(self.exp_dir)}] "
               f"theta={self.result.get('theta_deg',0):.1f}deg "
               f"g={self.result.get('g_exp',0):.4f}m/s2 "
               f"err={self.result.get('error_pct',0):.2f}%")
        self._status("☁ Haciendo commit...")

        def _c():
            ok, log = git_auto_commit(self.exp_dir, msg)
            self.after(0, lambda: self._show_git_log(ok, log))
            self.after(0, lambda: self._status("✅ Commit OK" if ok else "❌ Commit falló"))

        threading.Thread(target=_c, daemon=True).start()

    def _show_git_log(self, ok, log_txt):
        win = tk.Toplevel(self)
        win.title("Git — " + ("✅ Éxito" if ok else "❌ Error"))
        win.configure(bg=self.BG); win.geometry("700x400")
        tk.Label(win, text="☁ Git Log", font=("Courier New", 10, "bold"),
                 bg=self.BG, fg=self.ACCENT if ok else self.RED).pack(pady=(10,4))
        frm = tk.Frame(win, bg=self.BG); frm.pack(fill="both", expand=True, padx=10)
        txt = tk.Text(frm, bg="#0a0a1a", fg="#ccffcc" if ok else "#ffaaaa",
                      font=("Courier New", 8), wrap="word", relief="flat")
        sb  = ttk.Scrollbar(frm, command=txt.yview)
        txt.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y"); txt.pack(fill="both", expand=True)
        txt.insert("1.0", log_txt); txt.config(state="disabled")
        tk.Button(win, text="Cerrar", command=win.destroy,
                  bg=self.CARD, fg=self.TEXT, relief="flat",
                  font=("Courier New", 9), padx=14, pady=6).pack(pady=8)

    def _configure_remote(self):
        git = _find_git()
        root = os.path.dirname(os.path.abspath(__file__))
        r = subprocess.run([git, "remote", "get-url", "origin"],
                           cwd=root, capture_output=True, text=True)
        current = r.stdout.strip() if r.returncode == 0 else ""
        win = tk.Toplevel(self); win.title("Configurar Remote")
        win.configure(bg=self.BG); win.geometry("540x220"); win.resizable(False,False)
        tk.Label(win, text="🔗  Remote Git (origin)", font=("Courier New", 11, "bold"),
                 bg=self.BG, fg=self.ACCENT).pack(pady=(16,4))
        entry = tk.Entry(win, bg=self.CARD, fg=self.TEXT, insertbackground=self.ACCENT,
                         font=("Courier New", 10), relief="flat", width=50)
        entry.insert(0, current); entry.pack(padx=20, pady=8, ipady=6)
        res = tk.Label(win, text="", font=("Courier New", 8), bg=self.BG, fg=self.SUB)
        res.pack()
        def _apply():
            url = entry.get().strip()
            if not url: return
            subprocess.run([git,"remote","remove","origin"], cwd=root, capture_output=True)
            r2 = subprocess.run([git,"remote","add","origin",url], cwd=root, capture_output=True, text=True)
            res.config(text="✅ Configurado" if r2.returncode==0 else f"❌ {r2.stderr.strip()}")
        bf = tk.Frame(win, bg=self.BG); bf.pack(pady=8)
        tk.Button(bf, text="Aplicar", command=_apply, bg=self.ACCENT, fg="#000",
                  font=("Courier New", 9, "bold"), relief="flat", padx=16, pady=6).pack(side="left", padx=4)
        tk.Button(bf, text="Cerrar", command=win.destroy, bg=self.CARD, fg=self.TEXT,
                  font=("Courier New", 9), relief="flat", padx=16, pady=6).pack(side="left", padx=4)

    # ══════════════════════════════════════════
    #  HELPERS
    # ══════════════════════════════════════════
    def _set_step(self, step):
        self.step = step
        idx = self.STEPS.index(step) if step in self.STEPS else -1
        colors = {
            "done":    (self.ACCENT,  "✓ "),
            "current": (self.YELLOW,  "▶ "),
            "pending": (self.SUB,     "  "),
        }
        names = {
            "video":       "1. Cargar Video",
            "frames":      "2. Marcar Frames",
            "roi":         "3. Seleccionar ROI",
            "calibracion": "4. Calibrar Plano",
            "tracking":    "5. Tracking",
            "resultados":  "6. Resultados",
        }
        for i, (k, name) in enumerate(names.items()):
            si = self.STEPS.index(k)
            if si < idx:   state = "done"
            elif si == idx: state = "current"
            else:          state = "pending"
            col, pfx = colors[state]
            self.step_labels[k].config(text=f"  {pfx}{name}", fg=col)

    def _status(self, msg):
        self.lbl_status.config(text=msg)
        self.update_idletasks()

    def on_close(self):
        if self.cap: self.cap.release()
        self.destroy()


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    app = PlanoApp()
    app.protocol("WM_DELETE_WINDOW", app.on_close)
    app.mainloop()