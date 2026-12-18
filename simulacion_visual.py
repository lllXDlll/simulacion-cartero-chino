"""
Simulación visual interactiva en Python (Tkinter + NetworkX) del Problema del Cartero Chino
aplicado a rutas de recolección de residuos sólidos.

Muestra paso a paso lo que hace el código de Python para resolver el problema:
  1. Modelización del barrio como grafo ponderado (12 esquinas, 18 calles)
  2. Conteo de grados y detección de esquinas impares / desbalanceadas
  3. Algoritmo de Dijkstra paso a paso
  4. Emparejamiento de costo mínimo (Óptimo vs Estrategia Voraz vs Azar)
  5. Duplicación de tramos para volver el grafo euleriano
  6. Algoritmo de Hierholzer (ciclo inicial + empalme de subciclos)
  7. Recorrido animado del camión recolector tramo por tramo (Tabla C2)
  + Comparativa de escenarios S0-S3 (Tabla 6) y Simulación Monte Carlo (N=2000).
"""

from __future__ import annotations

import math
import queue
import threading
import tkinter as tk
from tkinter import ttk
from typing import Any, Dict, List, Optional, Tuple

from modelo_cartero import (
    NODE_COORDS,
    PYTHON_SNIPPETS,
    SCENARIOS,
    SimulationStep,
    run_monte_carlo,
    solve_scenario,
)


# Paleta de colores limpia y de alto contraste
BG_APP = "#F1F5F9"
BG_CARD = "#FFFFFF"
BG_CANVAS = "#FAFCFF"
BORDER = "#CBD5E1"
TEXT_MAIN = "#0F172A"
TEXT_MUTED = "#475569"

COLOR_PRIMARY = "#2563EB"
COLOR_SUCCESS = "#16A34A"
COLOR_DANGER = "#DC2626"
COLOR_WARNING = "#D97706"
COLOR_PURPLE = "#9333EA"
COLOR_ORANGE = "#EA580C"
COLOR_STREET = "#64748B"

PHASE_LABELS = [
    ("init", "1. Grafo"),
    ("degrees", "2. Grados"),
    ("dijkstra", "3. Dijkstra"),
    ("matching", "4. Parejas"),
    ("duplicate", "5. Duplicar"),
    ("hierholzer", "6. Hierholzer"),
    ("truck", "7. Camión"),
]


class CarteroVisualApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Simulación Visual: Problema del Cartero Chino — Recolección de Residuos (UNSCH MA-284)")
        self.geometry("1380x840")
        self.minsize(1120, 700)
        self.configure(bg=BG_APP)

        # Estado de la simulación
        self.scenario_var = tk.StringVar(value="S0")
        self.strategy_var = tk.StringVar(value="optimal")
        self.speed_var = tk.DoubleVar(value=1.0)

        self.result: Dict[str, Any] = {}
        self.steps: List[SimulationStep] = []
        self.current_idx: int = 0
        self.is_playing: bool = False
        self.play_after_id: Optional[str] = None
        self.truck_anim_after_id: Optional[str] = None
        self.truck_anim_progress: float = 1.0
        self.node_positions: Dict[str, Tuple[float, float]] = {}

        self._setup_styles()
        self._build_ui()
        self._load_scenario()

    def _setup_styles(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TFrame", background=BG_APP)
        style.configure("Card.TFrame", background=BG_CARD)
        style.configure("TLabel", background=BG_APP, foreground=TEXT_MAIN, font=("Segoe UI", 10))
        style.configure("Card.TLabel", background=BG_CARD, foreground=TEXT_MAIN, font=("Segoe UI", 10))
        style.configure("Title.TLabel", background=BG_APP, foreground=TEXT_MAIN, font=("Segoe UI", 13, "bold"))
        style.configure("Section.TLabel", background=BG_CARD, foreground=TEXT_MAIN, font=("Segoe UI", 10, "bold"))
        style.configure("TButton", font=("Segoe UI", 9, "bold"), padding=(8, 4))
        style.configure("Accent.TButton", font=("Segoe UI", 9, "bold"), padding=(10, 5))
        style.configure("Treeview", font=("Consolas", 9), rowheight=22)
        style.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"))

    def _build_ui(self) -> None:
        # ------------------------------------------------------------------
        # BARRA SUPERIOR DE CONTROLES
        # ------------------------------------------------------------------
        topbar = tk.Frame(self, bg=BG_CARD, bd=0, highlightthickness=1, highlightbackground=BORDER)
        topbar.pack(side=tk.TOP, fill=tk.X, padx=10, pady=(10, 6))

        # Fila 1: Escenario, Estrategia y Herramientas de Análisis
        row1 = tk.Frame(topbar, bg=BG_CARD)
        row1.pack(fill=tk.X, padx=12, pady=(8, 4))

        tk.Label(row1, text="Escenario:", bg=BG_CARD, fg=TEXT_MAIN, font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT)
        scen_combo = ttk.Combobox(
            row1,
            textvariable=self.scenario_var,
            state="readonly",
            width=30,
            values=[
                "S0: Caso base (doble sentido)",
                "S1: Sin pasaje diagonal",
                "S2: Calle 2 como avenida",
                "S3: Calles de un solo sentido",
            ],
        )
        scen_combo.current(0)
        scen_combo.pack(side=tk.LEFT, padx=(6, 16))
        scen_combo.bind("<<ComboboxSelected>>", self._on_scenario_combo)

        tk.Label(row1, text="Estrategia:", bg=BG_CARD, fg=TEXT_MAIN, font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT)
        rb_opt = ttk.Radiobutton(
            row1, text="Óptimo (Cartero Chino)", variable=self.strategy_var, value="optimal",
            command=self._load_scenario
        )
        rb_voraz = ttk.Radiobutton(
            row1, text="Estrategia Voraz (Greedy)", variable=self.strategy_var, value="greedy",
            command=self._load_scenario
        )
        rb_opt.pack(side=tk.LEFT, padx=(6, 8))
        rb_voraz.pack(side=tk.LEFT, padx=(0, 16))

        ttk.Button(row1, text="Comparar S0–S3 (Tabla 6)", command=self._open_comparison_window).pack(side=tk.RIGHT, padx=(6, 0))
        ttk.Button(row1, text="Simulación Monte Carlo (±5m / ±10m)", command=self._open_montecarlo_window).pack(side=tk.RIGHT, padx=4)

        # Fila 2: Reproducción paso a paso y barra de fases
        row2 = tk.Frame(topbar, bg=BG_CARD)
        row2.pack(fill=tk.X, padx=12, pady=(4, 8))

        self.btn_prev = ttk.Button(row2, text="◀ Anterior", command=self.prev_step)
        self.btn_prev.pack(side=tk.LEFT, padx=(0, 4))

        self.btn_play = ttk.Button(row2, text="▶ Reproducir", command=self.toggle_play)
        self.btn_play.pack(side=tk.LEFT, padx=4)

        self.btn_next = ttk.Button(row2, text="Siguiente ▶", command=self.next_step)
        self.btn_next.pack(side=tk.LEFT, padx=4)

        ttk.Button(row2, text="⟲ Reiniciar", command=self.reset_sim).pack(side=tk.LEFT, padx=(4, 14))

        tk.Label(row2, text="Velocidad:", bg=BG_CARD, fg=TEXT_MUTED, font=("Segoe UI", 9)).pack(side=tk.LEFT)
        speed_scale = ttk.Scale(row2, from_=0.4, to=3.0, variable=self.speed_var, orient=tk.HORIZONTAL, length=100)
        speed_scale.pack(side=tk.LEFT, padx=(4, 14))

        self.step_counter_lbl = tk.Label(row2, text="Paso 1 / 1", bg=BG_CARD, fg=COLOR_PRIMARY, font=("Segoe UI", 10, "bold"))
        self.step_counter_lbl.pack(side=tk.LEFT, padx=(0, 12))

        # Botones de salto directo por fase
        self.phase_buttons: Dict[str, tk.Button] = {}
        phase_frame = tk.Frame(row2, bg=BG_CARD)
        phase_frame.pack(side=tk.RIGHT)
        for pkey, plabel in PHASE_LABELS:
            btn = tk.Button(
                phase_frame,
                text=plabel,
                font=("Segoe UI", 8, "bold"),
                bg="#E2E8F0",
                fg=TEXT_MAIN,
                relief=tk.FLAT,
                padx=7,
                pady=3,
                cursor="hand2",
                command=lambda k=pkey: self.jump_to_phase(k),
            )
            btn.pack(side=tk.LEFT, padx=2)
            self.phase_buttons[pkey] = btn

        # ------------------------------------------------------------------
        # CUERPO PRINCIPAL: IZQUIERDA (GRAFO) + DERECHA (PYTHON + TABLAS)
        # ------------------------------------------------------------------
        main_pane = tk.PanedWindow(self, orient=tk.HORIZONTAL, bg=BG_APP, sashwidth=6, relief=tk.FLAT)
        main_pane.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        # Panel Izquierdo: Grafo interactivo + Barra resumen inferior
        left_card = tk.Frame(main_pane, bg=BG_CARD, highlightthickness=1, highlightbackground=BORDER)
        main_pane.add(left_card, minsize=580, stretch="always")

        # Encabezado del grafo
        graph_hdr = tk.Frame(left_card, bg=BG_CARD)
        graph_hdr.pack(fill=tk.X, padx=12, pady=(10, 4))
        self.step_title_lbl = tk.Label(
            graph_hdr, text="", bg=BG_CARD, fg=TEXT_MAIN, font=("Segoe UI", 12, "bold"), anchor="w"
        )
        self.step_title_lbl.pack(fill=tk.X)
        self.step_expl_lbl = tk.Label(
            graph_hdr, text="", bg=BG_CARD, fg=TEXT_MUTED, font=("Segoe UI", 10),
            justify=tk.LEFT, anchor="w", wraplength=680
        )
        self.step_expl_lbl.pack(fill=tk.X, pady=(2, 0))

        # Canvas del grafo
        self.canvas = tk.Canvas(left_card, bg=BG_CANVAS, highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=10, pady=6)
        self.canvas.bind("<Configure>", lambda _e: self._render_graph())

        # Leyenda y KPIs en la parte inferior del panel izquierdo
        hud_frame = tk.Frame(left_card, bg="#F8FAFC", highlightthickness=1, highlightbackground=BORDER)
        hud_frame.pack(fill=tk.X, padx=10, pady=(0, 10))

        self.legend_lbl = tk.Label(
            hud_frame,
            text=(
                "Leyenda:  ● Depósito (A)   ● Impar / Entrada+   ● Salida+   "
                "--- Calle duplicada   ━━ Recolección   --- Repetido   🚛 Camión"
            ),
            bg="#F8FAFC", fg=TEXT_MUTED, font=("Segoe UI", 9), anchor="w"
        )
        self.legend_lbl.pack(fill=tk.X, padx=10, pady=(5, 2))

        self.kpi_lbl = tk.Label(
            hud_frame, text="", bg="#F8FAFC", fg=TEXT_MAIN, font=("Consolas", 9, "bold"), anchor="w"
        )
        self.kpi_lbl.pack(fill=tk.X, padx=10, pady=(0, 6))

        # Panel Derecho: Código Python + Variables + Tabla dinámica
        right_card = tk.Frame(main_pane, bg=BG_CARD, highlightthickness=1, highlightbackground=BORDER)
        main_pane.add(right_card, minsize=430, stretch="never")

        # 1) Código Python en ejecución
        tk.Label(
            right_card, text="Código Python en ejecución (Apéndice A)",
            bg=BG_CARD, fg=TEXT_MAIN, font=("Segoe UI", 10, "bold"), anchor="w"
        ).pack(fill=tk.X, padx=12, pady=(10, 4))

        self.code_text = tk.Text(
            right_card, height=6, bg="#0F172A", fg="#E2E8F0", font=("Consolas", 10),
            relief=tk.FLAT, padx=10, pady=8, wrap=tk.NONE, state=tk.DISABLED
        )
        self.code_text.pack(fill=tk.X, padx=12)
        self.code_text.tag_configure("active_line", background="#1E3A8A", foreground="#FDE047")
        self.code_text.tag_configure("comment", foreground="#94A3B8")

        # 2) Variables en vivo
        tk.Label(
            right_card, text="Estado de variables en memoria",
            bg=BG_CARD, fg=TEXT_MAIN, font=("Segoe UI", 10, "bold"), anchor="w"
        ).pack(fill=tk.X, padx=12, pady=(10, 4))

        self.vars_frame = tk.Frame(right_card, bg="#F8FAFC", highlightthickness=1, highlightbackground=BORDER)
        self.vars_frame.pack(fill=tk.X, padx=12)
        self.vars_text = tk.Text(
            self.vars_frame, height=5, bg="#F8FAFC", fg=TEXT_MAIN, font=("Consolas", 9),
            relief=tk.FLAT, padx=8, pady=6, wrap=tk.WORD, state=tk.DISABLED
        )
        self.vars_text.pack(fill=tk.X)

        # 3) Tabla dinámica (Grados / Dijkstra / Emparejamientos / Tabla C2)
        self.table_title_lbl = tk.Label(
            right_card, text="Datos del paso actual",
            bg=BG_CARD, fg=TEXT_MAIN, font=("Segoe UI", 10, "bold"), anchor="w"
        )
        self.table_title_lbl.pack(fill=tk.X, padx=12, pady=(10, 4))

        table_container = tk.Frame(right_card, bg=BG_CARD)
        table_container.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 12))

        self.tree = ttk.Treeview(table_container, show="headings", selectmode="browse")
        vsb = ttk.Scrollbar(table_container, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)

    # ----------------------------------------------------------------------
    # CARGA DE ESCENARIO Y NAVEGACIÓN DE PASOS
    # ----------------------------------------------------------------------
    def _on_scenario_combo(self, _event: tk.Event) -> None:
        self._load_scenario()

    def _load_scenario(self) -> None:
        self._stop_playback()
        sid = self.scenario_var.get().split(":")[0].strip()
        if sid not in SCENARIOS:
            sid = "S0"
        strategy = self.strategy_var.get()
        self.result = solve_scenario(sid, strategy=strategy)
        self.steps = self.result["steps"]
        self.current_idx = 0
        self.truck_anim_progress = 1.0
        self._update_view(animate_truck=False)

    def reset_sim(self) -> None:
        self._stop_playback()
        self.current_idx = 0
        self.truck_anim_progress = 1.0
        self._update_view(animate_truck=False)

    def prev_step(self) -> None:
        self._stop_playback()
        if self.current_idx > 0:
            self.current_idx -= 1
            self.truck_anim_progress = 1.0
            self._update_view(animate_truck=False)

    def next_step(self) -> None:
        self._stop_playback()
        if self.current_idx < len(self.steps) - 1:
            self.current_idx += 1
            step = self.steps[self.current_idx]
            self._update_view(animate_truck=(step.phase == "truck"))

    def jump_to_phase(self, phase_key: str) -> None:
        self._stop_playback()
        for idx, s in enumerate(self.steps):
            if s.phase == phase_key:
                self.current_idx = idx
                self.truck_anim_progress = 1.0
                self._update_view(animate_truck=(s.phase == "truck"))
                return

    def toggle_play(self) -> None:
        if self.is_playing:
            self._stop_playback()
        else:
            if self.current_idx >= len(self.steps) - 1:
                self.current_idx = 0
            self.is_playing = True
            self.btn_play.configure(text="⏸ Pausar")
            self._schedule_next_auto()

    def _stop_playback(self) -> None:
        self.is_playing = False
        self.btn_play.configure(text="▶ Reproducir")
        if self.play_after_id is not None:
            self.after_cancel(self.play_after_id)
            self.play_after_id = None
        if self.truck_anim_after_id is not None:
            self.after_cancel(self.truck_anim_after_id)
            self.truck_anim_after_id = None

    def _schedule_next_auto(self) -> None:
        if not self.is_playing:
            return
        if self.current_idx >= len(self.steps) - 1:
            self._stop_playback()
            return
        step = self.steps[self.current_idx]
        # Más tiempo en fases teóricas para leer, más ágil en tramos del camión
        base_ms = 900 if step.phase == "truck" else 1600
        delay = max(250, int(base_ms / max(0.3, self.speed_var.get())))
        self.play_after_id = self.after(delay, self._auto_advance)

    def _auto_advance(self) -> None:
        if not self.is_playing:
            return
        if self.current_idx < len(self.steps) - 1:
            self.current_idx += 1
            step = self.steps[self.current_idx]
            self._update_view(animate_truck=(step.phase == "truck"))
            self._schedule_next_auto()
        else:
            self._stop_playback()

    # ----------------------------------------------------------------------
    # ACTUALIZACIÓN DE PANELES Y ANIMACIÓN
    # ----------------------------------------------------------------------
    def _update_view(self, animate_truck: bool = False) -> None:
        step = self.steps[self.current_idx]
        total_steps = len(self.steps)

        self.step_counter_lbl.configure(text=f"Paso {self.current_idx + 1} / {total_steps}")
        self.step_title_lbl.configure(text=step.title)
        self.step_expl_lbl.configure(text=step.explanation)

        # Actualizar botones de fase
        for pkey, btn in self.phase_buttons.items():
            if pkey == step.phase:
                btn.configure(bg=COLOR_PRIMARY, fg="#FFFFFF")
            else:
                btn.configure(bg="#E2E8F0", fg=TEXT_MAIN)

        # KPIs del escenario
        res = self.result
        strat_txt = "Óptimo" if self.strategy_var.get() == "optimal" else "Voraz"
        self.kpi_lbl.configure(
            text=(
                f"{res['scenario_id']} ({strat_txt})  |  Calles fijas: {res['total_streets']} m  |  "
                f"Repetido: {res['chosen_cost']} m ({res['pct_repeat']}%)  |  "
                f"Ruta total: {res['total_length']} m  |  "
                f"Comparativa -> Óptimo: {res['opt_cost']} m | Voraz: {res['greedy_cost']} m | Azar: {res['random_avg']} m"
            )
        )

        # Código Python
        self._render_code_box(step.snippet_key, step.active_line)

        # Variables
        self.vars_text.configure(state=tk.NORMAL)
        self.vars_text.delete("1.0", tk.END)
        for k, v in step.variables.items():
            self.vars_text.insert(tk.END, f"{k:<22}: {v}\n")
        self.vars_text.configure(state=tk.DISABLED)

        # Tabla dinámica
        self._render_table(step)

        # Grafo (con animación suave del camión si corresponde)
        if self.truck_anim_after_id is not None:
            self.after_cancel(self.truck_anim_after_id)
            self.truck_anim_after_id = None

        if animate_truck and step.truck_segment is not None:
            self.truck_anim_progress = 0.0
            self._animate_truck_step()
        else:
            self.truck_anim_progress = 1.0
            self._render_graph()

    def _animate_truck_step(self) -> None:
        self._render_graph()
        if self.truck_anim_progress < 1.0:
            step_inc = 0.08 * max(0.4, self.speed_var.get())
            self.truck_anim_progress = min(1.0, self.truck_anim_progress + step_inc)
            self.truck_anim_after_id = self.after(28, self._animate_truck_step)

    def _render_code_box(self, snippet_key: str, active_line: int) -> None:
        lines = PYTHON_SNIPPETS.get(snippet_key, [])
        self.code_text.configure(state=tk.NORMAL)
        self.code_text.delete("1.0", tk.END)
        for idx, line in enumerate(lines):
            prefix = "► " if idx == active_line else "  "
            start_pos = self.code_text.index(tk.END)
            self.code_text.insert(tk.END, f"{prefix}{line}\n")
            end_pos = self.code_text.index(f"{start_pos} lineend")
            if idx == active_line:
                self.code_text.tag_add("active_line", start_pos, end_pos)
            elif line.strip().startswith("#"):
                self.code_text.tag_add("comment", start_pos, end_pos)
        self.code_text.configure(state=tk.DISABLED)

    def _render_table(self, step: SimulationStep) -> None:
        self.table_title_lbl.configure(text=step.table_title or "Ruta / Datos del paso")
        self.tree.delete(*self.tree.get_children())

        if not step.table_headers:
            # Mostrar la ruta textual si existe (p. ej. en Hierholzer)
            self.tree["columns"] = ("Paso", "Detalle")
            self.tree.heading("Paso", text="Elemento")
            self.tree.heading("Detalle", text="Valor")
            self.tree.column("Paso", width=110, anchor="w")
            self.tree.column("Detalle", width=310, anchor="w")
            if step.route_so_far:
                self.tree.insert("", tk.END, values=("Secuencia", "-".join(step.route_so_far)))
                self.tree.insert("", tk.END, values=("Tramos", str(max(0, len(step.route_so_far) - 1))))
            else:
                self.tree.insert("", tk.END, values=("Info", self.result["config"]["description"]))
            return

        cols = step.table_headers
        self.tree["columns"] = cols
        for col in cols:
            self.tree.heading(col, text=col)
            w = 55 if col in ("N.º", "Paso", "m", "Acum.", "Grado") else 115
            if col in ("Parejas (distancia)", "Actualiza", "Camino mínimo"):
                w = 185
            self.tree.column(col, width=w, anchor="center" if w <= 70 else "w")

        last_iid = None
        for idx, row in enumerate(step.table_rows):
            iid = self.tree.insert("", tk.END, values=row)
            if step.table_highlight_row is not None and idx == step.table_highlight_row:
                last_iid = iid

        if last_iid is not None:
            self.tree.selection_set(last_iid)
            self.tree.see(last_iid)

    # ----------------------------------------------------------------------
    # RENDERIZADO VECTORIAL DEL GRAFO EN CANVAS
    # ----------------------------------------------------------------------
    def _compute_positions(self) -> Dict[str, Tuple[float, float]]:
        w = max(self.canvas.winfo_width(), 400)
        h = max(self.canvas.winfo_height(), 300)
        pad_x = 85
        pad_y = 75
        usable_w = w - 2 * pad_x
        usable_h = h - 2 * pad_y
        pos: Dict[str, Tuple[float, float]] = {}
        for node, (col, row) in NODE_COORDS.items():
            x = pad_x + (col / 3.0) * usable_w
            y = pad_y + (row / 2.0) * usable_h
            pos[node] = (x, y)
        return pos

    def _draw_curved_edge(
        self, x1: float, y1: float, x2: float, y2: float,
        offset: float, color: str, width: int, dash: Optional[Tuple[int, int]] = None,
        arrow: bool = False
    ) -> Tuple[float, float]:
        dx, dy = x2 - x1, y2 - y1
        dist = math.hypot(dx, dy) or 1.0
        nx_v, ny_v = -dy / dist, dx / dist
        mx, my = (x1 + x2) / 2.0 + nx_v * offset, (y1 + y2) / 2.0 + ny_v * offset

        # Recortar un poco los extremos cuando hay flecha para no quedar oculta bajo el nodo
        shrink = 21.0 if arrow else 0.0
        ux, uy = dx / dist, dy / dist
        sx1, sy1 = x1 + ux * shrink * 0.5, y1 + uy * shrink * 0.5
        sx2, sy2 = x2 - ux * shrink, y2 - uy * shrink

        kwargs: Dict[str, Any] = {
            "fill": color, "width": width, "smooth": True, "splinesteps": 24
        }
        if dash:
            kwargs["dash"] = dash
        if arrow:
            kwargs["arrow"] = tk.LAST
            kwargs["arrowshape"] = (10, 12, 5)
        self.canvas.create_line(sx1, sy1, mx, my, sx2, sy2, **kwargs)
        return mx, my

    def _render_graph(self) -> None:
        if not self.steps:
            return
        self.canvas.delete("all")
        pos = self._compute_positions()
        self.node_positions = pos
        step = self.steps[self.current_idx]
        directed: bool = self.result["directed"]
        edges: List[Tuple[str, str, int]] = self.result["edges"]

        # Etiquetas sutiles de vías (Calle 1, 2, 3 y Jr. 1..4)
        self._draw_street_headers(pos)

        # Contar multiplicidad de aristas base (para S2 Calle 2 doble vereda)
        base_seen: Dict[Tuple[str, str], int] = {}
        for u, v, w in edges:
            key = (u, v) if directed else tuple(sorted((u, v)))
            count = base_seen.get(key, 0)
            base_seen[key] = count + 1
            x1, y1 = pos[u]
            x2, y2 = pos[v]

            # Color en fase truck si ya fue recorrido
            edge_color = COLOR_STREET
            edge_width = 3
            if step.phase == "truck":
                tc_key = (u, v) if directed else tuple(sorted((u, v)))
                t_count = step.traversed_counts.get((tc_key[0], tc_key[1]), 0)
                if t_count >= 1:
                    edge_color = COLOR_SUCCESS
                    edge_width = 4

            if count == 0:
                if directed:
                    self._draw_curved_edge(x1, y1, x2, y2, offset=0.0, color=edge_color, width=edge_width, arrow=True)
                else:
                    self.canvas.create_line(x1, y1, x2, y2, fill=edge_color, width=edge_width)
                # Etiqueta de longitud
                mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                if {u, v} == {"F", "K"}:
                    mx += 16
                    my -= 10
                self._draw_weight_pill(mx, my, f"{w}")
            else:
                # Segunda vereda de Calle 2 en S2 (línea paralela desplazada)
                self._draw_curved_edge(x1, y1, x2, y2, offset=11.0, color="#0284C7", width=3)

        # Resaltados de emparejamiento (Fase 4)
        for u, v, style in step.highlight_edges:
            x1, y1 = pos[u]
            x2, y2 = pos[v]
            self._draw_curved_edge(
                x1, y1, x2, y2, offset=-14.0, color=COLOR_PURPLE, width=4,
                dash=(7, 4), arrow=directed
            )

        # Aristas duplicadas (Fases 5, 6, 7) -> líneas rojas punteadas curvas (como Fig. 4 y 5)
        dup_offset_seen: Dict[Tuple[str, ...], int] = {}
        for u, v, _w in step.extra_edges_visible:
            key = (u, v) if directed else tuple(sorted((u, v)))
            idx_dup = dup_offset_seen.get(key, 0)
            dup_offset_seen[key] = idx_dup + 1
            x1, y1 = pos[u]
            x2, y2 = pos[v]
            offset = -16.0 - idx_dup * 12.0
            is_traversed_twice = False
            if step.phase == "truck":
                tc_key = (u, v) if directed else tuple(sorted((u, v)))
                req = base_seen.get(tc_key, 1)
                if step.traversed_counts.get((tc_key[0], tc_key[1]), 0) > req:
                    is_traversed_twice = True
            col = COLOR_DANGER if (step.phase != "truck" or is_traversed_twice) else "#FCA5A5"
            self._draw_curved_edge(
                x1, y1, x2, y2, offset=offset, color=col, width=3, dash=(6, 4), arrow=directed
            )

        # Ciclos de Hierholzer (Fase 6)
        if step.phase == "hierholzer":
            for i, (u, v) in enumerate(step.cycle_1_edges):
                x1, y1 = pos[u]
                x2, y2 = pos[v]
                self._draw_curved_edge(x1, y1, x2, y2, offset=8.0, color=COLOR_PRIMARY, width=3, arrow=True)
            for i, (u, v) in enumerate(step.cycle_2_edges):
                x1, y1 = pos[u]
                x2, y2 = pos[v]
                self._draw_curved_edge(x1, y1, x2, y2, offset=-10.0, color=COLOR_ORANGE, width=4, arrow=True)

        # Tramo actual del camión y vehículo animado (Fase 7)
        if step.phase == "truck" and step.truck_segment is not None:
            u, v, is_repeat, seg_len, _cum = step.truck_segment
            x1, y1 = pos[u]
            x2, y2 = pos[v]
            seg_col = COLOR_DANGER if is_repeat else "#059669"
            self._draw_curved_edge(
                x1, y1, x2, y2,
                offset=(-16.0 if is_repeat else 0.0),
                color=seg_col, width=5, dash=((6, 4) if is_repeat else None), arrow=True
            )
            # Posición interpolada del camión
            t = self.truck_anim_progress
            if is_repeat:
                # Seguir curva suave aproximada en parábola cuadrática
                dx, dy = x2 - x1, y2 - y1
                dist = math.hypot(dx, dy) or 1.0
                nx_v, ny_v = -dy / dist, dx / dist
                cx, cy = (x1 + x2) / 2.0 + nx_v * (-16.0), (y1 + y2) / 2.0 + ny_v * (-16.0)
                tx = (1 - t) ** 2 * x1 + 2 * (1 - t) * t * cx + t ** 2 * x2
                ty = (1 - t) ** 2 * y1 + 2 * (1 - t) * t * cy + t ** 2 * y2
            else:
                tx = x1 + (x2 - x1) * t
                ty = y1 + (y2 - y1) * t
            self._draw_truck_icon(tx, ty, is_repeat)

        # Dibujar los 12 vértices encima de las aristas
        for node, (x, y) in pos.items():
            role = step.highlight_nodes.get(node, "default")
            badge = step.node_badges.get(node, "")
            self._draw_node(node, x, y, role, badge)

    def _draw_street_headers(self, pos: Dict[str, Tuple[float, float]]) -> None:
        # Calles horizontales a la izquierda
        for row_node, label in [("A", "Calle 1"), ("E", "Calle 2"), ("I", "Calle 3")]:
            x, y = pos[row_node]
            self.canvas.create_text(
                x - 52, y, text=label, fill="#94A3B8", font=("Segoe UI", 9, "bold"), anchor="center"
            )
        # Jirones verticales arriba
        for col_node, label in [("A", "Jr. 1"), ("B", "Jr. 2"), ("C", "Jr. 3"), ("D", "Jr. 4")]:
            x, y = pos[col_node]
            self.canvas.create_text(
                x, y - 42, text=label, fill="#94A3B8", font=("Segoe UI", 9, "bold"), anchor="center"
            )
        # Depósito label
        ax, ay = pos["A"]
        self.canvas.create_text(
            ax - 28, ay - 28, text="DEPÓSITO", fill=COLOR_SUCCESS, font=("Segoe UI", 8, "bold")
        )

    def _draw_weight_pill(self, x: float, y: float, text: str) -> None:
        self.canvas.create_rectangle(
            x - 14, y - 9, x + 14, y + 9, fill="#FFFFFF", outline="#E2E8F0", width=1
        )
        self.canvas.create_text(x, y, text=text, fill=TEXT_MAIN, font=("Segoe UI", 9, "bold"))

    def _draw_node(self, label: str, x: float, y: float, role: str, badge: str) -> None:
        r = 18
        palette = {
            "default": ("#FFFFFF", "#334155", TEXT_MAIN),
            "depot": ("#DCFCE7", "#15803D", "#14532D"),
            "even": ("#ECFDF5", "#16A34A", "#14532D"),
            "odd": ("#FEE2E2", "#DC2626", "#7F1D1D"),
            "supply_out": ("#DBEAFE", "#2563EB", "#1E3A8A"),
            "active": ("#FEF3C7", "#D97706", "#78350F"),
            "fixed": ("#DCFCE7", "#16A34A", "#14532D"),
            "frontier": ("#E0F2FE", "#0284C7", "#0C4A6E"),
            "truck_from": ("#E2E8F0", "#475569", TEXT_MAIN),
        }
        fill_c, stroke_c, txt_c = palette.get(role, palette["default"])
        if role in ("active", "odd"):
            self.canvas.create_oval(
                x - r - 4, y - r - 4, x + r + 4, y + r + 4, outline=stroke_c, width=2, dash=(3, 2)
            )
        self.canvas.create_oval(x - r, y - r, x + r, y + r, fill=fill_c, outline=stroke_c, width=2.5)
        self.canvas.create_text(x, y, text=label, fill=txt_c, font=("Segoe UI", 11, "bold"))

        if badge:
            by = y + r + 13
            bx = x
            bw = max(24, len(badge) * 6.5 + 8)
            self.canvas.create_rectangle(
                bx - bw / 2, by - 9, bx + bw / 2, by + 9,
                fill="#0F172A", outline=""
            )
            self.canvas.create_text(bx, by, text=badge, fill="#F8FAFC", font=("Consolas", 8, "bold"))

    def _draw_truck_icon(self, x: float, y: float, is_repeat: bool) -> None:
        bg = COLOR_DANGER if is_repeat else COLOR_SUCCESS
        self.canvas.create_oval(x - 16, y - 16, x + 16, y + 16, fill=bg, outline="#FFFFFF", width=2.5)
        # Silueta simple de camión en Canvas (cuerpo + cabina + ruedas)
        self.canvas.create_rectangle(x - 9, y - 6, x + 3, y + 3, fill="#FFFFFF", outline="")
        self.canvas.create_rectangle(x + 3, y - 3, x + 9, y + 3, fill="#FEF08A", outline="")
        self.canvas.create_oval(x - 7, y + 2, x - 3, y + 6, fill="#0F172A", outline="")
        self.canvas.create_oval(x + 4, y + 2, x + 8, y + 6, fill="#0F172A", outline="")

    # ----------------------------------------------------------------------
    # VENTANA COMPARATIVA DE ESCENARIOS S0-S3 (TABLA 6)
    # ----------------------------------------------------------------------
    def _open_comparison_window(self) -> None:
        win = tk.Toplevel(self)
        win.title("Comparación de Escenarios S0–S3 y Estrategias (Tabla 6)")
        win.geometry("820x520")
        win.configure(bg=BG_APP)

        data = [solve_scenario(sid, "optimal") for sid in ("S0", "S1", "S2", "S3")]

        tk.Label(
            win, text="Tabla 6: Comparación de escenarios — Óptimo vs Voraz vs Azar",
            bg=BG_APP, fg=TEXT_MAIN, font=("Segoe UI", 12, "bold")
        ).pack(pady=(12, 6))

        cols = ("Escenario", "Calles (m)", "Impares/Desbal.", "Óptimo Rep.", "Ruta Total", "% Rep.", "Voraz Rep.", "Azar Prom.")
        tv = ttk.Treeview(win, columns=cols, show="headings", height=5)
        for c in cols:
            tv.heading(c, text=c)
            tv.column(c, width=96, anchor="center")
        for r in data:
            tv.insert("", tk.END, values=(
                r["config"]["short"], r["total_streets"], r["odd_count"],
                r["opt_cost"], r["total_length"], f"{r['pct_repeat']}%",
                r["greedy_cost"], r["random_avg"]
            ))
        tv.pack(fill=tk.X, padx=14, pady=6)

        # Gráfico de barras comparativo de recorrido repetido
        chart = tk.Canvas(win, bg=BG_CARD, height=290, highlightthickness=1, highlightbackground=BORDER)
        chart.pack(fill=tk.BOTH, expand=True, padx=14, pady=(6, 14))
        win.update_idletasks()

        cw = max(chart.winfo_width(), 760)
        ch = max(chart.winfo_height(), 280)
        pad_l, pad_r, pad_t, pad_b = 60, 30, 40, 45
        max_val = 1200.0
        chart.create_text(cw / 2, 18, text="Recorrido repetido (m) según estrategia — Menor es mejor",
                          fill=TEXT_MAIN, font=("Segoe UI", 10, "bold"))

        # Eje Y
        for val in (0, 300, 600, 900, 1200):
            yy = ch - pad_b - (val / max_val) * (ch - pad_t - pad_b)
            chart.create_line(pad_l, yy, cw - pad_r, yy, fill="#E2E8F0")
            chart.create_text(pad_l - 8, yy, text=f"{val}m", fill=TEXT_MUTED, font=("Segoe UI", 8), anchor="e")

        group_w = (cw - pad_l - pad_r) / 4.0
        bar_w = 28
        colors = [COLOR_PRIMARY, COLOR_WARNING, COLOR_DANGER]
        labels = ["Óptimo", "Voraz", "Azar (prom.)"]

        for i, r in enumerate(data):
            gx = pad_l + i * group_w + group_w / 2.0
            vals = [r["opt_cost"], r["greedy_cost"], r["random_avg"]]
            for j, v in enumerate(vals):
                bx = gx + (j - 1) * (bar_w + 4)
                bh = (v / max_val) * (ch - pad_t - pad_b)
                by1 = ch - pad_b - bh
                by2 = ch - pad_b
                chart.create_rectangle(bx - bar_w / 2, by1, bx + bar_w / 2, by2, fill=colors[j], outline="")
                chart.create_text(bx, by1 - 8, text=str(v), fill=TEXT_MAIN, font=("Segoe UI", 8, "bold"))
            chart.create_text(gx, ch - pad_b + 16, text=r["config"]["short"], fill=TEXT_MAIN, font=("Segoe UI", 9, "bold"))

        # Leyenda del gráfico
        lx = cw - 270
        for idx_l, (col, lbl) in enumerate(zip(colors, labels)):
            chart.create_rectangle(lx + idx_l * 85, 34, lx + idx_l * 85 + 12, 46, fill=col, outline="")
            chart.create_text(lx + idx_l * 85 + 16, 40, text=lbl, fill=TEXT_MAIN, font=("Segoe UI", 9), anchor="w")

    # ----------------------------------------------------------------------
    # VENTANA DE SIMULACIÓN MONTE CARLO (N=2000)
    # ----------------------------------------------------------------------
    def _open_montecarlo_window(self) -> None:
        win = tk.Toplevel(self)
        win.title("Simulación de Robustez ante Errores de Medición (Monte Carlo N=2000)")
        win.geometry("760x500")
        win.configure(bg=BG_APP)

        tk.Label(
            win,
            text="Validación: 2000 réplicas con error aleatorio uniforme por cuadra (±5 m y ±10 m)",
            bg=BG_APP, fg=TEXT_MAIN, font=("Segoe UI", 11, "bold")
        ).pack(pady=(12, 6))

        prog_var = tk.DoubleVar(value=0.0)
        prog = ttk.Progressbar(win, variable=prog_var, maximum=100, length=500)
        prog.pack(pady=4)

        status_lbl = tk.Label(win, text="Ejecutando simulación en Python...", bg=BG_APP, fg=COLOR_PRIMARY, font=("Segoe UI", 10, "bold"))
        status_lbl.pack(pady=4)

        canvas_mc = tk.Canvas(win, bg=BG_CARD, highlightthickness=1, highlightbackground=BORDER)
        canvas_mc.pack(fill=tk.BOTH, expand=True, padx=14, pady=12)

        q: queue.Queue = queue.Queue()

        def worker() -> None:
            def on_prog(done: int, total: int) -> None:
                q.put(("progress", 100.0 * done / total))

            res = run_monte_carlo(n_trials=2000, seed=1, progress_cb=on_prog)
            q.put(("done", res))

        def poll_queue() -> None:
            if not win.winfo_exists():
                return
            try:
                while True:
                    kind, payload = q.get_nowait()
                    if kind == "progress":
                        prog_var.set(payload)
                    elif kind == "done":
                        render_mc_results(payload)
                        return
            except queue.Empty:
                pass
            win.after(40, poll_queue)

        def render_mc_results(res: Dict[int, Dict[str, Any]]) -> None:
            if not win.winfo_exists():
                return
            prog_var.set(100.0)
            r5, r10 = res[5], res[10]
            status_lbl.configure(
                text=(
                    f"±5 m: {r5['pct_optimal']}% igual al óptimo base (repetido {r5['min_rep']:.0f}–{r5['max_rep']:.0f} m)   |   "
                    f"±10 m: {r10['pct_optimal']}% igual al óptimo base (repetido {r10['min_rep']:.0f}–{r10['max_rep']:.0f} m)"
                ),
                fg=COLOR_SUCCESS,
            )
            canvas_mc.delete("all")
            cw = max(canvas_mc.winfo_width(), 720)
            ch = max(canvas_mc.winfo_height(), 340)

            # Dos histogramas lado a lado
            for idx_e, (err, col) in enumerate([(5, COLOR_PRIMARY), (10, COLOR_ORANGE)]):
                data_list = res[err]["repetidos"]
                x0 = 25 + idx_e * (cw / 2)
                x1 = (idx_e + 1) * (cw / 2) - 20
                y0, y1 = 42, ch - 42

                canvas_mc.create_text(
                    (x0 + x1) / 2, 20,
                    text=f"Error ±{err} m — {res[err]['pct_optimal']}% coincide con el óptimo base",
                    fill=TEXT_MAIN, font=("Segoe UI", 10, "bold")
                )

                lo, hi = 440.0, 520.0
                bins = 16
                bw = (hi - lo) / bins
                counts = [0] * bins
                for val in data_list:
                    bi = min(bins - 1, max(0, int((val - lo) / bw)))
                    counts[bi] += 1
                max_c = max(counts) or 1

                px_w = (x1 - x0) / bins
                for b_i, c in enumerate(counts):
                    bx1 = x0 + b_i * px_w + 1
                    bx2 = x0 + (b_i + 1) * px_w - 1
                    bh = (c / max_c) * (y1 - y0)
                    canvas_mc.create_rectangle(bx1, y1 - bh, bx2, y1, fill=col, outline="")

                # Línea vertical en 490 m (óptimo nominal)
                x_490 = x0 + ((490.0 - lo) / (hi - lo)) * (x1 - x0)
                canvas_mc.create_line(x_490, y0, x_490, y1, fill=COLOR_DANGER, width=2, dash=(4, 3))
                canvas_mc.create_text(x_490, y0 - 8, text="490m", fill=COLOR_DANGER, font=("Segoe UI", 8, "bold"))

                for tick in (440, 460, 480, 500, 520):
                    tx = x0 + ((tick - lo) / (hi - lo)) * (x1 - x0)
                    canvas_mc.create_text(tx, y1 + 14, text=str(tick), fill=TEXT_MUTED, font=("Segoe UI", 8))

        threading.Thread(target=worker, daemon=True).start()
        win.after(40, poll_queue)


if __name__ == "__main__":
    app = CarteroVisualApp()
    app.mainloop()
