"""
Modelo matemático y generador de pasos de ejecución para la simulación visual
del Problema del Cartero Chino aplicado a la recolección de residuos sólidos.

Basado fielmente en:
Anaya Mancco, L. G., & Salvatierra Carrera, J. E. (2026).
"Modelización de rutas de recolección de residuos sólidos con grafos:
una aplicación del problema del cartero chino" (UNSCH, MA-284).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import itertools
import random
from typing import Any, Callable, Dict, List, Optional, Tuple

import networkx as nx


# Coordenadas lógicas en la cuadrícula (col, row) para visualización fiel a las Figuras 3-6
NODE_COORDS: Dict[str, Tuple[int, int]] = {
    "A": (0, 0), "B": (1, 0), "C": (2, 0), "D": (3, 0),
    "E": (0, 1), "F": (1, 1), "G": (2, 1), "H": (3, 1),
    "I": (0, 2), "J": (1, 2), "K": (2, 2), "L": (3, 2),
}

# Nombre de vía para cada par de nodos (no dirigido)
STREET_NAMES: Dict[Tuple[str, str], str] = {
    ("A", "B"): "Calle 1", ("B", "C"): "Calle 1", ("C", "D"): "Calle 1",
    ("E", "F"): "Calle 2", ("F", "G"): "Calle 2", ("G", "H"): "Calle 2",
    ("I", "J"): "Calle 3", ("J", "K"): "Calle 3", ("K", "L"): "Calle 3",
    ("A", "E"): "Jr. 1", ("E", "I"): "Jr. 1",
    ("B", "F"): "Jr. 2", ("F", "J"): "Jr. 2",
    ("C", "G"): "Jr. 3", ("G", "K"): "Jr. 3",
    ("D", "H"): "Jr. 4", ("H", "L"): "Jr. 4",
    ("F", "K"): "Pasaje",
}


def get_street_name(u: str, v: str) -> str:
    return STREET_NAMES.get((u, v)) or STREET_NAMES.get((v, u)) or f"{u}-{v}"


BASE_EDGES: List[Tuple[str, str, int]] = [
    ("A", "B", 110), ("B", "C", 95), ("C", "D", 120),
    ("E", "F", 110), ("F", "G", 95), ("G", "H", 120),
    ("I", "J", 110), ("J", "K", 95), ("K", "L", 120),
    ("A", "E", 85), ("E", "I", 90),
    ("B", "F", 85), ("F", "J", 90),
    ("C", "G", 85), ("G", "K", 90),
    ("D", "H", 85), ("H", "L", 90),
    ("F", "K", 130),  # Pasaje diagonal
]

S3_ARCS: List[Tuple[str, str, int]] = [
    ("A", "B", 110), ("B", "C", 95), ("C", "D", 120),   # Calle 1: oeste a este
    ("E", "F", 110), ("F", "G", 95), ("G", "H", 120),   # Calle 2: oeste a este
    ("L", "K", 120), ("K", "J", 95), ("J", "I", 110),   # Calle 3: este a oeste
    ("I", "E", 90), ("E", "A", 85),                     # Jr. 1: sur a norte
    ("J", "F", 90), ("F", "B", 85),                     # Jr. 2: sur a norte
    ("C", "G", 85), ("G", "K", 90),                     # Jr. 3: norte a sur
    ("D", "H", 85), ("H", "L", 90),                     # Jr. 4: norte a sur
    ("K", "F", 130),                                    # Pasaje: K -> F
]


SCENARIOS: Dict[str, Dict[str, Any]] = {
    "S0": {
        "id": "S0",
        "name": "S0: Caso base (doble sentido)",
        "short": "S0: Caso base",
        "directed": False,
        "description": (
            "Zona residencial de 6 manzanas (12 esquinas, 18 calles de doble sentido "
            "incluyendo el pasaje diagonal F-K). Total de calles: 1805 m."
        ),
        "edges": list(BASE_EDGES),
    },
    "S1": {
        "id": "S1",
        "name": "S1: Sin pasaje diagonal",
        "short": "S1: Sin pasaje",
        "directed": False,
        "description": (
            "Se cierra el pasaje diagonal F-K (p. ej. por obras). Quedan 17 tramos (1675 m). "
            "F pasa a grado par (4) y K se vuelve impar (3)."
        ),
        "edges": [e for e in BASE_EDGES if not ({e[0], e[1]} == {"F", "K"})],
    },
    "S2": {
        "id": "S2",
        "name": "S2: Calle 2 como avenida (2 veredas)",
        "short": "S2: Avenida",
        "directed": False,
        "description": (
            "La Calle 2 (E-F, F-G, G-H) es una avenida ancha: cada vereda se recorre por "
            "separado (tramos contados dos veces). Total: 21 tramos, 2130 m."
        ),
        "edges": list(BASE_EDGES) + [("E", "F", 110), ("F", "G", 95), ("G", "H", 120)],
    },
    "S3": {
        "id": "S3",
        "name": "S3: Calles de un solo sentido",
        "short": "S3: Un solo sentido",
        "directed": True,
        "description": (
            "Todas las calles tienen sentido único (grafo dirigido, 18 arcos, 1805 m). "
            "Se requiere igualar entradas y salidas en cada esquina."
        ),
        "edges": list(S3_ARCS),
    },
}


# Fragmentos reales de Python (estilo Apéndice A) mostrados durante la simulación
PYTHON_SNIPPETS: Dict[str, List[str]] = {
    "init": [
        "G = nx.MultiGraph()  # o nx.DiGraph() en S3",
        "G.add_weighted_edges_from(edges)",
        "total = sum(w for *_, w in edges)",
    ],
    "degrees": [
        "# Paso 1: Identificar esquinas impares (o desbalanceadas en S3)",
        "odd = sorted(v for v, d in G.degree() if d % 2)",
        "# En S3: demand = out_degree(v) - in_degree(v)",
    ],
    "dijkstra": [
        "# Paso 2: Distancia más corta entre pares impares (Dijkstra)",
        "dist = dict(nx.all_pairs_dijkstra_path_length(G))",
        "paths = dict(nx.all_pairs_dijkstra_path(G))",
    ],
    "matching": [
        "# Paso 3: Emparejamiento de costo mínimo (o flujo min_cost_flow)",
        "ranking = sorted((sum(dist[a][b] for a, b in m), m) for m in matchings(odd))",
        "cost, best = ranking[0]  # vs estrategia voraz",
    ],
    "duplicate": [
        "# Paso 4: Repetir las calles de los caminos que unen cada pareja",
        "extra = [edge for a, b in best for edge in zip(paths[a][b], paths[a][b][1:])]",
        "calles = [(u, v) for u, v, _ in edges] + extra",
    ],
    "hierholzer": [
        "# Paso 5: Construir el circuito euleriano (Algoritmo de Hierholzer)",
        "route = ciclo('A')",
        "while not all(usada):",
        "    k = next(j for j, v in enumerate(route) if tiene_libres(v))",
        "    route = route[:k] + ciclo(route[k]) + route[k+1:]",
    ],
    "truck": [
        "# Interpretación: Recorrido del camión recolector desde depósito A",
        "length = sum(weight(u, v) for u, v in zip(route, route[1:]))",
        "print('Longitud:', length, 'm; repetido:', length - total, 'm')",
    ],
}


@dataclass
class SimulationStep:
    """Representa un instante observable de la ejecución del algoritmo en Python."""
    phase: str              # 'init' | 'degrees' | 'dijkstra' | 'matching' | 'duplicate' | 'hierholzer' | 'truck'
    title: str              # Título corto del paso
    explanation: str        # Explicación clara en español para el estudiante
    snippet_key: str        # Clave en PYTHON_SNIPPETS
    active_line: int        # Índice de línea resaltada en el snippet (0-based)
    variables: Dict[str, Any] = field(default_factory=dict)
    highlight_nodes: Dict[str, str] = field(default_factory=dict)   # node -> role/color key
    node_badges: Dict[str, str] = field(default_factory=dict)       # node -> small text label
    highlight_edges: List[Tuple[str, str, str]] = field(default_factory=list)  # (u, v, style)
    extra_edges_visible: List[Tuple[str, str, int]] = field(default_factory=list)
    route_so_far: List[str] = field(default_factory=list)
    cycle_1_edges: List[Tuple[str, str]] = field(default_factory=list)
    cycle_2_edges: List[Tuple[str, str]] = field(default_factory=list)
    truck_segment: Optional[Tuple[str, str, bool, int, int]] = None  # (u, v, is_repeat, seg_len, cum_len)
    traversed_counts: Dict[Tuple[str, str], int] = field(default_factory=dict)
    table_title: str = ""
    table_headers: List[str] = field(default_factory=list)
    table_rows: List[List[str]] = field(default_factory=list)
    table_highlight_row: Optional[int] = None


def matchings(nodes: List[str]):
    """Genera todos los emparejamientos perfectos de una lista de longitud par."""
    if not nodes:
        yield []
        return
    a = nodes[0]
    for i in range(1, len(nodes)):
        rest = nodes[1:i] + nodes[i + 1:]
        for m in matchings(rest):
            yield [(a, nodes[i])] + m


def _dijkstra_trace(
    G: nx.Graph, source: str, directed: bool = False
) -> Tuple[Dict[str, int], Dict[str, List[str]], List[Dict[str, Any]]]:
    """Ejecuta Dijkstra paso a paso desde `source` devolviendo distancias, caminos y traza."""
    dist: Dict[str, float] = {v: float("inf") for v in G.nodes()}
    prev: Dict[str, Optional[str]] = {v: None for v in G.nodes()}
    dist[source] = 0
    fixed: set[str] = set()
    pq: List[Tuple[float, str]] = [(0, source)]
    trace: List[Dict[str, Any]] = []

    while pq:
        d_u, u = heapq.heappop(pq)
        if u in fixed:
            continue
        fixed.add(u)
        updates: List[str] = []

        neighbors = G.successors(u) if directed else G.neighbors(u)
        for v in sorted(neighbors):
            if v in fixed:
                continue
            if G.is_multigraph():
                w = min(data["weight"] for data in G[u][v].values())
            else:
                w = G[u][v]["weight"]
            cand = d_u + w
            if cand < dist[v]:
                dist[v] = cand
                prev[v] = u
                heapq.heappush(pq, (cand, v))
                updates.append(f"{v}={int(cand)}")

        trace.append({
            "step": len(trace) + 1,
            "fixed": u,
            "dist_u": int(d_u),
            "updates": ", ".join(updates) if updates else "sin cambios",
            "snapshot": {k: (int(val) if val < float("inf") else None) for k, val in dist.items()},
            "fixed_set": set(fixed),
        })

    paths: Dict[str, List[str]] = {}
    for target in G.nodes():
        if dist[target] < float("inf"):
            p: List[str] = []
            cur: Optional[str] = target
            while cur is not None:
                p.append(cur)
                cur = prev[cur]
            paths[target] = list(reversed(p))

    return {k: int(v) for k, v in dist.items()}, paths, trace


def _greedy_matching_undirected(
    odd: List[str], dist: Dict[str, Dict[str, int]]
) -> Tuple[int, List[Tuple[str, str]]]:
    """Estrategia voraz: une repetidamente el par disponible con menor distancia."""
    remaining = list(odd)
    chosen: List[Tuple[str, str]] = []
    total_cost = 0
    while remaining:
        best_pair = None
        best_d = float("inf")
        for i in range(len(remaining)):
            for j in range(i + 1, len(remaining)):
                a, b = remaining[i], remaining[j]
                d = dist[a][b]
                if d < best_d:
                    best_d = d
                    best_pair = (a, b)
        assert best_pair is not None
        chosen.append(best_pair)
        total_cost += int(best_d)
        remaining.remove(best_pair[0])
        remaining.remove(best_pair[1])
    return total_cost, chosen


def _greedy_matching_directed(
    supply_nodes: List[str], demand_nodes: List[str], dist: Dict[str, Dict[str, int]]
) -> Tuple[int, List[Tuple[str, str]]]:
    """Estrategia voraz en S3: une pares (entrada de más -> salida de más) de menor distancia."""
    rem_s = list(supply_nodes)
    rem_d = list(demand_nodes)
    chosen: List[Tuple[str, str]] = []
    total_cost = 0
    while rem_s:
        best_pair = None
        best_d = float("inf")
        for s in rem_s:
            for t in rem_d:
                if dist[s][t] < best_d:
                    best_d = dist[s][t]
                    best_pair = (s, t)
        assert best_pair is not None
        chosen.append(best_pair)
        total_cost += int(best_d)
        rem_s.remove(best_pair[0])
        rem_d.remove(best_pair[1])
    return total_cost, chosen


def _build_hierholzer_with_trace(
    calles: List[Tuple[str, str, int]], directed: bool
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """
    Construye el circuito euleriano usando la regla de desempate alfabético
    (letra menor primero) del Apéndice A y registra cada ciclo y empalme.
    """
    usada = [False] * len(calles)

    def ciclo(inicio: str) -> Tuple[List[str], List[Tuple[str, str]]]:
        c = [inicio]
        c_edges: List[Tuple[str, str]] = []
        x = inicio
        while True:
            if directed:
                libres = sorted(
                    (v, i)
                    for i, (u, v, _) in enumerate(calles)
                    if not usada[i] and u == x
                )
            else:
                libres = sorted(
                    (v if x == u else u, i)
                    for i, (u, v, _) in enumerate(calles)
                    if not usada[i] and x in (u, v)
                )
            if not libres:
                return c, c_edges
            y, idx = libres[0]
            usada[idx] = True
            c.append(y)
            c_edges.append((x, y))
            x = y

    events: List[Dict[str, Any]] = []
    route, edges_1 = ciclo("A")
    events.append({
        "type": "cycle",
        "cycle_num": 1,
        "start": "A",
        "nodes": list(route),
        "edges": list(edges_1),
        "route_after": list(route),
        "insert_index": 0,
    })

    while not all(usada):
        def has_free(node: str) -> bool:
            if directed:
                return any(not usada[i] and u == node for i, (u, _, _) in enumerate(calles))
            return any(not usada[i] and node in (u, v) for i, (u, v, _) in enumerate(calles))

        k = next(j for j, v in enumerate(route) if has_free(v))
        sub_nodes, sub_edges = ciclo(route[k])
        route = route[:k] + sub_nodes + route[k + 1:]
        events.append({
            "type": "splice",
            "cycle_num": len(events) + 1,
            "start": route[k],
            "nodes": list(sub_nodes),
            "edges": list(sub_edges),
            "route_after": list(route),
            "insert_index": k,
        })

    return route, events


def solve_scenario(scenario_id: str, strategy: str = "optimal") -> Dict[str, Any]:
    """
    Resuelve un escenario ('S0', 'S1', 'S2', 'S3') con la estrategia elegida
    ('optimal' o 'greedy') y genera la secuencia completa de SimulationStep.
    """
    cfg = SCENARIOS[scenario_id]
    directed: bool = cfg["directed"]
    edges: List[Tuple[str, str, int]] = list(cfg["edges"])
    total_streets = sum(w for _, _, w in edges)

    if directed:
        G: nx.Graph = nx.DiGraph()
        G.add_weighted_edges_from(edges)
    else:
        G = nx.MultiGraph()
        for u, v, w in edges:
            G.add_edge(u, v, weight=w)

    steps: List[SimulationStep] = []

    # ------------------------------------------------------------------
    # FASE 0: Construcción del grafo
    # ------------------------------------------------------------------
    steps.append(SimulationStep(
        phase="init",
        title="1. Modelización como grafo ponderado",
        explanation=(
            f"{cfg['name']}. Python construye el grafo con {G.number_of_nodes()} esquinas "
            f"(vértices) y {len(edges)} tramos de calle (aristas). Longitud fija de calles: {total_streets} m."
        ),
        snippet_key="init",
        active_line=1,
        variables={
            "Escenario": scenario_id,
            "Vértices": G.number_of_nodes(),
            "Tramos (aristas)": len(edges),
            "Longitud calles": f"{total_streets} m",
            "Depósito": "A",
        },
        highlight_nodes={"A": "depot"},
        node_badges={"A": "Depósito"},
    ))

    # ------------------------------------------------------------------
    # FASE 1: Grados y paridad (o balance en S3)
    # ------------------------------------------------------------------
    if directed:
        supply_nodes = sorted(v for v in G.nodes() if G.in_degree(v) > G.out_degree(v))
        demand_nodes = sorted(v for v in G.nodes() if G.out_degree(v) > G.in_degree(v))
        odd_nodes = sorted(supply_nodes + demand_nodes)

        node_colors = {}
        badges = {}
        deg_rows = []
        for v in sorted(G.nodes()):
            ind = G.in_degree(v)
            outd = G.out_degree(v)
            bal = ind - outd
            badges[v] = f"+{bal}" if bal > 0 else (f"{bal}" if bal < 0 else "0")
            if bal > 0:
                node_colors[v] = "odd"
            elif bal < 0:
                node_colors[v] = "supply_out"
            else:
                node_colors[v] = "even"
            deg_rows.append([v, str(ind), str(outd), badges[v], "Desbalanceada" if bal != 0 else "Balanceada"])

        steps.append(SimulationStep(
            phase="degrees",
            title="2. Conteo de entradas y salidas (condición dirigida)",
            explanation=(
                f"En grafo dirigido debe entrar la misma cantidad de calles que salen. "
                f"Hay {len(supply_nodes)} esquinas con entrada de más ({', '.join(supply_nodes)}, en rojo) "
                f"y {len(demand_nodes)} con salida de más ({', '.join(demand_nodes)}, en azul)."
            ),
            snippet_key="degrees",
            active_line=2,
            variables={
                "Entradas > Salidas (+)": supply_nodes,
                "Salidas > Entradas (-)": demand_nodes,
                "Suma de balances": 0,
            },
            highlight_nodes=node_colors,
            node_badges=badges,
            table_title="Tabla de balance por esquina (S3)",
            table_headers=["Esquina", "Entradas", "Salidas", "Balance", "Estado"],
            table_rows=deg_rows,
        ))
    else:
        odd_nodes = sorted(v for v, d in G.degree() if d % 2 == 1)
        node_colors = {v: ("odd" if d % 2 == 1 else "even") for v, d in G.degree()}
        badges = {v: f"g={d}" for v, d in G.degree()}
        deg_rows = [
            [v, str(d), "IMPAR" if d % 2 == 1 else "par"]
            for v, d in sorted(G.degree())
        ]
        sum_deg = sum(d for _, d in G.degree())

        steps.append(SimulationStep(
            phase="degrees",
            title="2. Teorema de Euler: detección de esquinas impares",
            explanation=(
                f"Python cuenta el grado de cada vértice. Suma de grados = {sum_deg} (= 2 × {len(edges)} calles). "
                f"Se detectan {len(odd_nodes)} esquinas impares ({', '.join(odd_nodes)}). "
                "Como no todas son pares, el camión deberá repetir algunos tramos."
            ),
            snippet_key="degrees",
            active_line=1,
            variables={
                "odd": odd_nodes,
                "Suma de grados": f"{sum_deg} (2×{len(edges)})",
                "¿Euleriano?": "No (hay impares)",
            },
            highlight_nodes=node_colors,
            node_badges=badges,
            table_title="Grado y paridad de las 12 esquinas",
            table_headers=["Esquina", "Grado", "Paridad"],
            table_rows=deg_rows,
        ))

    # ------------------------------------------------------------------
    # FASE 2: Algoritmo de Dijkstra desde las esquinas clave
    # ------------------------------------------------------------------
    dist: Dict[str, Dict[str, int]] = {}
    paths: Dict[str, Dict[str, List[str]]] = {}
    dijkstra_sources = supply_nodes if directed else odd_nodes

    for src in dijkstra_sources:
        d_map, p_map, _ = _dijkstra_trace(G, src, directed=directed)
        dist[src] = d_map
        paths[src] = p_map

    demo_src = dijkstra_sources[0]
    _, _, demo_trace = _dijkstra_trace(G, demo_src, directed=directed)
    c1_rows: List[List[str]] = []
    for tr in demo_trace:
        c1_rows.append([str(tr["step"]), tr["fixed"], f"{tr['dist_u']} m", tr["updates"]])
        if tr["step"] in (1, 2, 3, 6, len(demo_trace)):
            h_nodes = {}
            b_nodes = {}
            for node in G.nodes():
                val = tr["snapshot"][node]
                b_nodes[node] = f"{val}m" if val is not None else "∞"
                if node == tr["fixed"]:
                    h_nodes[node] = "active"
                elif node in tr["fixed_set"]:
                    h_nodes[node] = "fixed"
                elif val is not None:
                    h_nodes[node] = "frontier"
            steps.append(SimulationStep(
                phase="dijkstra",
                title=f"3. Dijkstra desde {demo_src} — Paso {tr['step']}: fija {tr['fixed']} ({tr['dist_u']} m)",
                explanation=(
                    f"Ejecutando Dijkstra desde la esquina {demo_src}. Se fija el vértice más cercano "
                    f"no visitado: {tr['fixed']} a distancia {tr['dist_u']} m. Actualizaciones: {tr['updates']}."
                ),
                snippet_key="dijkstra",
                active_line=1,
                variables={
                    "Origen": demo_src,
                    "Fija vértice": tr["fixed"],
                    "Distancia": f"{tr['dist_u']} m",
                    "Actualiza": tr["updates"],
                },
                highlight_nodes=h_nodes,
                node_badges=b_nodes,
                table_title=f"Traza de Dijkstra desde {demo_src} (Tabla C1)",
                table_headers=["Paso", "Fija", "Dist.", "Actualiza"],
                table_rows=[list(r) for r in c1_rows],
                table_highlight_row=len(c1_rows) - 1,
            ))

    if directed:
        pair_rows = [
            [f"{s} → {t}", f"{dist[s][t]} m", " → ".join(paths[s][t])]
            for s in supply_nodes
            for t in demand_nodes
        ]
    else:
        pair_rows = [
            [f"{a} – {b}", f"{dist[a][b]} m", "".join(paths[a][b])]
            for i, a in enumerate(odd_nodes)
            for b in odd_nodes[i + 1:]
        ]

    steps.append(SimulationStep(
        phase="dijkstra",
        title="3. Matriz completa de distancias mínimas (Dijkstra)",
        explanation=(
            f"Python completa Dijkstra desde cada esquina {'con entrada de más' if directed else 'impar'} "
            f"y almacena todas las distancias y caminos más cortos en dist y paths."
        ),
        snippet_key="dijkstra",
        active_line=2,
        variables={
            "Pares calculados": len(pair_rows),
            "Ejemplo": f"{pair_rows[0][0]} = {pair_rows[0][1]} ({pair_rows[0][2]})",
        },
        highlight_nodes={v: "odd" for v in (supply_nodes if directed else odd_nodes)},
        node_badges={v: "origen" for v in (supply_nodes if directed else odd_nodes)},
        table_title="Distancias más cortas entre esquinas clave",
        table_headers=["Par", "Dist.", "Camino mínimo"],
        table_rows=pair_rows,
    ))

    # ------------------------------------------------------------------
    # FASE 3: Emparejamiento (Óptimo vs Voraz y promedio al azar)
    # ------------------------------------------------------------------
    if directed:
        all_matchings_scored: List[Tuple[int, List[Tuple[str, str]]]] = []
        for perm in itertools.permutations(demand_nodes):
            pairs = list(zip(supply_nodes, perm))
            c = sum(dist[s][t] for s, t in pairs)
            all_matchings_scored.append((c, pairs))
        all_matchings_scored.sort(key=lambda x: x[0])

        opt_cost, opt_pairs = all_matchings_scored[0]
        greedy_cost, greedy_pairs = _greedy_matching_directed(supply_nodes, demand_nodes, dist)
        random_avg = sum(c for c, _ in all_matchings_scored) / len(all_matchings_scored)
    else:
        all_matchings_scored = sorted(
            ((sum(dist[a][b] for a, b in m), m) for m in matchings(odd_nodes)),
            key=lambda x: x[0],
        )
        opt_cost, opt_pairs = all_matchings_scored[0]
        greedy_cost, greedy_pairs = _greedy_matching_undirected(odd_nodes, dist)
        random_avg = sum(c for c, _ in all_matchings_scored) / len(all_matchings_scored)

    chosen_cost, chosen_pairs = (opt_cost, opt_pairs) if strategy == "optimal" else (greedy_cost, greedy_pairs)

    match_rows = []
    for idx_m, (c, m) in enumerate(all_matchings_scored, start=1):
        txt = ", ".join(f"{a}{'→' if directed else '–'}{b} ({dist[a][b]})" for a, b in m)
        is_greedy = (m == greedy_pairs) if directed else (set(map(frozenset, m)) == set(map(frozenset, greedy_pairs)))
        tag = "ÓPTIMO" if c == opt_cost else ("VORAZ" if is_greedy else "")
        match_rows.append([str(idx_m), txt, f"{c} m", tag])

    def pairs_to_highlight_edges(pairs_list: List[Tuple[str, str]], style: str) -> List[Tuple[str, str, str]]:
        res = []
        for a, b in pairs_list:
            p = paths[a][b]
            for u, v in zip(p, p[1:]):
                res.append((u, v, style))
        return res

    if strategy == "optimal":
        explanation_m = (
            f"Se evalúan las {len(all_matchings_scored)} combinaciones posibles. "
            f"El emparejamiento óptimo cuesta {opt_cost} m "
            f"({', '.join(f'{a}-{b}' for a, b in opt_pairs)}). "
            f"Nota: La estrategia voraz daría {greedy_cost} m y al azar promedia {random_avg:.0f} m."
        )
    else:
        gap = greedy_cost - opt_cost
        explanation_m = (
            f"Estrategia VORAZ activada: elige primero el par más cercano. "
            f"Resultado voraz: {greedy_cost} m ({', '.join(f'{a}-{b}' for a, b in greedy_pairs)}). "
            f"Brecha frente al óptimo ({opt_cost} m): +{gap} m de recorrido innecesario."
        )

    steps.append(SimulationStep(
        phase="matching",
        title=f"4. Emparejamiento ({'Óptimo' if strategy == 'optimal' else 'Voraz'}): {chosen_cost} m",
        explanation=explanation_m,
        snippet_key="matching",
        active_line=2,
        variables={
            "Combinaciones": len(all_matchings_scored),
            "Elegido": chosen_pairs,
            "Costo elegido": f"{chosen_cost} m",
            "Óptimo": f"{opt_cost} m",
            "Voraz": f"{greedy_cost} m",
            "Promedio azar": f"{random_avg:.0f} m",
        },
        highlight_nodes={v: "odd" for v in (supply_nodes if directed else odd_nodes)},
        highlight_edges=pairs_to_highlight_edges(chosen_pairs, "matching"),
        table_title=f"Ranking de emparejamientos ({len(all_matchings_scored)} posibles)",
        table_headers=["N.º", "Parejas (distancia)", "Costo", "Nota"],
        table_rows=match_rows[:15],
        table_highlight_row=0 if strategy == "optimal" else next(
            (i for i, (_, m) in enumerate(all_matchings_scored)
             if (m == greedy_pairs if directed else {frozenset(p) for p in m} == {frozenset(p) for p in greedy_pairs})),
            0
        ),
    ))

    # ------------------------------------------------------------------
    # FASE 4: Duplicación de aristas (Grafo euleriano)
    # ------------------------------------------------------------------
    extra_edges: List[Tuple[str, str, int]] = []
    for a, b in chosen_pairs:
        p = paths[a][b]
        for u, v in zip(p, p[1:]):
            if G.is_multigraph():
                w = min(data["weight"] for data in G[u][v].values())
            else:
                w = G[u][v]["weight"]
            extra_edges.append((u, v, int(w)))

    all_calles = list(edges) + extra_edges
    if directed:
        G_aug = nx.MultiDiGraph()
        for u, v, w in all_calles:
            G_aug.add_edge(u, v, weight=w)
        aug_badges = {v: f"in={G_aug.in_degree(v)}/out={G_aug.out_degree(v)}" for v in G_aug.nodes()}
        aug_colors = {v: "even" for v in G_aug.nodes()}
    else:
        G_aug = nx.MultiGraph()
        for u, v, w in all_calles:
            G_aug.add_edge(u, v, weight=w)
        aug_badges = {v: f"g={G_aug.degree(v)}" for v in G_aug.nodes()}
        aug_colors = {v: "even" for v in G_aug.nodes()}

    steps.append(SimulationStep(
        phase="duplicate",
        title=f"5. Duplicación de {len(extra_edges)} tramos → Grafo euleriano",
        explanation=(
            f"Se duplican los {len(extra_edges)} tramos de los caminos elegidos ({chosen_cost} m). "
            f"Ahora el grafo tiene {len(all_calles)} tramos y TODAS las esquinas quedan balanceadas/pares. "
            "El Teorema de Euler garantiza que existe un circuito cerrado."
        ),
        snippet_key="duplicate",
        active_line=2,
        variables={
            "Tramos originales": len(edges),
            "Tramos repetidos": len(extra_edges),
            "Total tramos": len(all_calles),
            "Suma de grados": 2 * len(all_calles) if not directed else f"in=out={len(all_calles)}",
        },
        highlight_nodes=aug_colors,
        node_badges=aug_badges,
        extra_edges_visible=list(extra_edges),
        table_title="Tramos duplicados (líneas rojas punteadas)",
        table_headers=["Tramo", "Vía", "Longitud"],
        table_rows=[[f"{u} → {v}", get_street_name(u, v), f"{w} m"] for u, v, w in extra_edges],
    ))

    # ------------------------------------------------------------------
    # FASE 5: Algoritmo de Hierholzer
    # ------------------------------------------------------------------
    final_route, h_events = _build_hierholzer_with_trace(all_calles, directed=directed)

    c1_edges: List[Tuple[str, str]] = []
    c2_edges: List[Tuple[str, str]] = []
    for ev in h_events:
        if ev["type"] == "cycle":
            c1_edges = ev["edges"]
            steps.append(SimulationStep(
                phase="hierholzer",
                title=f"6. Hierholzer — Ciclo inicial desde {ev['start']} ({len(ev['edges'])} tramos)",
                explanation=(
                    f"El algoritmo parte del depósito A tomando siempre la esquina disponible con letra menor. "
                    f"Vuelve a A tras {len(ev['edges'])} tramos: {'-'.join(ev['nodes'])}. "
                    + ("Quedan tramos sin recorrer; se buscará un subciclo." if len(h_events) > 1 else "Cubre todas las calles.")
                ),
                snippet_key="hierholzer",
                active_line=1,
                variables={
                    "Ciclo 1": "-".join(ev["nodes"]),
                    "Tramos ciclo 1": len(ev["edges"]),
                    "Tramos restantes": len(all_calles) - len(ev["edges"]),
                },
                highlight_nodes={"A": "depot"},
                extra_edges_visible=list(extra_edges),
                cycle_1_edges=list(c1_edges),
                route_so_far=list(ev["route_after"]),
            ))
        else:
            c2_edges = c2_edges + ev["edges"]
            steps.append(SimulationStep(
                phase="hierholzer",
                title=f"6. Hierholzer — Subciclo desde {ev['start']} e inserción ({len(ev['edges'])} tramos)",
                explanation=(
                    f"La primera esquina del circuito actual con calles libres es {ev['start']}. "
                    f"Se construye el subciclo {'-'.join(ev['nodes'])} y se inserta en {ev['start']}. "
                    f"Ruta combinada ({len(ev['route_after'])-1} tramos): {'-'.join(ev['route_after'])}."
                ),
                snippet_key="hierholzer",
                active_line=4,
                variables={
                    "Vértice de empalme": ev["start"],
                    "Subciclo": "-".join(ev["nodes"]),
                    "Tramos subciclo": len(ev["edges"]),
                    "Ruta parcial": "-".join(ev["route_after"]),
                },
                highlight_nodes={"A": "depot", ev["start"]: "active"},
                extra_edges_visible=list(extra_edges),
                cycle_1_edges=list(c1_edges),
                cycle_2_edges=list(c2_edges),
                route_so_far=list(ev["route_after"]),
            ))

    # ------------------------------------------------------------------
    # FASE 6: Recorrido animado del camión (Tabla C2)
    # ------------------------------------------------------------------
    required_counts: Dict[Tuple[str, ...], int] = {}
    for u, v, _ in edges:
        key = (u, v) if directed else tuple(sorted((u, v)))
        required_counts[key] = required_counts.get(key, 0) + 1

    seen_counts: Dict[Tuple[str, ...], int] = {}
    traversed_map: Dict[Tuple[str, str], int] = {}
    cum_dist = 0
    c2_rows: List[List[str]] = []
    route_segments: List[Dict[str, Any]] = []

    for idx_seg, (u, v) in enumerate(zip(final_route, final_route[1:]), start=1):
        key = (u, v) if directed else tuple(sorted((u, v)))
        seen_counts[key] = seen_counts.get(key, 0) + 1
        is_repeat = seen_counts[key] > required_counts.get(key, 0)

        if G.is_multigraph():
            seg_w = min(data["weight"] for data in G[u][v].values())
        else:
            seg_w = G[u][v]["weight"]
        cum_dist += int(seg_w)
        via = get_street_name(u, v)
        tipo = "Repetido" if is_repeat else "Recolección"
        c2_rows.append([str(idx_seg), f"{u} → {v}", via, f"{int(seg_w)}", f"{cum_dist}", tipo])
        route_segments.append({
            "idx": idx_seg, "u": u, "v": v, "via": via,
            "weight": int(seg_w), "cum": cum_dist, "is_repeat": is_repeat,
        })

        edge_k = (u, v) if directed else tuple(sorted((u, v)))
        traversed_map[(edge_k[0], edge_k[1])] = traversed_map.get((edge_k[0], edge_k[1]), 0) + 1

        steps.append(SimulationStep(
            phase="truck",
            title=f"7. Camión en ruta — Tramo {idx_seg}/{len(all_calles)}: {u} → {v} ({tipo})",
            explanation=(
                f"Tramo {idx_seg}: {u} → {v} por {via} ({int(seg_w)} m). "
                + ("El camión recorre este tramo SIN recoger (calle repetida)." if is_repeat else "El camión recoge residuos en este tramo.")
                + f" Distancia acumulada: {cum_dist} m."
            ),
            snippet_key="truck",
            active_line=1 if idx_seg < len(all_calles) else 2,
            variables={
                "Tramo": f"{idx_seg} / {len(all_calles)}",
                "Segmento": f"{u} → {v} ({via})",
                "Estado": tipo,
                "Acumulado": f"{cum_dist} m",
                "Meta final": f"{total_streets + chosen_cost} m",
            },
            highlight_nodes={"A": "depot", u: "truck_from", v: "active"},
            extra_edges_visible=list(extra_edges),
            route_so_far=list(final_route[:idx_seg + 1]),
            truck_segment=(u, v, is_repeat, int(seg_w), cum_dist),
            traversed_counts=dict(traversed_map),
            table_title="Secuencia de ruta del camión (Tabla C2)",
            table_headers=["N.º", "Tramo", "Vía", "m", "Acum.", "Tipo"],
            table_rows=[list(r) for r in c2_rows],
            table_highlight_row=len(c2_rows) - 1,
        ))

    return {
        "scenario_id": scenario_id,
        "config": cfg,
        "directed": directed,
        "edges": edges,
        "total_streets": total_streets,
        "odd_or_unbalanced": supply_nodes if directed else odd_nodes,
        "odd_count": len(odd_nodes),
        "opt_cost": opt_cost,
        "opt_pairs": opt_pairs,
        "greedy_cost": greedy_cost,
        "greedy_pairs": greedy_pairs,
        "random_avg": round(random_avg),
        "chosen_cost": chosen_cost,
        "chosen_pairs": chosen_pairs,
        "total_length": total_streets + chosen_cost,
        "pct_repeat": round(100.0 * chosen_cost / total_streets, 1),
        "extra_edges": extra_edges,
        "final_route": final_route,
        "route_segments": route_segments,
        "steps": steps,
    }


def run_monte_carlo(
    n_trials: int = 2000,
    seed: int = 1,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Dict[int, Dict[str, Any]]:
    """
    Reproduce la simulación de errores de medición del Apéndice A (N=2000, ±5 m y ±10 m).
    """
    odd = ["B", "C", "E", "F", "H", "J"]
    todos = list(matchings(odd))
    optimos = [
        {frozenset(p) for p in m}
        for m in (
            [("B", "E"), ("C", "H"), ("F", "J")],
            [("B", "F"), ("C", "H"), ("E", "J")],
            [("B", "J"), ("C", "H"), ("E", "F")],
        )
    ]

    random.seed(seed)
    results: Dict[int, Dict[str, Any]] = {}
    total_work = n_trials * 2
    done = 0

    for error in (5, 10):
        aciertos = 0
        repetidos: List[float] = []
        for _ in range(n_trials):
            G = nx.Graph()
            for u, v, w in BASE_EDGES:
                G.add_edge(u, v, weight=w + random.uniform(-error, error))
            d = dict(nx.all_pairs_dijkstra_path_length(G))
            mejor = min(todos, key=lambda m: sum(d[a][b] for a, b in m))
            if {frozenset(p) for p in mejor} in optimos:
                aciertos += 1
            repetidos.append(sum(d[a][b] for a, b in mejor))
            done += 1
            if progress_cb and done % 100 == 0:
                progress_cb(done, total_work)

        results[error] = {
            "error": error,
            "trials": n_trials,
            "pct_optimal": round(100.0 * aciertos / n_trials, 1),
            "aciertos": aciertos,
            "min_rep": min(repetidos),
            "max_rep": max(repetidos),
            "mean_rep": sum(repetidos) / len(repetidos),
            "repetidos": repetidos,
        }

    return results


if __name__ == "__main__":
    # Verificación rápida contra Tabla 6 y Apéndice A del artículo
    for sid in ("S0", "S1", "S2", "S3"):
        res = solve_scenario(sid, strategy="optimal")
        print(
            f"{sid}: calles={res['total_streets']} m, impares/desbal={res['odd_count']}, "
            f"opt_rep={res['opt_cost']} m, total={res['total_length']} m ({res['pct_repeat']}%), "
            f"voraz={res['greedy_cost']} m, azar={res['random_avg']} m, "
            f"tramos={len(res['final_route'])-1}, steps={len(res['steps'])}"
        )
        if sid == "S0":
            print("  Ruta S0:", "-".join(res["final_route"]))
    mc = run_monte_carlo(n_trials=2000, seed=1)
    for err, r in mc.items():
        print(f"Monte Carlo +/-{err} m: {r['pct_optimal']}% igual al caso base; "
              f"repetido entre {r['min_rep']:.0f} y {r['max_rep']:.0f} m")
