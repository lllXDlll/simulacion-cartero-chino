import itertools
import networkx as nx

arcs = [("A","B",110), ("B","C",95), ("C","D",120),   # Calle 1: oeste a este
        ("E","F",110), ("F","G",95), ("G","H",120),   # Calle 2: oeste a este
        ("L","K",120), ("K","J",95), ("J","I",110),   # Calle 3: este a oeste
        ("I","E",90), ("E","A",85), ("J","F",90), ("F","B",85),
        ("C","G",85), ("G","K",90), ("D","H",85), ("H","L",90),
        ("K","F",130)]                                # pasaje
D = nx.DiGraph()
D.add_weighted_edges_from(arcs)
for v in D:                                           # entradas - salidas
    D.nodes[v]["demand"] = D.out_degree(v) - D.in_degree(v)
flow = nx.min_cost_flow(D)                            # tramos a repetir
extra = sum(f * D[u][v]["weight"] for u in flow for v, f in flow[u].items())
print(sum(w for *_, w in arcs), extra)                # 1805 880