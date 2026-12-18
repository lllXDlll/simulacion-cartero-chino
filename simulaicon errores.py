import random
import networkx as nx

edges = [
    ("A","B",110), ("B","C",95), ("C","D",120),
    ("E","F",110), ("F","G",95), ("G","H",120),
    ("I","J",110), ("J","K",95), ("K","L",120),
    ("A","E",85), ("E","I",90), ("B","F",85), ("F","J",90),
    ("C","G",85), ("G","K",90), ("D","H",85), ("H","L",90),
    ("F","K",130),
]
odd = ["B", "C", "E", "F", "H", "J"]

def matchings(nodes):                       # los 15 emparejamientos
    if not nodes:
        yield []
        return
    for i in range(1, len(nodes)):
        rest = nodes[1:i] + nodes[i+1:]
        for m in matchings(rest):
            yield [(nodes[0], nodes[i])] + m

todos = list(matchings(odd))
optimos = [{frozenset(p) for p in m} for m in
           ([("B","E"),("C","H"),("F","J")],
            [("B","F"),("C","H"),("E","J")],
            [("B","J"),("C","H"),("E","F")])]

random.seed(1)                              # semilla fija: resultados reproducibles
N = 2000
for error in (5, 10):                       # error maximo por cuadra (m)
    aciertos, repetidos = 0, []
    for _ in range(N):
        G = nx.Graph()
        for u, v, w in edges:               # longitud medida con error
            G.add_edge(u, v, weight=w + random.uniform(-error, error))
        d = dict(nx.all_pairs_dijkstra_path_length(G))
        mejor = min(todos, key=lambda m: sum(d[a][b] for a, b in m))
        aciertos += {frozenset(p) for p in mejor} in optimos
        repetidos.append(sum(d[a][b] for a, b in mejor))
    print(f"+/-{error} m: {100*aciertos/N:.1f} % igual al caso base; "
          f"repetido entre {min(repetidos):.0f} y {max(repetidos):.0f} m")