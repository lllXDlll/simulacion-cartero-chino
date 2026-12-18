import itertools
import networkx as nx

edges = [
    ("A","B",110), ("B","C",95), ("C","D",120),
    ("E","F",110), ("F","G",95), ("G","H",120),
    ("I","J",110), ("J","K",95), ("K","L",120),
    ("A","E",85), ("E","I",90), ("B","F",85), ("F","J",90),
    ("C","G",85), ("G","K",90), ("D","H",85), ("H","L",90),
    ("F","K",130),                                  # pasaje diagonal
]
G = nx.Graph()
G.add_weighted_edges_from(edges)
total = sum(w for *_, w in edges)                    # 1805 m

odd = sorted(v for v, d in G.degree() if d % 2)      # esquinas de grado impar
dist = dict(nx.all_pairs_dijkstra_path_length(G))
paths = dict(nx.all_pairs_dijkstra_path(G))

def matchings(nodes):                                # todos los emparejamientos
    if not nodes:
        yield []
        return
    a = nodes[0]
    for i in range(1, len(nodes)):
        rest = nodes[1:i] + nodes[i+1:]
        for m in matchings(rest):
            yield [(a, nodes[i])] + m

ranking = sorted((sum(dist[a][b] for a, b in m), m) for m in matchings(odd))
cost, best = ranking[0]                              # 490 m

extra = []                                           # calles a repetir
for a, b in best:
    p = paths[a][b]
    extra += list(zip(p, p[1:]))
calles = [(u, v) for u, v, _ in edges] + extra
usada = [False] * len(calles)

def ciclo(inicio):                                   # avanza hasta bloquearse
    c, x = [inicio], inicio
    while True:
        libres = sorted((y if x == u else u, i) for i, (u, y) in enumerate(calles)
                        if not usada[i] and x in (u, y))
        if not libres:
            return c
        y, i = libres[0]                             # letra menor primero
        usada[i] = True
        c.append(y)
        x = y

route = ciclo("A")                                   # algoritmo de Hierholzer
while not all(usada):
    k = next(j for j, v in enumerate(route)
             if any(not usada[i] and v in calles[i] for i in range(len(calles))))
    route = route[:k] + ciclo(route[k]) + route[k+1:]

length = sum(G[u][v]["weight"] for u, v in zip(route, route[1:]))
print("Impares:", odd)
print("Emparejamiento optimo:", best, cost)
print("Ruta:", "-".join(route))
print("Longitud:", length, "m; repetido:", length - total, "m")