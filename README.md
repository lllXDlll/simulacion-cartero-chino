# Simulación Visual: Problema del Cartero Chino (Recolección de Residuos Sólidos)

Simulación interactiva en Python que muestra paso a paso cómo se resuelve el **Problema del Cartero Chino** aplicado a la modelización de rutas de recolección de residuos sólidos en una zona residencial de 6 manzanas (12 vértices y 18 aristas), correspondiente al trabajo de **Matemática Discreta (MA-284)** de la Universidad Nacional de San Cristóbal de Huamanga (UNSCH).

---

## Requisitos

- **Python 3.10 o superior** (probado en Python 3.15.2).
- **NetworkX** (`>= 3.0`, probado en `3.7`).
- **Tkinter** (incluido por defecto en Python para Windows y macOS).
  - *Nota para Linux (Ubuntu/Debian):* si no viene instalado con Python, instalar con:
    ```bash
    sudo apt-get install python3-tk
    ```

---

## Instalación

1. **Clonar el repositorio:**
   ```bash
   git clone https://github.com/lllXDlll/simulacion-cartero-chino.git
   cd simulacion-cartero-chino
   ```

2. **(Opcional, recomendado) Crear y activar un entorno virtual:**
   - En Windows (PowerShell):
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - En Linux/macOS:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Instalar las dependencias:**
   ```bash
   pip install -r requirements.txt
   ```
   *(O directamente `pip install networkx`)*

---

## Cómo ejecutar la simulación

### 1. Simulación visual interactiva (interfaz gráfica)
```bash
python simulacion_visual.py
```

Desde la ventana principal podrás:
- Cambiar entre los **4 escenarios**:
  - **S0**: Caso base (doble sentido, 1805 m de calles, 490 m repetidos, total 2295 m).
  - **S1**: Sin pasaje diagonal `F–K` (1675 m de calles, 495 m repetidos, total 2170 m).
  - **S2**: Calle 2 como avenida de doble vereda (2130 m de calles, 185 m repetidos, total 2315 m).
  - **S3**: Calles de un solo sentido / grafo dirigido (1805 m de calles, 880 m repetidos, total 2685 m).
- Comparar la solución **Óptima (Cartero Chino)** frente a la **Estrategia Voraz (Greedy)**.
- Avanzar paso a paso o reproducir automáticamente viendo en paralelo:
  1. Modelización del grafo ponderado.
  2. Conteo de grados y detección de esquinas impares (o balance entrada/salida en S3).
  3. Ejecución paso a paso del algoritmo de **Dijkstra**.
  4. Emparejamiento de costo mínimo (y comparación con la estrategia voraz y promedio al azar).
  5. Duplicación de tramos para convertir el grafo en euleriano.
  6. Construcción del circuito con el algoritmo de **Hierholzer** (ciclo inicial e inserción de subciclos).
  7. Recorrido animado del camión recolector tramo por tramo (Tabla C2).
- Abrir **Comparar S0–S3 (Tabla 6)** para ver el resumen numérico y gráfico de barras.
- Ejecutar la **Simulación Monte Carlo (±5 m / ±10 m, N = 2000)** para verificar la estabilidad ante errores de medición.

### 2. Scripts en consola (verificación y apéndices)
También puedes ejecutar por separado los scripts del modelo y de verificación por consola:

```bash
# Verificación numérica de los 4 escenarios y Monte Carlo
python modelo_cartero.py

# Caso base S0 (Apéndice A)
python S0.py

# Escenario dirigido S3 con flujo de costo mínimo
python S3.py

# Simulación de errores de medición (N = 2000)
python "simulaicon errores.py"
```

---

## Estructura del repositorio

| Archivo | Descripción |
|---|---|
| `simulacion_visual.py` | Interfaz gráfica interactiva en Tkinter que anima el grafo y resalta el código Python en ejecución. |
| `modelo_cartero.py` | Motor matemático en NetworkX, trazador paso a paso de los 4 escenarios y simulación Monte Carlo. |
| `S0.py` | Script independiente del caso base (Apéndice A). |
| `S3.py` | Script independiente del escenario dirigido S3 (`min_cost_flow`). |
| `simulaicon errores.py` | Script independiente de robustez ante errores aleatorios de medición (`±5 m` y `±10 m`). |
| `requirements.txt` | Dependencias de Python (`networkx>=3.0`). |
