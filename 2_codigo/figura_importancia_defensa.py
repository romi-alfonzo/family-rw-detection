"""Figura de la importancia por posición (Exp. 2e) en formato apaisado, para la diapositiva de la defensa.

Redibuja `fig_importancia_por_posicion.png` (la que genera `analisis_bytes.py`) a partir de su propio CSV,
`b_importancia_por_posicion.csv`, sin volver a entrenar: mismos datos, mismos colores y mismos títulos,
con más ancho y letra más grande para que se lea en la diapositiva.

Uso:
    python 2_codigo/figura_importancia_defensa.py [csv] [png_salida]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
CSV = Path(sys.argv[1]) if len(sys.argv) > 1 else RAIZ / "4_resultados/resultados_analisis_bytes/b_importancia_por_posicion.csv"
SALIDA = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("fig_importancia_por_posicion_defensa.png")

df = pd.read_csv(CSV)
cab = df[df.region == "cabecera"].sort_values("offset")
cola = df[df.region == "cola"].sort_values("offset")
assert len(cab) == 512 and len(cola) == 512, (len(cab), len(cola))

plt.rcParams.update({"font.size": 17})
fig, ax = plt.subplots(2, 1, figsize=(16, 6.0), sharey=True)
ax[0].fill_between(cab.offset, cab.importancia, color="#2c5f8a", lw=0)
ax[0].set_title("Importancia por posición -- cabecera del archivo (bytes 0 a 511)", fontsize=19)
ax[1].fill_between(cola.offset, cola.importancia, color="#c8763c", lw=0)
ax[1].set_title("Importancia por posición -- cola del archivo (últimos 512 bytes)", fontsize=19)
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
    a.grid(alpha=0.2, lw=0.5)
    a.set_ylabel("importancia", fontsize=18)
    a.tick_params(labelsize=16)
ax[0].set_xlabel("posición en bytes desde el inicio", fontsize=18)
ax[1].set_xlabel("posición en bytes desde el final", fontsize=18)
fig.tight_layout()
fig.savefig(SALIDA, dpi=150)
print("cabecera", round(cab.importancia.sum(), 3), "cola", round(cola.importancia.sum(), 3), "->", SALIDA)
