#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
replica_lemmou_su_conjunto.py -- El esquema de Lemmou et al. (2021) sobre SU conjunto de notas.

PREGUNTA. El Experimento 3d midió, sobre el corpus de la tesis, que más de la mitad del acierto
de la búsqueda por similitud viene de copias de una misma plantilla. Acá se mide lo mismo sobre
el conjunto de Lemmou et al. (RansomNoteFiles): ¿cuánto de su acierto depende de que la colección
contenga otra nota casi igual de la misma familia?

QUÉ SE HACE. No hay entrenamiento ni partición, como en el artículo: cada nota se compara con
las demás notas de la colección (dejar una fuera).
  A. Solo similitud: la familia de la nota más parecida, por coseno sobre TF-IDF, con y sin LSA.
  B. Marcadores y después similitud: primero se buscan marcadores de la nota (Bitcoin primero)
     en las demás notas; si los comparte con notas de una sola familia, responde esa familia;
     si no, decide la similitud con LSA.
Y se descompone el acierto según la nota tenga o no una COPIA en la colección: otra nota de su
misma familia con similitud de coseno mayor que 0,90 sobre fragmentos de 3 a 5 caracteres, la
misma definición de plantilla de la tesis.

LÍMITES, PARA NO AFIRMAR DE MÁS.
  - No es una réplica exacta: el artículo no detalla la medida de similitud ni el umbral.
  - El repositorio público tiene 160 archivos de notas y el artículo informa 182.
  - La familia de cada nota es la carpeta de primer nivel del repositorio.

Uso:  python replica_lemmou_su_conjunto.py [--datos CARPETA] [--salida CARPETA]
Solo lee las notas. No modifica nada.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

_AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(_AQUI))

from clasificador_notas_v2 import (MIN_CHARS_NOTA, UMBRAL_NEARDUP, agrupar_neardups,
                                   vectorizador)
from extractor_notas import extraer_texto
from grafo_marcadores import extraer_marcadores

DATOS_DEF = _AQUI.parent / "3_datos" / "fuentes_notas" / "RansomNoteFiles"
OUT_DEF = _AQUI.parent / "4_resultados" / "resultados_replica_lemmou_su_conjunto"
NO_SON_NOTAS = {"README.md", "RansomDetails.pdf"}
# Marcadores propios de la víctima, no de la familia: no sirven para comparar entre notas.
TIPOS_EXCLUIDOS = {"[ID]", "[CLAVE]", "[B64]", "[BASE64]"}


def cargar(datos: Path):
    textos, familias, archivos, omitidas = [], [], [], []
    for p in sorted(datos.rglob("*")):
        rel = p.relative_to(datos)
        if not p.is_file() or rel.parts[0] == ".git" or p.name in NO_SON_NOTAS or len(rel.parts) < 2:
            continue
        texto, metodo = extraer_texto(p)
        if metodo.startswith("error") or len(texto.strip()) < MIN_CHARS_NOTA:
            omitidas.append((str(rel), metodo))
            continue
        textos.append(texto)
        familias.append(rel.parts[0])
        archivos.append(str(rel))
    return textos, np.array(familias), archivos, omitidas


def vecina_mas_parecida(X, usar_lsa, dim=100):
    M = X
    if usar_lsa:
        M = TruncatedSVD(n_components=min(dim, min(M.shape) - 1), random_state=0).fit_transform(M)
    M = normalize(M)
    S = M @ M.T
    S = np.asarray(S.todense()) if hasattr(S, "todense") else np.asarray(S)
    np.fill_diagonal(S, -np.inf)
    return S.argmax(axis=1)


def por_marcadores(textos, y):
    """Familia por marcadores compartidos con las demás notas, o None si no resuelven."""
    marc = [[(t, v) for t, v in extraer_marcadores(tx) if t not in TIPOS_EXCLUIDOS] for tx in textos]
    donde = defaultdict(set)
    for i, ms in enumerate(marc):
        for m in ms:
            donde[m].add(i)
    tipos = []
    for ms in marc:
        for t, _ in ms:
            if t not in tipos:
                tipos.append(t)
    tipos.sort(key=lambda t: (0 if "BTC" in t.upper() else 1, t))   # Bitcoin primero
    resp = []
    for i, ms in enumerate(marc):
        r = None
        for tipo in tipos:
            fams = set()
            for m in ms:
                if m[0] == tipo:
                    fams.update(y[j] for j in donde[m] if j != i)
            if len(fams) == 1:
                r = next(iter(fams))
                break
        resp.append(r)
    return resp, tipos


def desglose(nombre, acierto, tiene_copia, fam_unica):
    n = len(acierto)
    f = dict(metodo=nombre, notas=n, aciertos=int(acierto.sum()), exactitud=round(float(acierto.mean()), 4),
             con_copia=int(tiene_copia.sum()),
             exactitud_con_copia=round(float(acierto[tiene_copia].mean()), 4),
             sin_copia=int((~tiene_copia).sum()),
             exactitud_sin_copia=round(float(acierto[~tiene_copia].mean()), 4),
             aciertos_con_copia=int(acierto[tiene_copia].sum()),
             parte_del_acierto_con_copia=round(float(acierto[tiene_copia].sum() / max(1, acierto.sum())), 4),
             aciertos_en_familias_de_una_nota=int(acierto[fam_unica].sum()))
    print(f"\n{nombre}")
    print(f"   exactitud {f['exactitud']:.4f} ({f['aciertos']} de {n})")
    print(f"   con copia en la colección : {f['con_copia']} notas, exactitud {f['exactitud_con_copia']:.4f}")
    print(f"   sin copia en la colección : {f['sin_copia']} notas, exactitud {f['exactitud_sin_copia']:.4f}")
    print(f"   parte del acierto que viene de notas con copia: {100 * f['parte_del_acierto_con_copia']:.1f} %")
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", type=Path, default=DATOS_DEF)
    ap.add_argument("--salida", type=Path, default=OUT_DEF)
    a = ap.parse_args()
    a.salida.mkdir(parents=True, exist_ok=True)

    textos, y, archivos, omitidas = cargar(a.datos)
    n = len(textos)
    cuenta = Counter(y)
    fam_unica = np.array([cuenta[f] == 1 for f in y])
    grupos, _ = agrupar_neardups(textos, UMBRAL_NEARDUP)
    tiene_copia = np.array([any(grupos[j] == grupos[i] and y[j] == y[i] for j in range(n) if j != i)
                            for i in range(n)])
    print("=" * 78)
    print("  EL ESQUEMA DE LEMMOU ET AL. SOBRE SU CONJUNTO (RansomNoteFiles)")
    print("=" * 78)
    print(f"Notas leídas: {n} | omitidas: {len(omitidas)} | familias: {len(cuenta)} | "
          f"plantillas (similitud > {UMBRAL_NEARDUP}): {len(set(grupos))}")
    for o in omitidas:
        print("   omitida:", o)
    print(f"Familias con una sola nota: {sum(1 for c in cuenta.values() if c == 1)} "
          f"(ninguna comparación con las demás puede acertarlas)")
    print(f"Notas con una copia de su familia en la colección: {tiene_copia.sum()} "
          f"({100 * tiene_copia.mean():.1f} %)")

    X = vectorizador("combinado").fit_transform(np.array(textos, dtype=object))
    filas = []
    v_lsa = None
    for nombre, lsa in (("A. Solo similitud (coseno, TF-IDF)", False), ("A. Solo similitud con LSA", True)):
        v = vecina_mas_parecida(X, lsa)
        if lsa:
            v_lsa = v
        acierto = y[v] == y
        f = desglose(nombre, acierto, tiene_copia, fam_unica)
        misma = grupos[v] == grupos
        f["vecina_de_su_misma_plantilla"] = int(misma.sum())
        print(f"   la nota más parecida es de su misma plantilla en {misma.sum()} de {n} "
              f"({100 * misma.mean():.1f} %)")
        filas.append(f)

    resp, tipos = por_marcadores(textos, y)
    resuelve = np.array([r is not None for r in resp])
    pred = np.array([r if r is not None else y[v_lsa[i]] for i, r in enumerate(resp)])
    acierto = pred == y
    f = desglose("B. Marcadores y después similitud con LSA", acierto, tiene_copia, fam_unica)
    f["resueltas_por_marcadores"] = int(resuelve.sum())
    f["exactitud_marcadores"] = round(float(acierto[resuelve].mean()), 4) if resuelve.any() else np.nan
    print(f"   orden de los marcadores: {tipos}")
    print(f"   los marcadores resuelven {resuelve.sum()} notas, con exactitud {f['exactitud_marcadores']}")
    filas.append(f)

    pd.DataFrame(filas).to_csv(a.salida / "replica_lemmou_resumen.csv", index=False, encoding="utf-8")
    pd.DataFrame(dict(archivo=archivos, familia=y, plantilla=grupos, tiene_copia=tiene_copia,
                      familia_de_una_nota=fam_unica, por_marcadores=[r or "" for r in resp],
                      prediccion_B=pred, acierto_B=acierto)
                 ).to_csv(a.salida / "replica_lemmou_por_nota.csv", index=False, encoding="utf-8")
    print(f"\nGuardado en {a.salida}")


if __name__ == "__main__":
    main()
