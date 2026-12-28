#!/usr/bin/env python3
"""
generar_figuras_notas_v4.py — Dos figuras del frente de notas para el capítulo 4 de la v4, LEÍDAS de los resultados.

  fig_f1_familias_cascada.png   F1 por familia bajo P2bal (149 notas, 30 familias, 50 semillas), texto solo frente a
                                la cascada. Fuente: 4_resultados/resultados_protocolo_p2bal_149/p2bal_por_familia.csv
                                (columnas P2bal_txt y P2bal_m6). Son los mismos valores de la tabla tab:p2bal_familias.
  fig_curva_plantillas.png      Curva de aprendizaje (149 notas, 30 familias): macro-F1 medio con intervalo del 95 %
                                según el tope de material por familia. (a) tope por plantillas, P1 y P2 con retención;
                                (b) P2 con retención, tope por plantillas frente a tope por notas.
                                Fuente: 4_resultados/resultados_curva_149/b1_curva_por_repeticion.csv (curva 30fam).

Colores validados con el validador de paleta (azul #2a6fb0, naranja #c8763c: contraste, croma y separación para
daltonismo). Salida: 1_documento/tesis_v4_en_preparacion/images/

Uso: python generar_figuras_notas_v4.py [carpeta_de_salida] [--eje-en-los-dos] [--textos-defensa]
Opción --eje-en-los-dos (30-11-2026, para la diapositiva de la defensa, a pedido de Romina): el panel (b) de la
curva muestra también los valores y el título del eje y, que comparte con el (a).
Opción --textos-defensa (30-11-2026, también a pedido de Romina, para que «se distinga lo que es cada gráfico»):
títulos, leyendas y ejes x que dicen qué compara cada panel, y una entrada para la línea punteada.
Opción --solo-plantillas (28-12-2026, para la diapositiva de la presentación pública): con --textos-defensa, solo el
panel (a), apaisado, y en la leyenda sin los nombres P1 y P2; genera fig_curva_plantillas_sola.png.
Opción --familias-apaisada (02-12-2026): genera solo fig_f1_familias_cascada_apaisada.png, el F1 por familia apaisado y
con letra grande, para la diapositiva de la defensa.
Sin opciones, las figuras salen idénticas a las de la tesis.
"""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

RAIZ = Path(__file__).resolve().parent.parent
RES = RAIZ / "4_resultados"
IMG = RAIZ / "1_documento" / "tesis_v4_en_preparacion" / "images"
IMG.mkdir(parents=True, exist_ok=True)

AZUL = "#2a6fb0"
NARANJA = "#c8763c"
GRIS = "#6b6b6b"
COMA = FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ","))


def estilo(eje):
    eje.spines[["top", "right"]].set_visible(False)
    eje.spines[["left", "bottom"]].set_color(GRIS)
    eje.tick_params(colors="#333333", labelsize=8)
    eje.grid(axis="x", color="#e3e3e3", linewidth=0.6)
    eje.set_axisbelow(True)


def figura_familias(carpeta=IMG):
    filas = list(csv.DictReader(open(RES / "resultados_protocolo_p2bal_149" / "p2bal_por_familia.csv", encoding="utf-8-sig")))
    filas.sort(key=lambda f: (float(f["P2bal_m6"]), float(f["P2bal_txt"])))
    fams = [f["familia"] for f in filas]
    txt = [float(f["P2bal_txt"]) for f in filas]
    cas = [float(f["P2bal_m6"]) for f in filas]
    for control, esperado in (("CHIMERA", (0.2947, 0.8920)), ("BLACKBASTA", (0.2020, 0.7456)), ("AVOSLOCKER", (0.9943, 0.9611))):
        i = fams.index(control)
        assert (round(txt[i], 4), round(cas[i], 4)) == esperado, (control, txt[i], cas[i])
    fig, eje = plt.subplots(figsize=(6.6, 7.4))
    y = range(len(fams))
    for yi, a, b in zip(y, txt, cas):
        eje.plot([a, b], [yi, yi], color="#bfbfbf", linewidth=2, zorder=1)
    eje.scatter(txt, y, s=36, color=NARANJA, label="Texto solo", zorder=2, edgecolors="white", linewidths=0.8)
    eje.scatter(cas, y, s=36, color=AZUL, label="Cascada", zorder=3, edgecolors="white", linewidths=0.8)
    eje.set_yticks(list(y))
    eje.set_yticklabels(fams, fontsize=7.5)
    eje.set_xlim(-0.02, 1.02)
    eje.xaxis.set_major_formatter(COMA)
    eje.set_xlabel("F1 por familia (P2bal, 50 semillas)", fontsize=9)
    estilo(eje)
    eje.legend(loc="lower right", fontsize=8, frameon=False)
    fig.tight_layout()
    salida = carpeta / "fig_f1_familias_cascada.png"
    fig.savefig(salida, dpi=300)
    plt.close(fig)
    print("figura:", salida, "| familias:", len(fams))


def figura_familias_apaisada(carpeta=IMG):
    """La misma figura del F1 por familia, apaisada y con letra grande, para la diapositiva de la defensa (02-12-2026,
    Romina: «más grande pidieron, no se lee»): familias en el eje x, de mayor a menor F1 de la cascada."""
    filas = list(csv.DictReader(open(RES / "resultados_protocolo_p2bal_149" / "p2bal_por_familia.csv", encoding="utf-8-sig")))
    filas.sort(key=lambda f: (-float(f["P2bal_m6"]), -float(f["P2bal_txt"])))
    fams = [f["familia"] for f in filas]
    txt = [float(f["P2bal_txt"]) for f in filas]
    cas = [float(f["P2bal_m6"]) for f in filas]
    i = fams.index("CHIMERA")
    assert (round(txt[i], 4), round(cas[i], 4)) == (0.2947, 0.8920)
    fig, eje = plt.subplots(figsize=(16, 5.6))
    x = range(len(fams))
    for xi, a, b in zip(x, txt, cas):
        eje.plot([xi, xi], [a, b], color="#bfbfbf", linewidth=3, zorder=1)
    eje.scatter(x, txt, s=110, color=NARANJA, label="Texto solo", zorder=2, edgecolors="white", linewidths=1)
    eje.scatter(x, cas, s=110, color=AZUL, label="Cascada", zorder=3, edgecolors="white", linewidths=1)
    eje.set_xticks(list(x))
    eje.set_xticklabels(fams, rotation=50, ha="right", rotation_mode="anchor", fontsize=15)
    eje.set_ylim(-0.03, 1.05)
    eje.set_xlim(-0.7, len(fams) - 0.3)
    eje.yaxis.set_major_formatter(COMA)
    eje.set_ylabel("F1 por familia\n(P2bal, 50 semillas)", fontsize=17)
    eje.spines[["top", "right"]].set_visible(False)
    eje.spines[["left", "bottom"]].set_color(GRIS)
    eje.tick_params(axis="y", colors="#333333", labelsize=15)
    eje.grid(axis="y", color="#e3e3e3", linewidth=0.8)
    eje.set_axisbelow(True)
    eje.legend(loc="lower left", fontsize=16, frameon=False, ncol=2)
    fig.tight_layout()
    salida = carpeta / "fig_f1_familias_cascada_apaisada.png"
    fig.savefig(salida, dpi=150)
    plt.close(fig)
    print("figura:", salida, "| familias:", len(fams))


def media_ic(valores):
    n = len(valores)
    m = sum(valores) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in valores) / (n - 1)) if n > 1 else 0.0
    return m, 1.96 * sd / math.sqrt(n)


def figura_curva(carpeta=IMG, eje_en_los_dos=False, textos_defensa=False, solo_plantillas=False):
    datos = defaultdict(list)
    for f in csv.DictReader(open(RES / "resultados_curva_149" / "b1_curva_por_repeticion.csv", encoding="utf-8")):
        if f["curva"] == "30fam":
            datos[(f["protocolo"], f["unidad"], f["k"])].append(float(f["f1_macro"]))

    def serie(protocolo, unidad):
        ks = sorted({k for (p, u, k) in datos if p == protocolo and u == unidad and k != "todo"}, key=int)
        puntos = [(int(k), *media_ic(datos[(protocolo, unidad, k)])) for k in ks]
        return puntos, media_ic(datos[(protocolo, unidad, "todo")])

    # control contra la tabla del texto (tab:curva_pasos): paso 2->3 bajo P2 con retención, tope por plantillas
    p2r, _ = serie("P2ret", "plantillas")
    paso = dict((k, m) for k, m, _ in p2r)
    assert round(paso[3] - paso[2], 3) == 0.015, paso

    if solo_plantillas:
        fig, a = plt.subplots(1, 1, figsize=(10.2, 3.6))
        b = None
    else:
        fig, (a, b) = plt.subplots(1, 2, figsize=(10.2, 3.6), sharey=True)
    paneles = [
        (a, [("P1", "plantillas", "P1", AZUL), ("P2ret", "plantillas", "P2 con retención", NARANJA)], "(a) Tope por plantillas distintas"),
        (b, [("P2ret", "plantillas", "Tope por plantillas", NARANJA), ("P2ret", "notas", "Tope por notas", AZUL)], "(b) P2 con retención: plantillas o notas"),
    ]
    ejes_x = {a: "Tope de material por familia", b: "Tope de material por familia"}
    if textos_defensa:
        paneles = [
            (a, [("P1", "plantillas", "P1: prueba con plantillas que el modelo pudo ver", AZUL),
                 ("P2ret", "plantillas", "P2: prueba con plantillas nunca vistas", NARANJA)],
             "(a) Resultado según cuántas plantillas ve el modelo"),
            (b, [("P2ret", "plantillas", "Agregando plantillas distintas", NARANJA),
                 ("P2ret", "notas", "Agregando notas, aunque sean copias de una plantilla", AZUL)],
             "(b) ¿Sirve agregar más notas? Bajo P2, plantillas nunca vistas"),
        ]
        ejes_x = {a: "Plantillas distintas de cada familia usadas para entrenar", b: "Plantillas o notas de cada familia usadas para entrenar"}
    if solo_plantillas:
        paneles = [(a, [("P1", "plantillas", "Prueba con plantillas que el modelo pudo ver", AZUL),
                        ("P2ret", "plantillas", "Prueba con plantillas nunca vistas", NARANJA)],
                     "Resultado según cuántas plantillas ve el modelo")]
    for eje, curvas, titulo in paneles:
        for protocolo, unidad, nombre, color in curvas:
            puntos, (mt, ict) = serie(protocolo, unidad)
            xs = [k for k, _, _ in puntos]
            ms = [m for _, m, _ in puntos]
            ic = [c for _, _, c in puntos]
            eje.fill_between(xs, [m - c for m, c in zip(ms, ic)], [m + c for m, c in zip(ms, ic)], color=color, alpha=0.15, linewidth=0)
            eje.plot(xs, ms, color=color, linewidth=2, marker="o", markersize=5, label=nombre)
            eje.axhline(mt, color=color, linewidth=1, linestyle=(0, (3, 3)), alpha=0.8)
        eje.set_title(titulo, fontsize=9.5)
        eje.set_xlabel(ejes_x[eje], fontsize=9)
        eje.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ",")))
        estilo(eje)
        eje.grid(axis="y", color="#e3e3e3", linewidth=0.6)
        if textos_defensa:
            eje.plot([], [], color=GRIS, linewidth=1, linestyle=(0, (3, 3)), label="Línea punteada: resultado al entrenar con todas las notas")
        eje.legend(fontsize=8, frameon=False, loc="lower right")
    for eje in (a, b) if (eje_en_los_dos and b is not None) else (a,):
        eje.set_ylabel("Macro-F1 (media e IC 95 %)", fontsize=9)
        eje.tick_params(labelleft=True)
    fig.tight_layout()
    salida = carpeta / ("fig_curva_plantillas_sola.png" if solo_plantillas else "fig_curva_plantillas.png")
    fig.savefig(salida, dpi=300)
    plt.close(fig)
    print("figura:", salida)


if __name__ == "__main__":
    eje_en_los_dos = "--eje-en-los-dos" in sys.argv[1:]
    textos_defensa = "--textos-defensa" in sys.argv[1:]
    posicionales = [x for x in sys.argv[1:] if not x.startswith("--")]
    carpeta = Path(posicionales[0]) if posicionales else IMG
    carpeta.mkdir(parents=True, exist_ok=True)
    if "--solo-plantillas" in sys.argv[1:]:
        figura_curva(carpeta, False, True, solo_plantillas=True)
        sys.exit(0)
    if "--familias-apaisada" in sys.argv[1:]:
        figura_familias_apaisada(carpeta)
        sys.exit(0)
    figura_familias(carpeta)
    figura_curva(carpeta, eje_en_los_dos, textos_defensa)
