"""
core/analysis.py  (Sección 4.6 - Extracción de rasgos, conteo y medición)
=========================================================================
Análisis de objetos a partir de sus **contornos externos**.

Pipeline (Iteración 10):
    1. `analyze_components()` detecta los contornos externos con
       `cv2.findContours(RETR_EXTERNAL, CHAIN_APPROX_SIMPLE)` y filtra el ruido
       por **área mínima y máxima** (configurable desde la GUI). Por cada
       contorno válido deriva área (`cv2.contourArea`), perímetro
       (`cv2.arcLength`), bounding box (`cv2.boundingRect`), centroide (momentos)
       y el círculo mínimo envolvente (`cv2.minEnclosingCircle`).
    2. `draw_analysis_overlay()` dibuja cajas/círculos + ID + diámetro sobre
       una imagen a color, devolviendo una matriz nueva.

El uso de contornos externos (en lugar de `connectedComponents`) reduce la
detección de "basura" y respeta mejor los objetos huecos o anidados.

Lógica pura, sin GUI. Compatibilidad: Python 3.9 (type hinting desde `typing`).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import cv2
import numpy as np

#: Colores BGR para el overlay.
_COLOR_BOX = (0, 255, 0)      # Verde: bounding box.
_COLOR_CIRCLE = (0, 200, 255)  # Ámbar: círculo envolvente.
_COLOR_TEXT = (255, 255, 255)  # Blanco: etiquetas.


def _ensure_binary(mask: np.ndarray) -> np.ndarray:
    """Garantiza una máscara binaria de un canal (0/255).

    Acepta imágenes a color (las convierte a gris) y umbraliza cualquier valor
    > 0 a 255.
    """
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    # Cualquier píxel no nulo se considera parte de un objeto.
    _, binary = cv2.threshold(mask, 0, 255, cv2.THRESH_BINARY)
    return binary


def analyze_components(
    mask: np.ndarray,
    min_area: int = 1,
    max_area: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Detecta y mide objetos a partir de sus **contornos externos**.

    Usa `cv2.findContours(RETR_EXTERNAL, CHAIN_APPROX_SIMPLE)` y descarta los
    contornos cuya área quede fuera de ``[min_area, max_area]`` (filtrado de
    ruido). Esto evita contar píxeles sueltos o manchas diminutas.

    Args:
        mask: Máscara (binaria; se binariza por seguridad).
        min_area: Área mínima en píxeles para conservar un contorno.
        max_area: Área máxima en píxeles (``None`` = sin límite superior).

    Returns:
        Lista de objetos (ordenados por ID), cada uno con:
            * ``id``        -> identificador 1..N.
            * ``area``      -> área del contorno en píxeles.
            * ``perimeter`` -> perímetro del contorno.
            * ``bbox``      -> ``(x, y, w, h)`` de la caja delimitadora.
            * ``centroid``  -> ``(cx, cy)`` del centroide (momentos).
            * ``circle``    -> ``((cx, cy), radius)`` mínimo envolvente.
            * ``diameter``  -> diámetro estimado en píxeles (2 * radius).
    """
    binary = _ensure_binary(mask)

    # Contornos EXTERNOS: ignora huecos internos y reduce la "basura".
    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    objects: List[Dict[str, Any]] = []
    next_id = 1
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < float(min_area):
            continue
        if max_area is not None and area > float(max_area):
            continue

        x, y, w, h = cv2.boundingRect(contour)
        perimeter = float(cv2.arcLength(contour, True))
        (mc_x, mc_y), radius = cv2.minEnclosingCircle(contour)

        # Centroide por momentos (cae al centro del círculo si el área es nula).
        moments = cv2.moments(contour)
        if moments["m00"] != 0.0:
            cx = moments["m10"] / moments["m00"]
            cy = moments["m01"] / moments["m00"]
        else:
            cx, cy = float(mc_x), float(mc_y)

        objects.append({
            "id": next_id,
            "area": int(round(area)),
            "perimeter": perimeter,
            "bbox": (int(x), int(y), int(w), int(h)),
            "centroid": (float(cx), float(cy)),
            "circle": ((float(mc_x), float(mc_y)), float(radius)),
            "diameter": float(2.0 * radius),
        })
        next_id += 1

    return objects


def draw_analysis_overlay(
    mask: np.ndarray,
    objects: List[Dict[str, Any]],
    background: Optional[np.ndarray] = None,
    mode: str = "box",
) -> np.ndarray:
    """Dibuja el resultado del análisis sobre una imagen a color.

    Args:
        mask: Máscara analizada (define el tamaño de referencia).
        objects: Salida de `analyze_components`.
        background: Imagen a color sobre la que dibujar (ej. la original). Si es
            ``None`` se usa la propia máscara coloreada (gris->BGR). Si difiere
            en tamaño respecto a la máscara, se reescala.
        mode: ``"box"``, ``"circle"`` o ``"both"``.

    Returns:
        Nueva matriz BGR con las anotaciones dibujadas.
    """
    h, w = mask.shape[:2]

    # Preparar el lienzo a color (3 canales) sobre el que dibujar.
    if background is None:
        canvas = mask if mask.ndim == 2 else cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
        canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    else:
        canvas = background.copy()
        if canvas.ndim == 2:
            canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
        if canvas.shape[:2] != (h, w):
            canvas = cv2.resize(canvas, (w, h), interpolation=cv2.INTER_LINEAR)

    for obj in objects:
        if mode in ("box", "both"):
            x, y, bw, bh = obj["bbox"]
            cv2.rectangle(canvas, (x, y), (x + bw, y + bh), _COLOR_BOX, 2)
        if mode in ("circle", "both"):
            (cx, cy), radius = obj["circle"]
            cv2.circle(canvas, (int(cx), int(cy)), int(radius), _COLOR_CIRCLE, 2)

        # Etiqueta: ID y diámetro estimado, anclada arriba a la izquierda.
        x, y, _bw, _bh = obj["bbox"]
        label = "ID:{} D:{:.0f}px".format(obj["id"], obj["diameter"])
        text_y = y - 6 if y - 6 > 10 else y + 14
        cv2.putText(
            canvas, label, (x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, _COLOR_TEXT, 1, cv2.LINE_AA,
        )

    return canvas
