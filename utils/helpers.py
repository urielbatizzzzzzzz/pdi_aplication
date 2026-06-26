"""
utils/helpers.py
================
Conversión de matrices OpenCV (NumPy) a objetos listos para la GUI.

Responsabilidad central: tomar una imagen del pipeline (`core`, en **BGR** o en
escala de grises) y producir un `customtkinter.CTkImage` que el Canvas pueda
mostrar correctamente, respetando el orden de canales **RGB** que requiere
PIL/Tkinter.

Aquí —y solo aquí— ocurre la conversión BGR -> RGB. El resto del sistema sigue
operando en BGR.

Compatibilidad: Python 3.9 (type hinting importado desde `typing`).
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import customtkinter as ctk
import numpy as np
from PIL import Image


def cv2_to_pil(image: np.ndarray) -> Image.Image:
    """Convierte una matriz OpenCV (BGR / gris) a un objeto PIL (RGB).

    Maneja los tres casos habituales del pipeline:
        * 1 canal  (escala de grises)  -> RGB replicado.
        * 3 canales (BGR)              -> RGB.
        * 4 canales (BGRA)             -> RGBA.

    Args:
        image: Matriz NumPy en formato OpenCV.

    Returns:
        Imagen PIL en espacio de color RGB(A).

    Raises:
        ValueError: si la matriz tiene una forma no soportada.
    """
    if image is None:
        raise ValueError("La imagen recibida es None.")

    if image.ndim == 2:
        # Escala de grises -> RGB para visualización homogénea.
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.ndim == 3 and image.shape[2] == 3:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    elif image.ndim == 3 and image.shape[2] == 4:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)
    else:
        raise ValueError(
            "Formato de imagen no soportado para conversión: shape={}".format(
                image.shape
            )
        )

    return Image.fromarray(rgb)


def cv2_to_ctk(
    image: np.ndarray,
    size: Optional[Tuple[int, int]] = None,
    fit_to: Optional[Tuple[int, int]] = None,
) -> ctk.CTkImage:
    """Convierte una matriz OpenCV a un `CTkImage` listo para el Canvas.

    Args:
        image: Matriz NumPy (BGR o escala de grises).
        size: Tamaño explícito ``(ancho, alto)`` para el `CTkImage`. Si se
            indica, tiene prioridad y se usa tal cual.
        fit_to: Tamaño máximo ``(ancho, alto)`` del contenedor. Si se indica
            (y `size` no), la imagen se escala MANTENIENDO la relación de
            aspecto para caber dentro de esos límites.

    Returns:
        Un objeto `CTkImage` con escalado HiDPI gestionado por CustomTkinter.

    Notes:
        Se usa `CTkImage` (no `ImageTk.PhotoImage`) porque es la vía oficial de
        CustomTkinter y aplica correctamente el escalado en pantallas HiDPI.
    """
    pil_image = cv2_to_pil(image)
    h, w = image.shape[:2]

    if size is not None:
        display_size = size
    elif fit_to is not None:
        display_size = _scale_to_fit((w, h), fit_to)
    else:
        display_size = (w, h)

    return ctk.CTkImage(
        light_image=pil_image,
        dark_image=pil_image,
        size=display_size,
    )


def _scale_to_fit(
    original: Tuple[int, int], bounds: Tuple[int, int]
) -> Tuple[int, int]:
    """Calcula ``(ancho, alto)`` para encajar `original` dentro de `bounds`.

    Conserva la relación de aspecto. Nunca amplía por encima del tamaño
    original (factor de escala acotado a 1.0).

    Args:
        original: ``(ancho, alto)`` de la imagen.
        bounds: ``(ancho_max, alto_max)`` del contenedor.

    Returns:
        ``(ancho, alto)`` escalado, con un mínimo de 1 px por lado.
    """
    ow, oh = original
    bw, bh = bounds
    if ow <= 0 or oh <= 0:
        return (1, 1)

    scale = min(bw / ow, bh / oh, 1.0)
    return (max(1, int(ow * scale)), max(1, int(oh * scale)))
