"""
core/morphology.py  (Sección 4.5 - Morfología matemática)
=========================================================
Transformaciones morfológicas con elemento estructurante (kernel) dinámico.

Operaciones soportadas:
    erosión, dilatación, apertura, cierre, gradiente, top hat y black hat.

Formas de kernel: rectángulo, cruz y elipse (`cv2.getStructuringElement`), con
tamaño dinámico (3, 5, 7, 9, ...).

Lógica pura, sin GUI; todas las funciones devuelven una imagen nueva.

Compatibilidad: Python 3.9 (type hinting importado desde `typing`).
"""

from __future__ import annotations

from typing import Dict, Tuple, Union

import cv2
import numpy as np

#: Operaciones válidas (claves internas) y su etiqueta legible.
OPERATIONS: Tuple[str, ...] = (
    "erode", "dilate", "open", "close", "gradient", "tophat", "blackhat",
)

#: Mapeo forma -> constante de OpenCV para el elemento estructurante.
SHAPES: Dict[str, int] = {
    "rect": cv2.MORPH_RECT,
    "cross": cv2.MORPH_CROSS,
    "ellipse": cv2.MORPH_ELLIPSE,
}

#: Mapeo de operaciones compuestas -> constante de `cv2.morphologyEx`.
_MORPH_EX: Dict[str, int] = {
    "open": cv2.MORPH_OPEN,
    "close": cv2.MORPH_CLOSE,
    "gradient": cv2.MORPH_GRADIENT,
    "tophat": cv2.MORPH_TOPHAT,
    "blackhat": cv2.MORPH_BLACKHAT,
}


def _validate_odd_kernel(ksize: int) -> int:
    """Normaliza el tamaño de kernel: impar y >= 1."""
    ksize = int(ksize)
    if ksize < 1:
        raise ValueError("El tamaño de kernel debe ser >= 1 (recibido: {}).".format(ksize))
    if ksize % 2 == 0:
        ksize += 1
    return ksize


class Morphology:
    """Operaciones morfológicas estáticas sobre matrices OpenCV."""

    @staticmethod
    def get_structuring_element(
        shape: Union[str, int] = "rect", ksize: int = 3
    ) -> np.ndarray:
        """Genera el elemento estructurante (kernel) con `getStructuringElement`.

        Args:
            shape: ``"rect"``, ``"cross"`` o ``"ellipse"`` (o la constante de
                OpenCV directamente).
            ksize: Tamaño del kernel (se normaliza a impar; 3, 5, 7, 9...).

        Returns:
            Kernel (matriz) listo para las operaciones morfológicas.
        """
        cv_shape = SHAPES.get(shape, cv2.MORPH_RECT) if isinstance(shape, str) else shape
        k = _validate_odd_kernel(ksize)
        return cv2.getStructuringElement(cv_shape, (k, k))

    @staticmethod
    def apply(
        image: np.ndarray,
        operation: str,
        shape: Union[str, int] = "rect",
        ksize: int = 3,
        iterations: int = 1,
    ) -> np.ndarray:
        """Aplica una operación morfológica.

        Args:
            image: Imagen de entrada (idealmente máscara binaria).
            operation: Una de `OPERATIONS`.
            shape: Forma del kernel (rect/cross/ellipse).
            ksize: Tamaño del kernel (impar).
            iterations: Repeticiones (aplica a erosión/dilatación y morphologyEx).

        Returns:
            Nueva imagen transformada.

        Raises:
            ValueError: si la operación no está soportada.
        """
        kernel = Morphology.get_structuring_element(shape, ksize)
        op = operation.lower()

        if op == "erode":
            return cv2.erode(image, kernel, iterations=iterations)
        if op == "dilate":
            return cv2.dilate(image, kernel, iterations=iterations)
        if op in _MORPH_EX:
            return cv2.morphologyEx(
                image, _MORPH_EX[op], kernel, iterations=iterations
            )

        raise ValueError("Operación morfológica no soportada: '{}'.".format(operation))
