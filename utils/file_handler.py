"""
utils/file_handler.py
=====================
Carga y guardado de imágenes para el sistema PDI.

Punto clave del manejo de canales:
    * OpenCV (`cv2.imread` / `cv2.imwrite`) trabaja internamente en orden
      **BGR**. Esa es la representación que usa todo el pipeline de `core`.
    * Al GUARDAR con `cv2.imwrite`, OpenCV asume que la matriz ya está en BGR,
      por lo que NO se convierte aquí (la conversión a RGB es responsabilidad
      exclusiva de la capa de presentación, en `utils/helpers.py`).

Convención del proyecto: **todas las matrices que circulan por `core` están en
BGR (o en escala de grises de un solo canal).** La conversión a RGB ocurre
únicamente justo antes de mostrar en pantalla.

Compatibilidad: Python 3.9 (type hinting importado desde `typing`).
"""

from __future__ import annotations

import os
from typing import List, Optional, Tuple

import cv2
import numpy as np


class FileHandler:
    """Operaciones estáticas de E/S de imágenes basadas en OpenCV."""

    #: Extensiones admitidas para diálogos de archivo / validación.
    SUPPORTED_EXTENSIONS: Tuple[str, ...] = (
        ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp",
    )

    @staticmethod
    def load(path: str, color: bool = True) -> np.ndarray:
        """Carga una imagen desde disco en formato OpenCV (BGR).

        Args:
            path: Ruta absoluta o relativa al archivo.
            color: Si es ``True`` carga a color (BGR, 3 canales); si es
                ``False`` carga en escala de grises (1 canal).

        Returns:
            Matriz NumPy con la imagen (BGR o escala de grises).

        Raises:
            FileNotFoundError: si la ruta no existe.
            IOError: si OpenCV no pudo decodificar el archivo.
        """
        if not os.path.isfile(path):
            raise FileNotFoundError("No se encontró el archivo: {}".format(path))

        flag = cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE
        # `imdecode` + fromfile evita problemas con rutas Unicode en Windows,
        # donde `cv2.imread` puede fallar con acentos o caracteres especiales.
        data = np.fromfile(path, dtype=np.uint8)
        image: Optional[np.ndarray] = cv2.imdecode(data, flag)

        if image is None:
            raise IOError(
                "OpenCV no pudo decodificar la imagen: {}".format(path)
            )
        return image

    @staticmethod
    def save(path: str, image: np.ndarray) -> bool:
        """Guarda una matriz (asumida en BGR / escala de grises) en disco.

        OpenCV interpreta la matriz como BGR al escribir, por lo que NO se
        realiza ninguna conversión de canales aquí.

        Args:
            path: Ruta destino. La extensión define el formato (PNG, JPG, ...).
            image: Matriz a guardar (BGR o 1 canal).

        Returns:
            ``True`` si el guardado fue exitoso.

        Raises:
            ValueError: si la extensión no está soportada.
            IOError: si OpenCV no pudo codificar/escribir el archivo.
        """
        ext = os.path.splitext(path)[1].lower()
        if ext not in FileHandler.SUPPORTED_EXTENSIONS:
            raise ValueError(
                "Extensión no soportada: '{}'. Use una de: {}".format(
                    ext, ", ".join(FileHandler.SUPPORTED_EXTENSIONS)
                )
            )

        # `imencode` + tofile replica la robustez con rutas Unicode en Windows.
        ok, buffer = cv2.imencode(ext, image)
        if not ok:
            raise IOError("OpenCV no pudo codificar la imagen para: {}".format(path))

        buffer.tofile(path)
        return True

    @staticmethod
    def is_supported(path: str) -> bool:
        """Indica si la extensión del archivo está soportada por el sistema."""
        return os.path.splitext(path)[1].lower() in FileHandler.SUPPORTED_EXTENSIONS

    @staticmethod
    def supported_filetypes() -> List[Tuple[str, str]]:
        """Devuelve la lista de tipos para el diálogo `filedialog` de Tkinter.

        Formato: ``[("Imágenes", "*.png *.jpg ..."), ("Todos", "*.*")]``.
        """
        patterns = " ".join("*{}".format(ext) for ext in FileHandler.SUPPORTED_EXTENSIONS)
        return [("Imágenes", patterns), ("Todos los archivos", "*.*")]
