"""
core/frequency.py  (Iteración 9 - Dominio de la frecuencia)
===========================================================
Lógica matemática PURA del dominio frecuencial. **No toca la GUI.**

Contenido:
    * FFT 2D + *shift* y espectro de magnitud logarítmica (para previsualizar).
    * Generadores de máscaras paramétricas: Ideal y Butterworth, en sus
      variantes Pasa-Bajas y Pasa-Altas, con radio de corte (y orden para
      Butterworth) dinámicos.
    * IFFT: multiplica la FFT por la máscara y reconstruye la imagen espacial.

Todas las funciones reciben/devuelven matrices NumPy y nunca mutan la entrada.
El procesamiento frecuencial se realiza sobre un único canal de intensidad
(escala de grises); el resultado reconstruido es una imagen `uint8` de 1 canal.

Compatibilidad: Python 3.9 (type hinting importado desde `typing`).
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

# --- Identificadores de familia y modo (contratos con la GUI) ------------- #
FAMILY_IDEAL: str = "ideal"
FAMILY_BUTTERWORTH: str = "butterworth"
MODE_LOWPASS: str = "lowpass"
MODE_HIGHPASS: str = "highpass"


class Frequency:
    """Operaciones estáticas del dominio de la frecuencia (FFT / filtros / IFFT)."""

    # ================================================================== #
    # Utilidades base
    # ================================================================== #
    @staticmethod
    def _to_gray_float(image: np.ndarray) -> np.ndarray:
        """Devuelve la imagen como un canal de intensidad en `float32`."""
        if image.ndim == 2:
            gray = image
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return gray.astype(np.float32)

    @staticmethod
    def fft_shifted(gray_float: np.ndarray) -> np.ndarray:
        """FFT 2D con el componente de baja frecuencia centrado (`fftshift`)."""
        return np.fft.fftshift(np.fft.fft2(gray_float))

    @staticmethod
    def _distance_grid(shape: Tuple[int, int]) -> np.ndarray:
        """Matriz de distancias euclidianas al centro del espectro (D(u,v))."""
        rows, cols = shape
        crow, ccol = rows // 2, cols // 2
        u = np.arange(rows).reshape(-1, 1) - crow
        v = np.arange(cols).reshape(1, -1) - ccol
        return np.sqrt(u * u + v * v).astype(np.float32)

    # ================================================================== #
    # Espectro de magnitud (para previsualización en el Canvas)
    # ================================================================== #
    @staticmethod
    def magnitude_spectrum(image: np.ndarray) -> np.ndarray:
        """Espectro de magnitud **logarítmico** normalizado a `uint8` (1 canal).

        ``S = 20 * log(|F_shift| + 1)`` reescalado a [0, 255]. Es la imagen que se
        muestra en el lienzo para inspeccionar el contenido frecuencial.
        """
        gray = Frequency._to_gray_float(image)
        fshift = Frequency.fft_shifted(gray)
        magnitude = 20.0 * np.log(np.abs(fshift) + 1.0)
        normalized = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
        return normalized.astype(np.uint8)

    @staticmethod
    def masked_spectrum(
        image: np.ndarray,
        family: str = FAMILY_BUTTERWORTH,
        mode: str = MODE_LOWPASS,
        radius: float = 40.0,
        order: int = 2,
    ) -> np.ndarray:
        """Espectro de magnitud **atenuado por la máscara** (guía visual).

        Toma el espectro logarítmico normalizado (0..255) y lo multiplica por la
        máscara paramétrica, de modo que las frecuencias que el filtro **corta**
        aparecen oscurecidas y las que **conserva** mantienen su brillo. Es una
        ayuda visual para configurar el filtro; NO se aplica a la imagen ni entra
        al historial.

        Returns:
            Imagen `uint8` de 1 canal lista para previsualizar.
        """
        spectrum = Frequency.magnitude_spectrum(image).astype(np.float32)
        mask = Frequency.build_mask(spectrum.shape, family, mode, radius, order)
        return np.clip(spectrum * mask, 0, 255).astype(np.uint8)

    # ================================================================== #
    # Generadores de máscaras paramétricas
    # ================================================================== #
    @staticmethod
    def ideal_mask(
        shape: Tuple[int, int], radius: float, highpass: bool = False
    ) -> np.ndarray:
        """Filtro **Ideal** (corte abrupto) Pasa-Bajas / Pasa-Altas.

        Args:
            shape: ``(filas, columnas)`` del espectro.
            radius: Radio/frecuencia de corte D0 (en píxeles del espectro).
            highpass: ``True`` para Pasa-Altas; ``False`` para Pasa-Bajas.

        Returns:
            Máscara `float32` en [0, 1] con la misma forma que el espectro.
        """
        d = Frequency._distance_grid(shape)
        lowpass = (d <= float(radius)).astype(np.float32)
        return (1.0 - lowpass) if highpass else lowpass

    @staticmethod
    def butterworth_mask(
        shape: Tuple[int, int],
        radius: float,
        order: int = 2,
        highpass: bool = False,
    ) -> np.ndarray:
        """Filtro **Butterworth** (transición suave) Pasa-Bajas / Pasa-Altas.

        Pasa-Bajas:  ``H(u,v) = 1 / (1 + (D/D0)^(2n))``.
        Pasa-Altas:  ``H(u,v) = 1 / (1 + (D0/D)^(2n))``.

        Args:
            shape: ``(filas, columnas)`` del espectro.
            radius: Radio/frecuencia de corte D0 (> 0).
            order: Orden ``n`` del filtro (controla la pendiente de transición).
            highpass: ``True`` para Pasa-Altas; ``False`` para Pasa-Bajas.

        Returns:
            Máscara `float32` en [0, 1] con la misma forma que el espectro.
        """
        d = Frequency._distance_grid(shape)
        d0 = max(1e-6, float(radius))
        n = int(order)

        if highpass:
            # Evita división por cero en el centro (D = 0): el cociente D0/D -> inf
            # y H -> 0, que es justo el valor deseado para el Pasa-Altas en DC.
            d_safe = np.where(d == 0.0, 1e-6, d)
            return (1.0 / (1.0 + (d0 / d_safe) ** (2 * n))).astype(np.float32)

        return (1.0 / (1.0 + (d / d0) ** (2 * n))).astype(np.float32)

    @staticmethod
    def build_mask(
        shape: Tuple[int, int],
        family: str = FAMILY_BUTTERWORTH,
        mode: str = MODE_LOWPASS,
        radius: float = 40.0,
        order: int = 2,
    ) -> np.ndarray:
        """Construye la máscara según familia/modo elegidos en la GUI."""
        highpass = mode == MODE_HIGHPASS
        if family == FAMILY_IDEAL:
            return Frequency.ideal_mask(shape, radius, highpass)
        return Frequency.butterworth_mask(shape, radius, order, highpass)

    # ================================================================== #
    # IFFT: filtrado y reconstrucción espacial
    # ================================================================== #
    @staticmethod
    def apply_mask(gray_float: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Multiplica la FFT (centrada) por `mask` y reconstruye con IFFT.

        Returns:
            Imagen espacial reconstruida en `uint8` (1 canal), recortada a
            [0, 255].
        """
        fshift = Frequency.fft_shifted(gray_float)
        filtered = fshift * mask
        f_ishift = np.fft.ifftshift(filtered)
        spatial = np.fft.ifft2(f_ishift)
        spatial = np.abs(spatial)
        return np.clip(spatial, 0, 255).astype(np.uint8)

    @staticmethod
    def filter_image(
        image: np.ndarray,
        family: str = FAMILY_BUTTERWORTH,
        mode: str = MODE_LOWPASS,
        radius: float = 40.0,
        order: int = 2,
    ) -> np.ndarray:
        """Filtra una imagen en el dominio de la frecuencia (alto nivel).

        Convierte a intensidad, construye la máscara paramétrica, aplica el
        filtro y devuelve la imagen reconstruida en escala de grises.
        """
        gray = Frequency._to_gray_float(image)
        mask = Frequency.build_mask(gray.shape, family, mode, radius, order)
        return Frequency.apply_mask(gray, mask)
