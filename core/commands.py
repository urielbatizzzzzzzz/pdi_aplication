"""
core/commands.py
================
**Command Pattern** del sistema PDI.

Cada operación de procesamiento se modela como un objeto que hereda de
`BaseCommand`. El comando encapsula:
    * Sus parámetros (alpha, beta, tamaño de kernel, etc.).
    * La matriz "antes" (`_before`) y "después" (`_after`) de aplicarse.

Esto permite al `HistoryManager` manejar una PILA de comandos y resolver
undo/redo sin recalcular: deshacer devuelve `_before`, rehacer devuelve
`_after`. La matemática real vive en `core.processor` (pureza funcional), de modo
que los comandos solo orquestan y conservan estado.

Compatibilidad: Python 3.9 (type hinting importado desde `typing`).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import numpy as np

from core.analysis import analyze_components, draw_analysis_overlay
from core.frequency import Frequency
from core.morphology import Morphology
from core.processor import Processor


class BaseCommand(ABC):
    """Interfaz base de todos los comandos de procesamiento (con undo/redo)."""

    #: Nombre legible que el historial mostrará al usuario.
    name: str = "Comando"

    def __init__(self) -> None:
        # Snapshots encapsulados que consumirá el HistoryManager.
        self._before: Optional[np.ndarray] = None
        self._after: Optional[np.ndarray] = None

    # ------------------------------------------------------------------ #
    # Contrato a implementar por cada subclase
    # ------------------------------------------------------------------ #
    @abstractmethod
    def _apply(self, image: np.ndarray) -> np.ndarray:
        """Transformación pura: recibe una imagen y devuelve una nueva.

        Las subclases delegan aquí el cómputo (normalmente a `Processor`).
        No debe mutar `image` in-place.
        """
        raise NotImplementedError

    # ------------------------------------------------------------------ #
    # API usada por el HistoryManager
    # ------------------------------------------------------------------ #
    def execute(self, image: np.ndarray) -> np.ndarray:
        """Aplica el comando y memoriza los estados antes/después.

        Args:
            image: Estado actual de la imagen sobre el que se aplica.

        Returns:
            La nueva imagen resultante.
        """
        self._before = image
        self._after = self._apply(image)
        return self._after

    def undo(self) -> np.ndarray:
        """Devuelve el estado previo a la ejecución (para deshacer).

        Raises:
            RuntimeError: si el comando aún no se ha ejecutado.
        """
        if self._before is None:
            raise RuntimeError(
                "No se puede deshacer '{}': nunca se ejecutó.".format(self.name)
            )
        return self._before

    def redo(self) -> np.ndarray:
        """Devuelve el estado posterior (para rehacer).

        Reutiliza `_after` cacheado; si no existiera, lo recalcula a partir de
        `_before` para garantizar consistencia incluso con operaciones aleatorias.
        """
        if self._after is None:
            if self._before is None:
                raise RuntimeError(
                    "No se puede rehacer '{}': nunca se ejecutó.".format(self.name)
                )
            self._after = self._apply(self._before)
        return self._after

    # ------------------------------------------------------------------ #
    # Utilidades
    # ------------------------------------------------------------------ #
    def get_params(self) -> Dict[str, Any]:
        """Parámetros del comando (depuración / serialización futura)."""
        return {}

    def __str__(self) -> str:
        return self.name


# =========================================================================== #
# Comandos concretos (envuelven funciones puras de core.processor)
# =========================================================================== #
# Se definen ya los comandos de la Sección 4.1 completos, aunque la GUI de esta
# iteración solo cablee Brillo/Contraste. Así la Iteración 4 los reutiliza.


class BrightnessContrastCommand(BaseCommand):
    """Ajuste lineal de brillo y contraste: g = alpha*f + beta (Req. 4.1)."""

    name = "Brillo / Contraste"

    def __init__(self, alpha: float = 1.0, beta: float = 0.0) -> None:
        super().__init__()
        self.alpha = float(alpha)  # Contraste (ganancia).
        self.beta = float(beta)    # Brillo (desplazamiento).

    def _apply(self, image: np.ndarray) -> np.ndarray:
        return Processor.adjust_brightness_contrast(image, self.alpha, self.beta)

    def get_params(self) -> Dict[str, Any]:
        return {"alpha": self.alpha, "beta": self.beta}


class GaussianBlurCommand(BaseCommand):
    """Suavizado Gaussiano con tamaño de kernel dinámico (Req. 4.1)."""

    name = "Suavizado Gaussiano"

    def __init__(self, ksize: int = 5, sigma: float = 0.0) -> None:
        super().__init__()
        self.ksize = int(ksize)
        self.sigma = float(sigma)

    def _apply(self, image: np.ndarray) -> np.ndarray:
        return Processor.gaussian_blur(image, self.ksize, self.sigma)

    def get_params(self) -> Dict[str, Any]:
        return {"ksize": self.ksize, "sigma": self.sigma}


class MedianBlurCommand(BaseCommand):
    """Suavizado de Mediana con tamaño de kernel dinámico (Req. 4.1)."""

    name = "Suavizado Mediana"

    def __init__(self, ksize: int = 5) -> None:
        super().__init__()
        self.ksize = int(ksize)

    def _apply(self, image: np.ndarray) -> np.ndarray:
        return Processor.median_blur(image, self.ksize)

    def get_params(self) -> Dict[str, Any]:
        return {"ksize": self.ksize}


class GaussianNoiseCommand(BaseCommand):
    """Inserción de ruido Gaussiano (Req. 4.1)."""

    name = "Ruido Gaussiano"

    def __init__(self, mean: float = 0.0, sigma: float = 25.0) -> None:
        super().__init__()
        self.mean = float(mean)
        self.sigma = float(sigma)

    def _apply(self, image: np.ndarray) -> np.ndarray:
        return Processor.add_gaussian_noise(image, self.mean, self.sigma)

    def get_params(self) -> Dict[str, Any]:
        return {"mean": self.mean, "sigma": self.sigma}


class SaltPepperNoiseCommand(BaseCommand):
    """Inserción de ruido Sal y Pimienta (Req. 4.1)."""

    name = "Ruido Sal y Pimienta"

    def __init__(self, amount: float = 0.02, salt_vs_pepper: float = 0.5) -> None:
        super().__init__()
        self.amount = float(amount)
        self.salt_vs_pepper = float(salt_vs_pepper)

    def _apply(self, image: np.ndarray) -> np.ndarray:
        return Processor.add_salt_pepper_noise(image, self.amount, self.salt_vs_pepper)

    def get_params(self) -> Dict[str, Any]:
        return {"amount": self.amount, "salt_vs_pepper": self.salt_vs_pepper}


class SpeckleNoiseCommand(BaseCommand):
    """Inserción de ruido Speckle / multiplicativo (Req. 4.1)."""

    name = "Ruido Speckle"

    def __init__(self, sigma: float = 0.15) -> None:
        super().__init__()
        self.sigma = float(sigma)

    def _apply(self, image: np.ndarray) -> np.ndarray:
        return Processor.add_speckle_noise(image, self.sigma)

    def get_params(self) -> Dict[str, Any]:
        return {"sigma": self.sigma}


# =========================================================================== #
# Comandos DUALES (Sección 4.2): imagen activa  ⊕  operando del Buffer
# =========================================================================== #
# El segundo operando (la matriz del Buffer) se captura en el constructor, por
# lo que estos comandos siguen respetando el contrato de un solo `_apply(image)`.


class _DualOperandCommand(BaseCommand):
    """Base de comandos que operan la imagen activa contra un operando fijo.

    El operando se copia al construir el comando para que el resultado sea
    reproducible aunque el Buffer se modifique después (consistencia con el
    historial y el redo).
    """

    def __init__(self, operand: np.ndarray) -> None:
        super().__init__()
        if operand is None:
            raise ValueError("El operando (buffer) no puede ser None.")
        self._operand = operand.copy()

    def get_params(self) -> Dict[str, Any]:
        return {"operand_shape": tuple(self._operand.shape)}


class AddCommand(_DualOperandCommand):
    """Suma aritmética saturada: imagen + buffer (Req. 4.2)."""

    name = "Suma (A + B)"

    def _apply(self, image: np.ndarray) -> np.ndarray:
        return Processor.arithmetic_add(image, self._operand)


class SubtractCommand(_DualOperandCommand):
    """Resta aritmética saturada: imagen - buffer (Req. 4.2)."""

    name = "Resta (A - B)"

    def _apply(self, image: np.ndarray) -> np.ndarray:
        return Processor.arithmetic_subtract(image, self._operand)


class BitwiseAndCommand(_DualOperandCommand):
    """AND lógico: imagen AND buffer (aplicar máscara) (Req. 4.2)."""

    name = "AND lógico"

    def _apply(self, image: np.ndarray) -> np.ndarray:
        return Processor.bitwise_and(image, self._operand)


class BitwiseOrCommand(_DualOperandCommand):
    """OR lógico: imagen OR buffer (Req. 4.2)."""

    name = "OR lógico"

    def _apply(self, image: np.ndarray) -> np.ndarray:
        return Processor.bitwise_or(image, self._operand)


class BitwiseXorCommand(_DualOperandCommand):
    """XOR lógico: imagen XOR buffer (Req. 4.2)."""

    name = "XOR lógico"

    def _apply(self, image: np.ndarray) -> np.ndarray:
        return Processor.bitwise_xor(image, self._operand)


# =========================================================================== #
# Comandos de espacio de color (Sección 4.2)
# =========================================================================== #
class GrayscaleCommand(BaseCommand):
    """Conversión a escala de grises (Req. 4.2)."""

    name = "Escala de grises"

    def _apply(self, image: np.ndarray) -> np.ndarray:
        return Processor.to_grayscale(image)


class ChannelCommand(BaseCommand):
    """Extracción de un canal individual RGB/HSV (Req. 4.2)."""

    def __init__(self, space: str, channel: int, label: Optional[str] = None) -> None:
        super().__init__()
        self.space = space
        self.channel = int(channel)
        self.name = "Canal {}".format(
            label if label is not None else "{}[{}]".format(space, channel)
        )

    def _apply(self, image: np.ndarray) -> np.ndarray:
        return Processor.extract_channel(image, self.space, self.channel)

    def get_params(self) -> Dict[str, Any]:
        return {"space": self.space, "channel": self.channel}


# =========================================================================== #
# Comandos geométricos (Sección 4.3)
# =========================================================================== #
class RotateCommand(BaseCommand):
    """Rotación de ángulo libre con expansión de lienzo (Req. 4.3)."""

    name = "Rotación"

    def __init__(self, angle: float, scale: float = 1.0) -> None:
        super().__init__()
        self.angle = float(angle)
        self.scale = float(scale)

    def _apply(self, image: np.ndarray) -> np.ndarray:
        return Processor.rotate(image, self.angle, self.scale)

    def get_params(self) -> Dict[str, Any]:
        return {"angle": self.angle, "scale": self.scale}


class ScaleCommand(BaseCommand):
    """Escalado por factores independientes en X e Y (Req. 4.3)."""

    name = "Escalado"

    def __init__(self, fx: float = 1.0, fy: float = 1.0) -> None:
        super().__init__()
        self.fx = float(fx)
        self.fy = float(fy)

    def _apply(self, image: np.ndarray) -> np.ndarray:
        return Processor.scale(image, self.fx, self.fy)

    def get_params(self) -> Dict[str, Any]:
        return {"fx": self.fx, "fy": self.fy}


class ShearCommand(BaseCommand):
    """Cizallamiento (shear) en X e Y (Req. 4.3)."""

    name = "Cizallamiento"

    def __init__(self, shear_x: float = 0.0, shear_y: float = 0.0) -> None:
        super().__init__()
        self.shear_x = float(shear_x)
        self.shear_y = float(shear_y)

    def _apply(self, image: np.ndarray) -> np.ndarray:
        return Processor.shear(image, self.shear_x, self.shear_y)

    def get_params(self) -> Dict[str, Any]:
        return {"shear_x": self.shear_x, "shear_y": self.shear_y}


# =========================================================================== #
# Comandos de segmentación por color (Sección 4.4)
# =========================================================================== #
class OtsuThresholdCommand(BaseCommand):
    """Umbralizado binario por el método de Otsu (Req. 4.4)."""

    name = "Umbral de Otsu"

    def _apply(self, image: np.ndarray) -> np.ndarray:
        return Processor.threshold_otsu(image)


class AdaptiveThresholdCommand(BaseCommand):
    """Umbralizado adaptativo (media/gaussiano) (Req. 4.4)."""

    name = "Umbral adaptativo"

    def __init__(
        self, block_size: int = 11, c: float = 2.0, method: str = "gaussian"
    ) -> None:
        super().__init__()
        self.block_size = int(block_size)
        self.c = float(c)
        self.method = method

    def _apply(self, image: np.ndarray) -> np.ndarray:
        return Processor.threshold_adaptive(
            image, self.block_size, self.c, self.method
        )

    def get_params(self) -> Dict[str, Any]:
        return {"block_size": self.block_size, "c": self.c, "method": self.method}


class ColorMaskCommand(BaseCommand):
    """Máscara HSV con `cv2.inRange` y wrap-around en H (Req. 4.4).

    Recibe los 6 parámetros de entrada (H/S/V min-max).
    """

    name = "Máscara HSV"

    def __init__(
        self,
        h_min: int, h_max: int,
        s_min: int, s_max: int,
        v_min: int, v_max: int,
    ) -> None:
        super().__init__()
        self.h_min = int(h_min)
        self.h_max = int(h_max)
        self.s_min = int(s_min)
        self.s_max = int(s_max)
        self.v_min = int(v_min)
        self.v_max = int(v_max)

    def _apply(self, image: np.ndarray) -> np.ndarray:
        return Processor.color_mask_hsv(
            image,
            self.h_min, self.h_max,
            self.s_min, self.s_max,
            self.v_min, self.v_max,
        )

    def get_params(self) -> Dict[str, Any]:
        return {
            "h_min": self.h_min, "h_max": self.h_max,
            "s_min": self.s_min, "s_max": self.s_max,
            "v_min": self.v_min, "v_max": self.v_max,
        }


# =========================================================================== #
# Comando de morfología (Sección 4.5)
# =========================================================================== #
class MorphologyCommand(BaseCommand):
    """Operación morfológica con forma y tamaño de kernel dinámicos (Req. 4.5)."""

    #: Etiquetas legibles por clave de operación (para el nombre en el historial).
    _LABELS = {
        "erode": "Erosión", "dilate": "Dilatación", "open": "Apertura",
        "close": "Cierre", "gradient": "Gradiente", "tophat": "Top Hat",
        "blackhat": "Black Hat",
    }

    def __init__(
        self,
        operation: str,
        shape: str = "rect",
        ksize: int = 3,
        iterations: int = 1,
    ) -> None:
        super().__init__()
        self.operation = operation
        self.shape = shape
        self.ksize = int(ksize)
        self.iterations = int(iterations)
        self.name = "Morfología: {}".format(self._LABELS.get(operation, operation))

    def _apply(self, image: np.ndarray) -> np.ndarray:
        return Morphology.apply(
            image, self.operation, self.shape, self.ksize, self.iterations
        )

    def get_params(self) -> Dict[str, Any]:
        return {
            "operation": self.operation, "shape": self.shape,
            "ksize": self.ksize, "iterations": self.iterations,
        }


# =========================================================================== #
# Pseudocolor / mapas de calor (Iteración 9)
# =========================================================================== #
class PseudocolorCommand(BaseCommand):
    """Aplica un mapa de color (pseudocolor) sobre la intensidad (Iteración 9)."""

    def __init__(self, colormap: int, label: str = "Pseudocolor") -> None:
        super().__init__()
        self.colormap = int(colormap)
        self.name = "Pseudocolor: {}".format(label)

    def _apply(self, image: np.ndarray) -> np.ndarray:
        return Processor.apply_pseudocolor(image, self.colormap)

    def get_params(self) -> Dict[str, Any]:
        return {"colormap": self.colormap}


# =========================================================================== #
# Dominio de la frecuencia (Iteración 9)
# =========================================================================== #
# Nota: el espectro de magnitud (FFT) NO es un comando: es una guía visual que
# se muestra en una vista secundaria del Inspector y nunca entra al historial.
# Solo el filtrado espacial reconstruido (IFFT) se registra como comando.
class FrequencyFilterCommand(BaseCommand):
    """Filtra en el dominio de la frecuencia (Ideal/Butterworth, PB/PA).

    Multiplica la FFT por la máscara paramétrica y reconstruye con IFFT.
    """

    _FAMILY_LABELS = {"ideal": "Ideal", "butterworth": "Butterworth"}
    _MODE_LABELS = {"lowpass": "Pasa-Bajas", "highpass": "Pasa-Altas"}

    def __init__(
        self,
        family: str = "butterworth",
        mode: str = "lowpass",
        radius: float = 40.0,
        order: int = 2,
    ) -> None:
        super().__init__()
        self.family = family
        self.mode = mode
        self.radius = float(radius)
        self.order = int(order)
        self.name = "Frecuencial: {} {}".format(
            self._FAMILY_LABELS.get(family, family),
            self._MODE_LABELS.get(mode, mode),
        )

    def _apply(self, image: np.ndarray) -> np.ndarray:
        return Frequency.filter_image(
            image, self.family, self.mode, self.radius, self.order
        )

    def get_params(self) -> Dict[str, Any]:
        return {
            "family": self.family, "mode": self.mode,
            "radius": self.radius, "order": self.order,
        }


# =========================================================================== #
# Comando de análisis (Sección 4.6)
# =========================================================================== #
class AnalysisCommand(BaseCommand):
    """Analiza la máscara activa y dibuja los rasgos detectados (Req. 4.6).

    Detecta sobre la imagen activa (máscara) y dibuja el overlay sobre
    `background` (la imagen a color original) si se proporciona; en caso
    contrario, sobre la propia máscara coloreada. Tras ejecutarse, `last_count`
    expone el número de objetos para que la GUI lo muestre.
    """

    name = "Análisis de rasgos"

    def __init__(
        self,
        background: Optional[np.ndarray] = None,
        mode: str = "box",
        min_area: int = 1,
        max_area: Optional[int] = None,
    ) -> None:
        super().__init__()
        self._background = None if background is None else background.copy()
        self.mode = mode
        self.min_area = int(min_area)
        self.max_area = None if max_area is None else int(max_area)
        self.last_count = 0  # Se rellena al ejecutar.

    def _apply(self, image: np.ndarray) -> np.ndarray:
        objects = analyze_components(image, self.min_area, self.max_area)
        self.last_count = len(objects)
        return draw_analysis_overlay(
            image, objects, background=self._background, mode=self.mode
        )

    def get_params(self) -> Dict[str, Any]:
        return {"mode": self.mode, "min_area": self.min_area, "max_area": self.max_area}
