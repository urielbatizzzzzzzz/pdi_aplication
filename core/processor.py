"""
core/processor.py  (Sección 4.1 - Preprocesamiento)
===================================================
Lógica matemática PURA de preprocesamiento. **No toca la GUI.**

Todas las funciones reciben y devuelven matrices NumPy en formato OpenCV (BGR o
escala de grises) y nunca mutan la entrada in-place: devuelven una imagen nueva.
Esto las hace seguras para usarse desde el `Command Pattern` y el historial
(memento) sin efectos colaterales.

Contenido (Req. 4.1):
    * Ajuste lineal de brillo/contraste  -> g(x,y) = alpha*f(x,y) + beta
    * Inserción de ruido: Gaussiano, Sal y Pimienta (y Speckle como extra 4.1).
    * Suavizado pasa-bajas: Filtro Gaussiano y Filtro de Mediana, con tamaño de
      kernel dinámico (3, 5, 7, 9...).

Compatibilidad: Python 3.9 (type hinting importado desde `typing`).
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

#: Tamaños de kernel recomendados por la especificación para el suavizado.
ALLOWED_KERNEL_SIZES: Tuple[int, ...] = (3, 5, 7, 9)


def _validate_odd_kernel(ksize: int) -> int:
    """Valida/normaliza el tamaño de kernel: debe ser impar y >= 1.

    Si se recibe un valor par, se ajusta al impar inmediato superior, ya que
    `cv2.GaussianBlur` y `cv2.medianBlur` exigen kernels impares.

    Args:
        ksize: Tamaño de kernel solicitado.

    Returns:
        Un tamaño de kernel impar válido.

    Raises:
        ValueError: si `ksize` es menor que 1.
    """
    if ksize < 1:
        raise ValueError("El tamaño de kernel debe ser >= 1 (recibido: {}).".format(ksize))
    if ksize % 2 == 0:
        ksize += 1  # Forzar impar.
    return ksize


class Processor:
    """Operaciones estáticas de preprocesamiento (brillo, ruido, suavizado)."""

    # ================================================================== #
    # 4.1.a  Brillo y Contraste (ajuste lineal)
    # ================================================================== #
    @staticmethod
    def adjust_brightness_contrast(
        image: np.ndarray, alpha: float = 1.0, beta: float = 0.0
    ) -> np.ndarray:
        """Ajuste lineal: ``g(x,y) = alpha * f(x,y) + beta``.

        Usa `cv2.convertScaleAbs`, que multiplica por `alpha`, suma `beta`,
        toma el valor absoluto y satura a [0, 255] en `uint8` automáticamente.

        Args:
            image: Imagen de entrada (BGR o gris).
            alpha: Ganancia / contraste (1.0 = sin cambio). Típico: 0.0 - 3.0.
            beta: Desplazamiento / brillo (0 = sin cambio). Típico: -100 - 100.

        Returns:
            Nueva imagen con el ajuste aplicado.
        """
        return cv2.convertScaleAbs(image, alpha=alpha, beta=beta)

    # ================================================================== #
    # 4.1.b  Inserción de ruido
    # ================================================================== #
    @staticmethod
    def add_gaussian_noise(
        image: np.ndarray, mean: float = 0.0, sigma: float = 25.0
    ) -> np.ndarray:
        """Añade ruido Gaussiano aditivo.

        Genera ruido ~ N(mean, sigma) del mismo tamaño que la imagen, lo suma
        en aritmética de punto flotante y satura el resultado a [0, 255].

        Args:
            image: Imagen de entrada (BGR o gris).
            mean: Media del ruido.
            sigma: Desviación estándar (intensidad del ruido).

        Returns:
            Nueva imagen con ruido Gaussiano.
        """
        noise = np.random.normal(mean, sigma, image.shape).astype(np.float32)
        noisy = image.astype(np.float32) + noise
        return np.clip(noisy, 0, 255).astype(np.uint8)

    @staticmethod
    def add_salt_pepper_noise(
        image: np.ndarray, amount: float = 0.02, salt_vs_pepper: float = 0.5
    ) -> np.ndarray:
        """Añade ruido de Sal y Pimienta (impulsivo).

        Args:
            image: Imagen de entrada (BGR o gris).
            amount: Proporción total de píxeles afectados (0.0 - 1.0).
            salt_vs_pepper: Fracción de los afectados que serán "sal" (blanco);
                el resto serán "pimienta" (negro).

        Returns:
            Nueva imagen con ruido impulsivo.
        """
        noisy = image.copy()
        total_pixels = image.shape[0] * image.shape[1]

        num_salt = int(total_pixels * amount * salt_vs_pepper)
        num_pepper = int(total_pixels * amount * (1.0 - salt_vs_pepper))

        # Coordenadas aleatorias (fila, columna) para sal y para pimienta.
        salt_coords = (
            np.random.randint(0, image.shape[0], num_salt),
            np.random.randint(0, image.shape[1], num_salt),
        )
        pepper_coords = (
            np.random.randint(0, image.shape[0], num_pepper),
            np.random.randint(0, image.shape[1], num_pepper),
        )

        # Asigna a todos los canales (255 = sal, 0 = pimienta).
        noisy[salt_coords] = 255
        noisy[pepper_coords] = 0
        return noisy

    @staticmethod
    def add_speckle_noise(image: np.ndarray, sigma: float = 0.15) -> np.ndarray:
        """Añade ruido Speckle (multiplicativo): ``g = f + f * n``, n ~ N(0, sigma).

        Incluido por completitud de la Sección 4.1.

        Args:
            image: Imagen de entrada (BGR o gris).
            sigma: Desviación estándar del ruido multiplicativo.

        Returns:
            Nueva imagen con ruido Speckle.
        """
        img_f = image.astype(np.float32)
        noise = np.random.normal(0.0, sigma, image.shape).astype(np.float32)
        noisy = img_f + img_f * noise
        return np.clip(noisy, 0, 255).astype(np.uint8)

    # ================================================================== #
    # 4.1.c  Suavizado pasa-bajas (kernel dinámico)
    # ================================================================== #
    @staticmethod
    def gaussian_blur(
        image: np.ndarray, ksize: int = 5, sigma: float = 0.0
    ) -> np.ndarray:
        """Filtro Gaussiano de suavizado con tamaño de kernel dinámico.

        Args:
            image: Imagen de entrada (BGR o gris).
            ksize: Tamaño del kernel (se normaliza a impar; p. ej. 3, 5, 7, 9).
            sigma: Sigma en X e Y. Si es 0, OpenCV lo deriva del tamaño del
                kernel automáticamente.

        Returns:
            Nueva imagen suavizada.
        """
        k = _validate_odd_kernel(ksize)
        return cv2.GaussianBlur(image, (k, k), sigmaX=sigma, sigmaY=sigma)

    @staticmethod
    def median_blur(image: np.ndarray, ksize: int = 5) -> np.ndarray:
        """Filtro de Mediana (eficaz contra ruido Sal y Pimienta).

        Args:
            image: Imagen de entrada (BGR o gris).
            ksize: Tamaño del kernel (se normaliza a impar; p. ej. 3, 5, 7, 9).

        Returns:
            Nueva imagen suavizada.
        """
        k = _validate_odd_kernel(ksize)
        return cv2.medianBlur(image, k)

    # ================================================================== #
    # 4.2  Operaciones duales: aritméticas y lógicas (imagen vs operando)
    # ================================================================== #
    @staticmethod
    def arithmetic_add(image: np.ndarray, operand: np.ndarray) -> np.ndarray:
        """Suma saturada de dos imágenes: ``cv2.add`` (clampa a 255)."""
        matched = _match_operand(image, operand)
        return cv2.add(image, matched)

    @staticmethod
    def arithmetic_subtract(image: np.ndarray, operand: np.ndarray) -> np.ndarray:
        """Resta saturada de dos imágenes: ``cv2.subtract`` (clampa a 0)."""
        matched = _match_operand(image, operand)
        return cv2.subtract(image, matched)

    @staticmethod
    def bitwise_and(image: np.ndarray, operand: np.ndarray) -> np.ndarray:
        """AND lógico bit a bit (típico para aplicar una máscara)."""
        matched = _match_operand(image, operand)
        return cv2.bitwise_and(image, matched)

    @staticmethod
    def bitwise_or(image: np.ndarray, operand: np.ndarray) -> np.ndarray:
        """OR lógico bit a bit."""
        matched = _match_operand(image, operand)
        return cv2.bitwise_or(image, matched)

    @staticmethod
    def bitwise_xor(image: np.ndarray, operand: np.ndarray) -> np.ndarray:
        """XOR lógico bit a bit (diferencias entre imagen y operando)."""
        matched = _match_operand(image, operand)
        return cv2.bitwise_xor(image, matched)

    # ================================================================== #
    # 4.2  Espacios de color y extracción de canales
    # ================================================================== #
    @staticmethod
    def to_grayscale(image: np.ndarray) -> np.ndarray:
        """Convierte a escala de grises (1 canal). Si ya es gris, copia."""
        if image.ndim == 2:
            return image.copy()
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    @staticmethod
    def apply_pseudocolor(image: np.ndarray, colormap: int = cv2.COLORMAP_JET) -> np.ndarray:
        """Aplica pseudocolor (mapa de calor) a una imagen en escala de grises.

        La imagen se convierte primero a un único canal de intensidad y luego se
        colorea con `cv2.applyColorMap`, produciendo una imagen BGR donde el color
        codifica la intensidad (útil para resaltar regiones, p. ej. COLORMAP_JET
        o COLORMAP_HOT).

        Args:
            image: Imagen de entrada (BGR o gris).
            colormap: Constante ``cv2.COLORMAP_*`` a aplicar.

        Returns:
            Nueva imagen BGR de 3 canales con el pseudocolor aplicado.
        """
        gray = Processor.to_grayscale(image)
        return cv2.applyColorMap(gray, int(colormap))

    @staticmethod
    def extract_channel(image: np.ndarray, space: str, channel: int) -> np.ndarray:
        """Extrae un canal individual como imagen en escala de grises.

        Args:
            image: Imagen de entrada (BGR o gris).
            space: Espacio de color: ``"RGB"`` o ``"HSV"``.
            channel: Índice del canal a extraer (0, 1, 2).
                * RGB -> 0=R, 1=G, 2=B
                * HSV -> 0=H, 1=S, 2=V

        Returns:
            Matriz de un solo canal con el plano solicitado.

        Raises:
            ValueError: si el espacio o el índice no son válidos.
        """
        if channel not in (0, 1, 2):
            raise ValueError("Índice de canal inválido: {}".format(channel))

        # Si la imagen ya es gris no hay canales que separar: se devuelve igual.
        if image.ndim == 2:
            return image.copy()

        space = space.upper()
        if space == "HSV":
            converted = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        elif space == "RGB":
            # La imagen del pipeline está en BGR: pasamos a RGB para indexar
            # 0=R, 1=G, 2=B de forma intuitiva.
            converted = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            raise ValueError("Espacio de color no soportado: '{}'.".format(space))

        # `.copy()` para devolver un arreglo contiguo e independiente (no una vista).
        return converted[:, :, channel].copy()

    # ================================================================== #
    # 4.3  Operaciones geométricas
    # ================================================================== #
    @staticmethod
    def rotate(image: np.ndarray, angle: float, scale: float = 1.0) -> np.ndarray:
        """Rota la imagen un ángulo libre (grados) en torno a su centro.

        El lienzo de salida se EXPANDE para no recortar las esquinas tras la
        rotación (se recalculan ancho/alto del bounding box resultante).

        Args:
            image: Imagen de entrada.
            angle: Ángulo en grados (positivo = antihorario).
            scale: Factor de escala aplicado durante la rotación.

        Returns:
            Nueva imagen rotada.
        """
        h, w = image.shape[:2]
        center = (w / 2.0, h / 2.0)
        matrix = cv2.getRotationMatrix2D(center, angle, scale)

        # Nuevas dimensiones para que quepa la imagen rotada completa.
        cos = abs(matrix[0, 0])
        sin = abs(matrix[0, 1])
        new_w = int((h * sin) + (w * cos))
        new_h = int((h * cos) + (w * sin))

        # Reajustar la traslación para centrar en el nuevo lienzo.
        matrix[0, 2] += (new_w / 2.0) - center[0]
        matrix[1, 2] += (new_h / 2.0) - center[1]

        return cv2.warpAffine(image, matrix, (max(1, new_w), max(1, new_h)))

    @staticmethod
    def scale(image: np.ndarray, fx: float = 1.0, fy: float = 1.0) -> np.ndarray:
        """Escala la imagen por factores independientes en X e Y.

        Usa interpolación de área al reducir (mejor antialiasing) y lineal al
        ampliar.

        Args:
            image: Imagen de entrada.
            fx: Factor horizontal (>0).
            fy: Factor vertical (>0).

        Returns:
            Nueva imagen escalada.
        """
        fx = max(0.01, float(fx))
        fy = max(0.01, float(fy))
        interp = cv2.INTER_AREA if (fx < 1.0 or fy < 1.0) else cv2.INTER_LINEAR
        return cv2.resize(image, None, fx=fx, fy=fy, interpolation=interp)

    @staticmethod
    def shear(image: np.ndarray, shear_x: float = 0.0, shear_y: float = 0.0) -> np.ndarray:
        """Aplica cizallamiento (shear) en X e Y mediante una afín.

        El lienzo de salida se amplía para acomodar el sesgo y no recortar.

        Args:
            image: Imagen de entrada.
            shear_x: Factor de cizalla horizontal (sesgo en X).
            shear_y: Factor de cizalla vertical (sesgo en Y).

        Returns:
            Nueva imagen cizallada.
        """
        h, w = image.shape[:2]
        matrix = np.array(
            [[1.0, shear_x, 0.0], [shear_y, 1.0, 0.0]], dtype=np.float32
        )
        new_w = int(w + abs(shear_x) * h)
        new_h = int(h + abs(shear_y) * w)
        return cv2.warpAffine(image, matrix, (max(1, new_w), max(1, new_h)))

    # ================================================================== #
    # 4.4  Segmentación por color
    # ================================================================== #
    @staticmethod
    def threshold_otsu(image: np.ndarray) -> np.ndarray:
        """Umbralizado binario automático por el método de Otsu.

        Convierte a gris si hace falta y deja que Otsu elija el umbral óptimo.

        Returns:
            Máscara binaria (0/255) de un canal.
        """
        gray = Processor.to_grayscale(image)
        _, binary = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        return binary

    @staticmethod
    def threshold_adaptive(
        image: np.ndarray,
        block_size: int = 11,
        c: float = 2.0,
        method: str = "gaussian",
    ) -> np.ndarray:
        """Umbralizado adaptativo (media o gaussiano) por vecindad local.

        Args:
            image: Imagen de entrada (se convierte a gris).
            block_size: Tamaño de la vecindad (impar y >= 3).
            c: Constante restada a la media/ponderada del vecindario.
            method: ``"mean"`` o ``"gaussian"``.

        Returns:
            Máscara binaria (0/255) de un canal.
        """
        gray = Processor.to_grayscale(image)

        # block_size debe ser impar y como mínimo 3.
        block_size = int(block_size)
        if block_size < 3:
            block_size = 3
        if block_size % 2 == 0:
            block_size += 1

        adaptive_method = (
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C
            if method == "gaussian"
            else cv2.ADAPTIVE_THRESH_MEAN_C
        )
        return cv2.adaptiveThreshold(
            gray, 255, adaptive_method, cv2.THRESH_BINARY, block_size, float(c)
        )

    @staticmethod
    def color_mask_hsv(
        image: np.ndarray,
        h_min: int, h_max: int,
        s_min: int, s_max: int,
        v_min: int, v_max: int,
    ) -> np.ndarray:
        """Crea una máscara HSV con `cv2.inRange` y lógica **wrap-around** en H.

        El canal H en OpenCV recorre 0..179 de forma circular (el rojo está en
        ambos extremos). Cuando ``h_min > h_max`` el rango "da la vuelta", por lo
        que se construyen DOS sub-rangos —``[h_min, 179]`` y ``[0, h_max]``— y se
        combinan con OR. Si ``h_min <= h_max`` basta un único `inRange`.

        Args:
            image: Imagen de entrada (si es gris se promueve a BGR para no fallar).
            h_min, h_max: Límites de Matiz (0..179).
            s_min, s_max: Límites de Saturación (0..255).
            v_min, v_max: Límites de Valor (0..255).

        Returns:
            Máscara binaria (0/255) de un canal.
        """
        # HSV requiere 3 canales: si llega una imagen gris, se promueve a BGR.
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        if h_min <= h_max:
            lower = np.array([h_min, s_min, v_min], dtype=np.uint8)
            upper = np.array([h_max, s_max, v_max], dtype=np.uint8)
            return cv2.inRange(hsv, lower, upper)

        # --- Wrap-around: el matiz cruza el límite 179 -> 0 --------------- #
        lower1 = np.array([h_min, s_min, v_min], dtype=np.uint8)
        upper1 = np.array([179, s_max, v_max], dtype=np.uint8)
        lower2 = np.array([0, s_min, v_min], dtype=np.uint8)
        upper2 = np.array([h_max, s_max, v_max], dtype=np.uint8)

        mask1 = cv2.inRange(hsv, lower1, upper1)
        mask2 = cv2.inRange(hsv, lower2, upper2)
        return cv2.bitwise_or(mask1, mask2)


# --------------------------------------------------------------------------- #
# Helper de compatibilización para operaciones duales
# --------------------------------------------------------------------------- #
def _channels(image: np.ndarray) -> int:
    """Número de canales de una matriz (1 si es 2D)."""
    return 1 if image.ndim == 2 else image.shape[2]


def _match_operand(image: np.ndarray, operand: np.ndarray) -> np.ndarray:
    """Adapta `operand` para que sea compatible con `image` en una op dual.

    La imagen del Canvas y la del Buffer pueden diferir en tamaño y/o número de
    canales (p. ej. una máscara en escala de grises contra una imagen BGR). Esta
    función reconcilia ambas:
        1. Reescala el operando al alto/ancho de `image` (vecino más cercano,
           para preservar máscaras binarias sin introducir valores intermedios).
        2. Iguala el número de canales (gris<->BGR) según corresponda.

    Devuelve siempre una copia/lista para usarse en la operación; nunca muta
    las entradas.

    Args:
        image: Imagen de referencia (define forma y canales de destino).
        operand: Segunda imagen (buffer/máscara) a compatibilizar.

    Returns:
        Operando reescalado y con los mismos canales que `image`.
    """
    matched = operand

    # 1) Igualar dimensiones espaciales (HxW).
    if matched.shape[:2] != image.shape[:2]:
        matched = cv2.resize(
            matched,
            (image.shape[1], image.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )

    # 2) Igualar número de canales.
    img_ch = _channels(image)
    op_ch = _channels(matched)
    if img_ch == op_ch:
        return matched
    if img_ch == 3 and op_ch == 1:
        return cv2.cvtColor(matched, cv2.COLOR_GRAY2BGR)
    if img_ch == 1 and op_ch == 3:
        return cv2.cvtColor(matched, cv2.COLOR_BGR2GRAY)
    if img_ch == 3 and op_ch == 4:
        return cv2.cvtColor(matched, cv2.COLOR_BGRA2BGR)
    if img_ch == 1 and op_ch == 4:
        return cv2.cvtColor(matched, cv2.COLOR_BGRA2GRAY)

    # Caso no contemplado: devolver tal cual (OpenCV lanzará error explícito).
    return matched
