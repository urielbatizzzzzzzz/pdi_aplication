"""
gui/styles.py
=============
Configuración cosmética centralizada del sistema PDI.

Separa de la lógica de la vista (`app.py` / `components.py`) todo lo relativo a:
    * Modo de apariencia y tema de color por defecto.
    * Geometría de la ventana y del Splitter.
    * Paleta de colores (sash, canvas, textos, botones neutros).
    * Paddings/márgenes base.
    * Especificaciones tipográficas (fuentes), creadas de forma perezosa con
      `Style.font(...)` porque `CTkFont` requiere que exista la raíz Tk.

Compatibilidad: Python 3.9 (type hinting importado desde `typing`).
"""

from __future__ import annotations

from typing import Dict, Tuple

import customtkinter as ctk


class Style:
    """Contenedor estático de constantes de presentación."""

    # --- Apariencia global ------------------------------------------- #
    DEFAULT_APPEARANCE: str = "dark"
    DEFAULT_COLOR_THEME: str = "blue"

    # --- Ventana ------------------------------------------------------ #
    WINDOW_TITLE: str = "Sistema de Procesamiento Digital de Imágenes (PDI) - ESCOM"
    WINDOW_SIZE: str = "1320x780"
    WINDOW_MIN_SIZE: Tuple[int, int] = (1000, 620)

    # --- Layout 3 columnas (estilo Affinity Photo) ------------------- #
    TOOLBOX_WIDTH: int = 138    # Columna izquierda (selector de herramienta).
    INSPECTOR_WIDTH: int = 322  # Columna derecha (Inspector + Capas).
    TOPBAR_HEIGHT: int = 46     # Barra superior de acciones globales.

    # --- Esquinas (aspecto sobrio: poco redondeo) -------------------- #
    CORNER_RADIUS: int = 4
    CORNER_RADIUS_SM: int = 3
    BORDER_WIDTH: int = 1

    # --- Paleta oscura profunda -------------------------------------- #
    APP_BG: str = "#121316"          # Fondo global.
    TOPBAR_BG: str = "#1b1d21"       # Barra superior.
    PANEL_BG: str = "#1b1d21"        # Toolbox / inspector.
    PANEL_BG_ALT: str = "#23262b"    # Tarjetas / secciones internas.
    BORDER_COLOR: str = "#34383f"    # Bordes sobrios.
    CANVAS_BG: str = "#0d0e10"       # Lienzo (negro profundo).
    TOOL_ACTIVE_FG: str = "#2c5f9e"  # Herramienta activa (toolbox).
    TOOL_ACTIVE_HOVER: str = "#356cb0"
    TOOL_INACTIVE_FG: str = "transparent"
    TOOL_INACTIVE_HOVER: str = "#2a2d33"

    PLACEHOLDER_TEXT_COLOR: str = "#5c626b"
    HINT_TEXT_COLOR: str = "#8b929c"
    SUBTLE_TEXT_COLOR: str = "#6b717a"
    BUTTON_NEUTRAL_FG: str = "#2a2d33"
    BUTTON_NEUTRAL_HOVER: str = "#34383f"

    # --- Compat. (constantes del splitter anterior, ya sin uso) ------- #
    SIDEBAR_MIN_WIDTH: int = 240
    SIDEBAR_MAX_WIDTH: int = 620
    SIDEBAR_START_WIDTH: int = 320
    SASH_WIDTH: int = 6
    SASH_CURSOR: str = "sb_h_double_arrow"
    SASH_COLOR: str = "#34383f"
    SASH_COLOR_HOVER: str = "#4a4f57"

    # --- Paddings base ------------------------------------------------ #
    PAD_X: int = 12
    PAD_Y: int = 6

    # --- Tipografía (especificaciones; se instancian con .font()) ----- #
    _FONTS: Dict[str, Dict] = {
        "title": {"size": 16, "weight": "bold"},
        "section": {"size": 13, "weight": "bold"},
        "count": {"size": 14, "weight": "bold"},
        "value": {"size": 13},
        "slider_title": {"size": 12, "weight": "bold"},
        "hint": {"size": 11},
        "placeholder": {"size": 16},
        "tool": {"size": 11, "weight": "bold"},
        "panel_title": {"size": 14, "weight": "bold"},
    }

    @staticmethod
    def font(name: str) -> ctk.CTkFont:
        """Crea (perezosamente) un `CTkFont` a partir de una clave de `_FONTS`.

        Debe invocarse después de instanciar la ventana raíz (`ctk.CTk`).
        """
        spec = Style._FONTS.get(name, {})
        return ctk.CTkFont(**spec)
