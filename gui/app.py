"""
gui/app.py
==========
Ventana principal del sistema PDI (CustomTkinter) — rediseño "Affinity Photo".

Layout de 3 columnas (+ barra superior de acciones globales):

    +---------------------------------------------------------------+
    |  TOPBAR: título · Cargar · Guardar · Deshacer · Rehacer        |
    +----------+--------------------------------------+-------------+
    | TOOLBOX  |            WORKSPACE (Canvas)         |  INSPECTOR  |
    | (tools)  |        zoom / paneo de solo vista     |  Propiedades|
    |          |                                       |  ----------- |
    |          |                                       |  Capas /     |
    |          |                                       |  Buffers     |
    +----------+--------------------------------------+-------------+

Modelo de estado y APILAMIENTO (Bugfix 1)
-----------------------------------------
Cada operación se confirma con un botón "Aplicar" (o acción directa) que ejecuta
el comando sobre `HistoryManager.current` (el ESTADO ACTUAL), nunca sobre la
imagen original. Como `HistoryManager.execute` aplica el comando sobre la imagen
vigente y la apila, los filtros se encadenan de forma natural: se puede aplicar
Ruido Gaussiano y, sobre ese resultado, Sal y Pimienta.

La previsualización se calcula siempre sobre una copia reducida del estado
ACTUAL (`_preview_small`), por lo que también refleja el encadenamiento.

Controles de precisión (Reingeniería 2)
---------------------------------------
* Variables continuas (alpha, beta, intensidades, ángulos…) -> `NumericSlider`
  (slider + caja numérica sincronizados).
* Variables discretas (kernel, iteraciones, bloque…) -> `CTkSegmentedButton` /
  `CTkOptionMenu`.

Compatibilidad: Python 3.14 / NumPy 2.x.
"""

from __future__ import annotations

from tkinter import filedialog, messagebox
from typing import Callable, List, Optional

import customtkinter as ctk
import cv2
import numpy as np

from core.analysis import analyze_components
from core.commands import (
    AdaptiveThresholdCommand,
    AddCommand,
    AnalysisCommand,
    BaseCommand,
    BitwiseAndCommand,
    BitwiseOrCommand,
    BitwiseXorCommand,
    BrightnessContrastCommand,
    ChannelCommand,
    ColorMaskCommand,
    FrequencyFilterCommand,
    GaussianBlurCommand,
    GaussianNoiseCommand,
    GrayscaleCommand,
    MedianBlurCommand,
    MorphologyCommand,
    OtsuThresholdCommand,
    PseudocolorCommand,
    RotateCommand,
    SaltPepperNoiseCommand,
    ScaleCommand,
    ShearCommand,
    SpeckleNoiseCommand,
    SubtractCommand,
)
from core.frequency import (
    FAMILY_BUTTERWORTH,
    FAMILY_IDEAL,
    MODE_HIGHPASS,
    MODE_LOWPASS,
    Frequency,
)
from core.history_manager import HistoryManager
from core.workspace import Workspace
from gui.components import (
    HistogramView,
    NumericSlider,
    SpectrumView,
    ToolTip,
    WorkspaceCanvas,
)
from gui.styles import Style
from utils.file_handler import FileHandler

# Apariencia global: tema oscuro profundo (requisito 3).
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme(Style.DEFAULT_COLOR_THEME)


class App(ctk.CTk):
    """Ventana raíz de la aplicación PDI (layout de 3 columnas)."""

    SAVE_FILETYPES = [
        ("PNG", "*.png"),
        ("JPEG", "*.jpg *.jpeg"),
        ("BMP", "*.bmp"),
        ("TIFF", "*.tif *.tiff"),
        ("WEBP", "*.webp"),
    ]

    # --- Previsualización -------------------------------------------- #
    PREVIEW_MAX_DIM = 720
    DEBOUNCE_MS = 15

    # --- Rangos (variables continuas) -------------------------------- #
    ALPHA_MIN, ALPHA_MAX, ALPHA_INIT = 0.0, 3.0, 1.0
    BETA_MIN, BETA_MAX, BETA_INIT = -127.0, 127.0, 0.0
    GNOISE_MIN, GNOISE_MAX, GNOISE_INIT = 0.0, 100.0, 0.0
    SPNOISE_MIN, SPNOISE_MAX, SPNOISE_INIT = 0.0, 0.1, 0.0
    SPECKLE_MIN, SPECKLE_MAX, SPECKLE_INIT = 0.0, 0.6, 0.0

    # --- Discretos --------------------------------------------------- #
    KERNEL_SIZES = ("3", "5", "7", "9")
    BUFFER_PLACEHOLDER = "(sin buffers)"
    ADAPTIVE_BLOCKS = ("3", "5", "7", "9", "11", "15")
    ADAPTIVE_METHODS = ("Media", "Gaussiana")
    MORPH_SHAPES = {"Rectángulo": "rect", "Cruz": "cross", "Elipse": "ellipse"}
    MORPH_OPS = {
        "Erosión": "erode", "Dilatación": "dilate", "Apertura": "open",
        "Cierre": "close", "Gradiente": "gradient", "Top Hat": "tophat",
        "Black Hat": "blackhat",
    }
    MORPH_KERNELS = ("3", "5", "7", "9")
    MORPH_ITERATIONS = ("1", "2", "3", "4", "5")
    DRAW_MODES = {"Cajas": "box", "Círculos": "circle", "Ambos": "both"}

    HSV_DEFAULTS = {
        "h_min": 0, "h_max": 179, "s_min": 0, "s_max": 255, "v_min": 0, "v_max": 255,
    }

    # --- Pseudocolor / mapas de calor (Iteración 9) ------------------- #
    COLORMAPS = {
        "Jet": cv2.COLORMAP_JET,
        "Hot": cv2.COLORMAP_HOT,
        "Turbo": cv2.COLORMAP_TURBO,
        "Viridis": cv2.COLORMAP_VIRIDIS,
        "Magma": cv2.COLORMAP_MAGMA,
        "Ocean": cv2.COLORMAP_OCEAN,
        "Rainbow": cv2.COLORMAP_RAINBOW,
    }

    # --- Frecuencia (Iteración 9) ------------------------------------- #
    FREQ_FAMILIES = {"Ideal": FAMILY_IDEAL, "Butterworth": FAMILY_BUTTERWORTH}
    FREQ_MODES = {"Pasa-bajas": MODE_LOWPASS, "Pasa-altas": MODE_HIGHPASS}

    # --- Suavizado (Iteración 10): tipo seleccionable para previsualizar - #
    SMOOTH_TYPES = ("Gaussiano", "Mediana")

    # --- Cuentagotas HSV (Iteración 10): tolerancias por canal -------- #
    HSV_TOL = {"h": 10, "s": 50, "v": 50}

    # --- Filtro de área del análisis (Iteración 10) ------------------- #
    MIN_AREA_MIN, MIN_AREA_MAX, MIN_AREA_INIT = 0.0, 5000.0, 20.0
    MAX_AREA_MIN, MAX_AREA_MAX, MAX_AREA_INIT = 100.0, 60000.0, 60000.0

    # Herramientas del Toolbox (clave interna, etiqueta visible).
    TOOLS = [
        ("adjust", "Ajustes"),
        ("noise", "Ruido"),
        ("smooth", "Suavizado"),
        ("color", "Color"),
        ("geometry", "Geometría"),
        ("segment", "Segmentación"),
        ("morph", "Morfología"),
        ("frequency", "Frecuencia"),
        ("analysis", "Análisis"),
        ("history", "Historial"),
    ]

    # Descripciones para los tooltips del Toolbox.
    TOOL_TIPS = {
        "adjust": "Brillo y contraste, con histograma comparativo.",
        "noise": "Inserta ruido (Gaussiano, Sal y Pimienta, Speckle). Encadenable.",
        "smooth": "Suavizado pasa-bajas (Gaussiano / Mediana).",
        "color": "Escala de grises, extracción de canales y pseudocolor.",
        "geometry": "Rotación, escala y cizalla.",
        "segment": "Umbralizado (Otsu/adaptativo) y máscaras HSV con cuentagotas.",
        "morph": "Operaciones morfológicas con kernel e iteraciones.",
        "frequency": "Dominio de Fourier: espectro y filtros Ideal/Butterworth.",
        "analysis": "Detección de objetos por contornos e histograma.",
        "history": "Lista de operaciones aplicadas (pila del historial).",
    }

    # Ayuda contextual mostrada en el panel inferior del Inspector.
    HELP_TEXTS = {
        "adjust": (
            "AJUSTES\nModifica brillo (beta, desplaza la intensidad) y contraste "
            "(alpha, la amplifica). Arrastra los sliders para previsualizar y pulsa "
            "«Aplicar ajuste» para fijarlo. Doble clic en un slider = reset."
        ),
        "noise": (
            "RUIDO\nAñade ruido para pruebas de filtrado. Gaussiano (sigma), Sal y "
            "Pimienta (densidad) y Speckle (sigma). Los ruidos se ENCADENAN: cada "
            "«Aplicar» actúa sobre el resultado anterior."
        ),
        "smooth": (
            "SUAVIZADO\nFiltros pasa-bajas que reducen ruido. Elige el tipo "
            "(Gaussiano o Mediana) y el tamaño de kernel (mayor = más borroso). "
            "La vista previa se actualiza al cambiar cualquier parámetro."
        ),
        "color": (
            "COLOR\nConvierte a escala de grises, extrae un canal (RGB o HSV) o "
            "aplica un pseudocolor (mapa de calor) que codifica la intensidad con "
            "color. Útil para resaltar regiones."
        ),
        "geometry": (
            "GEOMETRÍA\nTransforma el lienzo: rotación (°), escala (factor) y "
            "cizalla (sesgo X/Y). El lienzo se expande para no recortar. "
            "Previsualiza con los sliders y pulsa «Aplicar»."
        ),
        "segment": (
            "SEGMENTACIÓN\nSepara objetos del fondo. Otsu (automático), adaptativo "
            "(umbral local) o máscara HSV por color. CUENTAGOTAS: pulsa el botón y "
            "haz clic en un color de la imagen; los rangos HSV se ajustan solos."
        ),
        "morph": (
            "MORFOLOGÍA\nLimpia o engrosa máscaras binarias. Elige forma y tamaño "
            "de kernel, operación (Apertura quita ruido, Cierre rellena huecos…) e "
            "iteraciones. Aplícalo sobre una máscara."
        ),
        "frequency": (
            "FRECUENCIA (Fourier)\nFiltra por frecuencias. RADIO = frecuencia de "
            "corte (radio en el espectro): bajo = sólo deja el centro. ORDEN "
            "(solo Butterworth) = qué tan brusca es la transición. El recuadro "
            "superior muestra en oscuro lo que el filtro elimina."
        ),
        "analysis": (
            "ANÁLISIS\nCuenta y mide objetos por sus contornos externos. Usa "
            "«Área mínima/máxima» para descartar manchas diminutas o gigantes "
            "(ruido) antes de contar. Elige cajas o círculos y pulsa «Analizar»."
        ),
        "history": (
            "HISTORIAL\nLista las operaciones aplicadas (hasta 10). El último paso "
            "está resaltado. Usa Deshacer/Rehacer (o Ctrl+Z / Ctrl+Y) para navegar."
        ),
    }

    def __init__(self) -> None:
        super().__init__()

        self.title(Style.WINDOW_TITLE)
        self.geometry(Style.WINDOW_SIZE)
        self.minsize(*Style.WINDOW_MIN_SIZE)
        self.configure(fg_color=Style.APP_BG)

        # --- Lógica de negocio ---------------------------------------- #
        self.history = HistoryManager()
        self.workspace = Workspace()
        self._original_image: Optional[np.ndarray] = None

        # --- Estado de previsualización ------------------------------- #
        self._preview_small: Optional[np.ndarray] = None
        self._pending_render: Optional[Callable[[], None]] = None
        self._debounce_job: Optional[str] = None

        # --- Registros de UI ------------------------------------------ #
        self._numeric_inputs: List[NumericSlider] = []
        self._tool_panels: dict = {}
        self._tool_buttons: dict = {}
        self._histograms: dict = {}  # clave de herramienta -> HistogramView
        self._spectrum_view: Optional[SpectrumView] = None
        self._help_box: Optional[ctk.CTkTextbox] = None
        self._history_list: Optional[ctk.CTkScrollableFrame] = None
        self._tool_titles = {key: label for key, label in self.TOOLS}
        self._active_tool: Optional[str] = None

        # --- Rejilla raíz: topbar arriba; toolbox | workspace | inspector #
        self.grid_columnconfigure(0, weight=0)  # Toolbox (fijo).
        self.grid_columnconfigure(1, weight=1)  # Workspace (expande).
        self.grid_columnconfigure(2, weight=0)  # Inspector (fijo).
        self.grid_rowconfigure(0, weight=0)     # Topbar.
        self.grid_rowconfigure(1, weight=1)     # Cuerpo.

        self._build_topbar()
        self._build_toolbox()
        self._build_workspace()
        self._build_inspector()

        self._bind_shortcuts()
        self._select_tool("adjust")
        self._refresh_history_buttons()
        self._refresh_buffer_menu()

    # ================================================================== #
    # Atajos de teclado
    # ================================================================== #
    def _bind_shortcuts(self) -> None:
        """Ctrl+Z = Deshacer, Ctrl+Y / Ctrl+Shift+Z = Rehacer (globales)."""
        self.bind_all("<Control-z>", lambda _e: self._on_undo())
        self.bind_all("<Control-Z>", lambda _e: self._on_undo())
        self.bind_all("<Control-y>", lambda _e: self._on_redo())
        self.bind_all("<Control-Y>", lambda _e: self._on_redo())
        self.bind_all("<Control-Shift-Z>", lambda _e: self._on_redo())

    # ================================================================== #
    # Barra superior (acciones globales)
    # ================================================================== #
    def _build_topbar(self) -> None:
        bar = ctk.CTkFrame(
            self, height=Style.TOPBAR_HEIGHT, corner_radius=0, fg_color=Style.TOPBAR_BG
        )
        bar.grid(row=0, column=0, columnspan=3, sticky="ew")
        bar.grid_propagate(False)
        bar.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            bar, text="PDI · ESCOM", anchor="w", font=Style.font("title"),
        ).grid(row=0, column=0, sticky="w", padx=14)

        actions = ctk.CTkFrame(bar, fg_color="transparent")
        actions.grid(row=0, column=1, sticky="e", padx=10)

        # Comparar con el original: muestra el estado cero mientras se mantiene
        # pulsado el botón (ButtonPress/Release), sin tocar el historial.
        self.original_button = ctk.CTkButton(
            actions, text="Mantener para ver Original", width=178, height=28,
            corner_radius=Style.CORNER_RADIUS_SM,
            fg_color=Style.BUTTON_NEUTRAL_FG, hover_color=Style.BUTTON_NEUTRAL_HOVER,
        )
        self.original_button.grid(row=0, column=0, padx=(0, 12), pady=8)
        self.original_button.bind("<ButtonPress-1>", self._show_original_hold, add="+")
        self.original_button.bind("<ButtonRelease-1>", self._restore_after_hold, add="+")
        ToolTip(self.original_button, "Mantén pulsado para comparar con la imagen original (estado cero).")

        self.load_button = self._topbar_button(actions, "Cargar", self._on_load_image, 1)
        ToolTip(self.load_button, "Abre una imagen desde disco como base nueva.")
        self.save_button = self._topbar_button(actions, "Guardar", self._on_save_image, 2)
        ToolTip(self.save_button, "Exporta el resultado actual del lienzo.")
        self.undo_button = self._topbar_button(actions, "Deshacer", self._on_undo, 3)
        ToolTip(self.undo_button, "Deshace la última operación (hasta 10 pasos).")
        self.redo_button = self._topbar_button(actions, "Rehacer", self._on_redo, 4)
        ToolTip(self.redo_button, "Rehace la operación deshecha.")

    def _topbar_button(self, parent, text, command, col) -> ctk.CTkButton:
        btn = ctk.CTkButton(
            parent, text=text, width=88, height=28,
            corner_radius=Style.CORNER_RADIUS_SM, command=command,
        )
        btn.grid(row=0, column=col, padx=4, pady=8)
        return btn

    # ================================================================== #
    # Columna izquierda: Toolbox
    # ================================================================== #
    def _build_toolbox(self) -> None:
        box = ctk.CTkFrame(
            self, width=Style.TOOLBOX_WIDTH, corner_radius=0, fg_color=Style.PANEL_BG,
        )
        box.grid(row=1, column=0, sticky="nsew")
        box.grid_propagate(False)
        box.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            box, text="HERRAMIENTAS", anchor="w",
            font=Style.font("tool"), text_color=Style.SUBTLE_TEXT_COLOR,
        ).grid(row=0, column=0, sticky="ew", padx=12, pady=(14, 6))

        for i, (key, label) in enumerate(self.TOOLS, start=1):
            btn = ctk.CTkButton(
                box, text=label, anchor="w", height=34,
                corner_radius=Style.CORNER_RADIUS_SM,
                fg_color=Style.TOOL_INACTIVE_FG, hover_color=Style.TOOL_INACTIVE_HOVER,
                command=lambda k=key: self._select_tool(k),
            )
            btn.grid(row=i, column=0, sticky="ew", padx=8, pady=2)
            if key in self.TOOL_TIPS:
                ToolTip(btn, self.TOOL_TIPS[key])
            self._tool_buttons[key] = btn

    def _select_tool(self, key: str) -> None:
        """Activa una herramienta: muestra su panel en el Inspector."""
        if key == self._active_tool:
            return
        # Al cambiar de herramienta se cancela el cuentagotas si estaba activo.
        if self.workspace_view.is_picking():
            self.workspace_view.disable_pick()
            self.eyedropper_button.configure(fg_color=Style.BUTTON_NEUTRAL_FG)

        if self._active_tool is not None:
            self._tool_panels[self._active_tool].grid_remove()
        self._tool_panels[key].grid(row=0, column=0, sticky="nsew")
        self._active_tool = key

        for k, btn in self._tool_buttons.items():
            active = k == key
            btn.configure(
                fg_color=Style.TOOL_ACTIVE_FG if active else Style.TOOL_INACTIVE_FG,
                hover_color=Style.TOOL_ACTIVE_HOVER if active else Style.TOOL_INACTIVE_HOVER,
            )
        self._inspector_title.configure(text=self._tool_titles[key])
        self._update_help(key)
        # Descarta cualquier previsualización pendiente del panel anterior.
        self._show_current()
        # Refresca el histograma, espectro e historial del panel recién activado.
        self._refresh_histograms()
        self._refresh_spectrum()
        self._refresh_history_list()

    # ================================================================== #
    # Columna central: Workspace (Canvas)
    # ================================================================== #
    def _build_workspace(self) -> None:
        self.workspace_view = WorkspaceCanvas(
            self, corner_radius=0, fg_color=Style.CANVAS_BG
        )
        self.workspace_view.grid(row=1, column=1, sticky="nsew", padx=1)

    # ================================================================== #
    # Columna derecha: Inspector (Propiedades) + Capas/Buffers
    # ================================================================== #
    def _build_inspector(self) -> None:
        inspector = ctk.CTkFrame(
            self, width=Style.INSPECTOR_WIDTH, corner_radius=0, fg_color=Style.PANEL_BG,
        )
        inspector.grid(row=1, column=2, sticky="nsew")
        inspector.grid_propagate(False)
        inspector.grid_columnconfigure(0, weight=1)
        # Mitad superior (propiedades) y mitad inferior (capas) se reparten el alto.
        inspector.grid_rowconfigure(1, weight=1)
        inspector.grid_rowconfigure(4, weight=1)

        # --- Título dinámico de propiedades --------------------------- #
        self._inspector_title = ctk.CTkLabel(
            inspector, text="Propiedades", anchor="w", font=Style.font("panel_title"),
        )
        self._inspector_title.grid(row=0, column=0, sticky="ew", padx=14, pady=(12, 4))

        # --- Contenedor desplazable con los paneles de cada herramienta - #
        self._props = ctk.CTkScrollableFrame(inspector, fg_color="transparent")
        self._props.grid(row=1, column=0, sticky="nsew", padx=6)
        self._props.grid_columnconfigure(0, weight=1)

        self._tool_panels["adjust"] = self._build_panel_adjust(self._props)
        self._tool_panels["noise"] = self._build_panel_noise(self._props)
        self._tool_panels["smooth"] = self._build_panel_smooth(self._props)
        self._tool_panels["color"] = self._build_panel_color(self._props)
        self._tool_panels["geometry"] = self._build_panel_geometry(self._props)
        self._tool_panels["segment"] = self._build_panel_segment(self._props)
        self._tool_panels["morph"] = self._build_panel_morph(self._props)
        self._tool_panels["frequency"] = self._build_panel_frequency(self._props)
        self._tool_panels["analysis"] = self._build_panel_analysis(self._props)
        self._tool_panels["history"] = self._build_panel_history(self._props)
        for panel in self._tool_panels.values():
            panel.grid(row=0, column=0, sticky="nsew")
            panel.grid_remove()

        # --- Separador ------------------------------------------------ #
        ctk.CTkFrame(
            inspector, height=Style.BORDER_WIDTH, fg_color=Style.BORDER_COLOR,
            corner_radius=0,
        ).grid(row=2, column=0, sticky="ew", padx=10, pady=(8, 0))

        ctk.CTkLabel(
            inspector, text="Capas / Buffers", anchor="w", font=Style.font("panel_title"),
        ).grid(row=3, column=0, sticky="ew", padx=14, pady=(8, 4))

        # --- Gestor permanente de capas/buffers ----------------------- #
        layers = ctk.CTkScrollableFrame(inspector, fg_color="transparent")
        layers.grid(row=4, column=0, sticky="nsew", padx=6, pady=(0, 8))
        layers.grid_columnconfigure(0, weight=1)
        self._build_layers(layers)

        # --- Ayuda contextual (parte inferior del Inspector) ---------- #
        ctk.CTkFrame(
            inspector, height=Style.BORDER_WIDTH, fg_color=Style.BORDER_COLOR,
            corner_radius=0,
        ).grid(row=5, column=0, sticky="ew", padx=10, pady=(2, 0))
        ctk.CTkLabel(
            inspector, text="Ayuda", anchor="w", font=Style.font("panel_title"),
        ).grid(row=6, column=0, sticky="ew", padx=14, pady=(6, 2))
        self._help_box = ctk.CTkTextbox(
            inspector, height=108, wrap="word", corner_radius=Style.CORNER_RADIUS_SM,
            fg_color=Style.PANEL_BG_ALT, font=Style.font("hint"),
        )
        self._help_box.grid(row=7, column=0, sticky="ew", padx=10, pady=(0, 10))
        self._help_box.configure(state="disabled")

    def _update_help(self, key: str) -> None:
        """Refresca el panel de ayuda con la explicación de la herramienta."""
        if self._help_box is None:
            return
        text = self.HELP_TEXTS.get(key, "")
        self._help_box.configure(state="normal")
        self._help_box.delete("1.0", "end")
        self._help_box.insert("1.0", text)
        self._help_box.configure(state="disabled")

    # ------------------------------------------------------------------ #
    # Helpers de construcción
    # ------------------------------------------------------------------ #
    def _panel(self) -> ctk.CTkFrame:
        frame = ctk.CTkFrame(self._props, fg_color="transparent")
        frame.grid_columnconfigure(0, weight=1)
        return frame

    def _num(self, parent: ctk.CTkBaseClass, **kwargs) -> NumericSlider:
        """Crea un `NumericSlider` y lo registra para reseteo global."""
        widget = NumericSlider(parent, **kwargs)
        self._numeric_inputs.append(widget)
        return widget

    def _section(self, parent: ctk.CTkBaseClass, text: str) -> None:
        ctk.CTkLabel(
            parent, text=text, anchor="w", font=Style.font("section"),
        ).pack(padx=4, pady=(10, 2), fill="x")

    def _hint(self, parent: ctk.CTkBaseClass, text: str) -> None:
        ctk.CTkLabel(
            parent, text=text, anchor="w", justify="left",
            text_color=Style.SUBTLE_TEXT_COLOR, font=Style.font("hint"),
        ).pack(padx=4, pady=(0, 2), fill="x")

    def _apply_button(self, parent: ctk.CTkBaseClass, text: str, command) -> ctk.CTkButton:
        btn = ctk.CTkButton(
            parent, text=text, height=32, corner_radius=Style.CORNER_RADIUS_SM,
            command=command,
        )
        btn.pack(padx=4, pady=(6, 4), fill="x")
        return btn

    def _histogram(self, parent: ctk.CTkBaseClass, key: str) -> None:
        """Crea un `HistogramView` para la herramienta `key` y lo registra."""
        self._section(parent, "Histograma (Original vs Resultado)")
        view = HistogramView(parent)
        view.pack(padx=4, pady=(2, 6), fill="x")
        self._histograms[key] = view

    # ------------------------------------------------------------------ #
    # Paneles de herramientas
    # ------------------------------------------------------------------ #
    def _build_panel_adjust(self, parent) -> ctk.CTkFrame:
        p = self._panel()
        self._hint(p, "Ajusta y pulsa «Aplicar». Cada aplicación apila sobre el resultado actual.")
        self.contrast_slider = self._num(
            p, text="Contraste (alpha)", from_=self.ALPHA_MIN, to=self.ALPHA_MAX,
            init_value=self.ALPHA_INIT, value_format="{:.2f}",
            tooltip="g = alpha·f + beta. 1.00 = sin cambio.",
            command=lambda _v: self._preview(self._make_brightness_contrast),
        )
        self.contrast_slider.pack(padx=4, pady=(6, 6), fill="x")
        self.brightness_slider = self._num(
            p, text="Brillo (beta)", from_=self.BETA_MIN, to=self.BETA_MAX,
            init_value=self.BETA_INIT, value_format="{:.0f}",
            tooltip="Desplazamiento aditivo de intensidad. 0 = sin cambio.",
            command=lambda _v: self._preview(self._make_brightness_contrast),
        )
        self.brightness_slider.pack(padx=4, pady=6, fill="x")
        self._apply_button(p, "Aplicar ajuste", self._apply_adjust)
        self._histogram(p, "adjust")
        return p

    def _build_panel_noise(self, parent) -> ctk.CTkFrame:
        p = self._panel()
        self._hint(p, "Los ruidos se encadenan: aplica uno y luego otro sobre el resultado.")

        self._section(p, "Ruido Gaussiano")
        self.gnoise_slider = self._num(
            p, text="Sigma", from_=self.GNOISE_MIN, to=self.GNOISE_MAX,
            init_value=self.GNOISE_INIT, value_format="{:.0f}",
            command=lambda _v: self._preview(self._make_gaussian_noise),
        )
        self.gnoise_slider.pack(padx=4, pady=4, fill="x")
        self._apply_button(p, "Aplicar Gaussiano", self._apply_gaussian_noise)

        self._section(p, "Ruido Sal y Pimienta")
        self.spnoise_slider = self._num(
            p, text="Densidad", from_=self.SPNOISE_MIN, to=self.SPNOISE_MAX,
            init_value=self.SPNOISE_INIT, value_format="{:.3f}",
            command=lambda _v: self._preview(self._make_saltpepper_noise),
        )
        self.spnoise_slider.pack(padx=4, pady=4, fill="x")
        self._apply_button(p, "Aplicar Sal y Pimienta", self._apply_saltpepper_noise)

        self._section(p, "Ruido Speckle")
        self.speckle_slider = self._num(
            p, text="Sigma", from_=self.SPECKLE_MIN, to=self.SPECKLE_MAX,
            init_value=self.SPECKLE_INIT, value_format="{:.2f}",
            command=lambda _v: self._preview(self._make_speckle_noise),
        )
        self.speckle_slider.pack(padx=4, pady=4, fill="x")
        self._apply_button(p, "Aplicar Speckle", self._apply_speckle_noise)
        return p

    def _build_panel_smooth(self, parent) -> ctk.CTkFrame:
        p = self._panel()
        self._hint(p, "Tipo de filtro")
        self.smooth_type_selector = ctk.CTkSegmentedButton(
            p, values=list(self.SMOOTH_TYPES),
            command=lambda _v: self._preview(self._make_smooth),
        )
        self.smooth_type_selector.set("Gaussiano")
        self.smooth_type_selector.pack(padx=4, pady=(2, 8), fill="x")

        self._hint(p, "Tamaño de kernel (discreto)")
        self.kernel_selector = ctk.CTkSegmentedButton(
            p, values=list(self.KERNEL_SIZES),
            command=lambda _v: self._preview(self._make_smooth),
        )
        self.kernel_selector.set("5")
        self.kernel_selector.pack(padx=4, pady=(2, 8), fill="x")
        self._apply_button(p, "Aplicar suavizado", self._apply_smooth)
        return p

    def _build_panel_color(self, parent) -> ctk.CTkFrame:
        p = self._panel()
        self._apply_button(p, "Convertir a escala de grises", self._apply_grayscale)

        self._section(p, "Extraer canal · RGB")
        rgb = ctk.CTkFrame(p, fg_color="transparent")
        rgb.pack(padx=4, pady=2, fill="x")
        rgb.grid_columnconfigure((0, 1, 2), weight=1)
        for col, label in enumerate(("R", "G", "B")):
            ctk.CTkButton(
                rgb, text=label, height=30, corner_radius=Style.CORNER_RADIUS_SM,
                command=lambda i=col, lb=label: self._apply_channel("RGB", i, lb),
            ).grid(row=0, column=col, padx=2, sticky="ew")

        self._section(p, "Extraer canal · HSV")
        hsv = ctk.CTkFrame(p, fg_color="transparent")
        hsv.pack(padx=4, pady=2, fill="x")
        hsv.grid_columnconfigure((0, 1, 2), weight=1)
        for col, label in enumerate(("H", "S", "V")):
            ctk.CTkButton(
                hsv, text=label, height=30, corner_radius=Style.CORNER_RADIUS_SM,
                command=lambda i=col, lb=label: self._apply_channel("HSV", i, lb),
            ).grid(row=0, column=col, padx=2, sticky="ew")

        self._section(p, "Pseudocolor / Mapa de calor")
        self._hint(p, "Colorea la intensidad con un mapa de color (cv2.applyColorMap).")
        self.colormap_selector = ctk.CTkOptionMenu(
            p, values=list(self.COLORMAPS.keys()),
            command=lambda _v: self._preview(self._make_pseudocolor),
        )
        self.colormap_selector.set("Jet")
        self.colormap_selector.pack(padx=4, pady=(0, 4), fill="x")
        self._apply_button(p, "Aplicar pseudocolor", self._apply_pseudocolor)
        return p

    def _build_panel_geometry(self, parent) -> ctk.CTkFrame:
        p = self._panel()
        self._section(p, "Rotación")
        self.angle_slider = self._num(
            p, text="Ángulo (°)", from_=-180.0, to=180.0, init_value=0.0,
            value_format="{:.0f}",
            command=lambda _v: self._preview(self._make_rotate),
        )
        self.angle_slider.pack(padx=4, pady=4, fill="x")
        self._apply_button(p, "Aplicar rotación", self._apply_rotate)

        self._section(p, "Escala")
        self.scale_slider = self._num(
            p, text="Factor", from_=0.1, to=3.0, init_value=1.0, value_format="{:.2f}",
            command=lambda _v: self._preview(self._make_scale),
        )
        self.scale_slider.pack(padx=4, pady=4, fill="x")
        self._apply_button(p, "Aplicar escala", self._apply_scale)

        self._section(p, "Cizalla")
        self.shearx_slider = self._num(
            p, text="Cizalla X", from_=-0.5, to=0.5, init_value=0.0, value_format="{:.2f}",
            command=lambda _v: self._preview(self._make_shear),
        )
        self.shearx_slider.pack(padx=4, pady=4, fill="x")
        self.sheary_slider = self._num(
            p, text="Cizalla Y", from_=-0.5, to=0.5, init_value=0.0, value_format="{:.2f}",
            command=lambda _v: self._preview(self._make_shear),
        )
        self.sheary_slider.pack(padx=4, pady=4, fill="x")
        self._apply_button(p, "Aplicar cizalla", self._apply_shear)
        return p

    def _build_panel_segment(self, parent) -> ctk.CTkFrame:
        p = self._panel()
        self._section(p, "Umbralizado")
        self._apply_button(p, "Umbral de Otsu", self._apply_otsu)

        self._hint(p, "Adaptativo · tamaño de bloque (discreto)")
        self.adaptive_block_selector = ctk.CTkSegmentedButton(
            p, values=list(self.ADAPTIVE_BLOCKS),
            command=lambda _v: self._preview(self._make_adaptive),
        )
        self.adaptive_block_selector.set("11")
        self.adaptive_block_selector.pack(padx=4, pady=(0, 6), fill="x")
        self.adaptive_method_selector = ctk.CTkSegmentedButton(
            p, values=list(self.ADAPTIVE_METHODS),
            command=lambda _v: self._preview(self._make_adaptive),
        )
        self.adaptive_method_selector.set("Gaussiana")
        self.adaptive_method_selector.pack(padx=4, pady=(0, 6), fill="x")
        self.adaptive_c_slider = self._num(
            p, text="Constante C", from_=-15.0, to=15.0, init_value=2.0,
            value_format="{:.0f}",
            command=lambda _v: self._preview(self._make_adaptive),
        )
        self.adaptive_c_slider.pack(padx=4, pady=4, fill="x")
        self._apply_button(p, "Aplicar adaptativo", self._apply_adaptive)

        self._section(p, "Color Masking (HSV)")
        self._hint(p, "H_min > H_max activa wrap-around (rojos).")
        # Cuentagotas: muestrea un color del lienzo y ajusta los rangos solo.
        self.eyedropper_button = ctk.CTkButton(
            p, text="🎯  Cuentagotas (clic en la imagen)", height=30,
            corner_radius=Style.CORNER_RADIUS_SM,
            fg_color=Style.BUTTON_NEUTRAL_FG, hover_color=Style.BUTTON_NEUTRAL_HOVER,
            command=self._toggle_eyedropper,
        )
        self.eyedropper_button.pack(padx=4, pady=(2, 6), fill="x")
        ToolTip(
            self.eyedropper_button,
            "Pulsa y luego haz clic en un color de la imagen; H/S/V se ajustan con tolerancia.",
        )
        self.hsv_sliders = {}
        hsv_specs = [
            ("h_min", "H min", 0, 179), ("h_max", "H max", 0, 179),
            ("s_min", "S min", 0, 255), ("s_max", "S max", 0, 255),
            ("v_min", "V min", 0, 255), ("v_max", "V max", 0, 255),
        ]
        for key, label, lo, hi in hsv_specs:
            slider = self._num(
                p, text=label, from_=float(lo), to=float(hi),
                init_value=float(self.HSV_DEFAULTS[key]), value_format="{:.0f}",
                command=lambda _v: self._preview(self._make_color_mask),
            )
            slider.pack(padx=4, pady=3, fill="x")
            self.hsv_sliders[key] = slider
        self._apply_button(p, "Aplicar máscara al lienzo", self._apply_color_mask)
        ctk.CTkButton(
            p, text="Guardar máscara en Buffer", height=30,
            corner_radius=Style.CORNER_RADIUS_SM,
            fg_color=Style.BUTTON_NEUTRAL_FG, hover_color=Style.BUTTON_NEUTRAL_HOVER,
            command=self._save_mask_to_buffer,
        ).pack(padx=4, pady=4, fill="x")
        return p

    def _build_panel_morph(self, parent) -> ctk.CTkFrame:
        p = self._panel()
        self._hint(p, "Forma del kernel (discreta)")
        self.morph_shape_selector = ctk.CTkSegmentedButton(
            p, values=list(self.MORPH_SHAPES.keys()),
            command=lambda _v: self._preview(self._make_morphology),
        )
        self.morph_shape_selector.set("Elipse")
        self.morph_shape_selector.pack(padx=4, pady=(0, 6), fill="x")

        self._hint(p, "Tamaño del kernel (discreto)")
        self.morph_kernel_selector = ctk.CTkSegmentedButton(
            p, values=list(self.MORPH_KERNELS),
            command=lambda _v: self._preview(self._make_morphology),
        )
        self.morph_kernel_selector.set("5")
        self.morph_kernel_selector.pack(padx=4, pady=(0, 6), fill="x")

        self._hint(p, "Operación")
        self.morph_op_selector = ctk.CTkOptionMenu(
            p, values=list(self.MORPH_OPS.keys()),
            command=lambda _v: self._preview(self._make_morphology),
        )
        self.morph_op_selector.set("Apertura")
        self.morph_op_selector.pack(padx=4, pady=(0, 6), fill="x")

        self._hint(p, "Iteraciones (discreta)")
        self.morph_iter_selector = ctk.CTkOptionMenu(
            p, values=list(self.MORPH_ITERATIONS),
            command=lambda _v: self._preview(self._make_morphology),
        )
        self.morph_iter_selector.set("1")
        self.morph_iter_selector.pack(padx=4, pady=(0, 6), fill="x")

        self._apply_button(p, "Aplicar morfología", self._apply_morphology)
        return p

    def _build_panel_frequency(self, parent) -> ctk.CTkFrame:
        p = self._panel()
        self._hint(p, "Procesamiento en el dominio de Fourier (sobre intensidad).")

        # --- Vista secundaria: espectro de magnitud con la máscara ---- #
        self._section(p, "Espectro (guía visual de la máscara)")
        self._hint(p, "Las zonas oscuras son las frecuencias que el filtro corta.")
        self._spectrum_view = SpectrumView(p)
        self._spectrum_view.pack(padx=4, pady=(2, 8), fill="x")

        self._section(p, "Filtro paramétrico")
        # Familia y tipo agrupados (controles lógicos juntos).
        self._hint(p, "Familia · Tipo")
        self.freq_family_selector = ctk.CTkSegmentedButton(
            p, values=list(self.FREQ_FAMILIES.keys()),
            command=lambda _v: self._on_freq_family_change(),
        )
        self.freq_family_selector.set("Butterworth")
        self.freq_family_selector.pack(padx=4, pady=(0, 4), fill="x")

        self.freq_mode_selector = ctk.CTkSegmentedButton(
            p, values=list(self.FREQ_MODES.keys()),
            command=lambda _v: self._preview(self._make_frequency_filter),
        )
        self.freq_mode_selector.set("Pasa-bajas")
        self.freq_mode_selector.pack(padx=4, pady=(0, 8), fill="x")

        self.freq_radius_slider = self._num(
            p, text="Radio de corte", from_=1.0, to=300.0, init_value=40.0,
            value_format="{:.0f}",
            tooltip="Frecuencia de corte (radio en el espectro). Ver panel de ayuda.",
            command=lambda _v: self._preview(self._make_frequency_filter),
        )
        self.freq_radius_slider.pack(padx=4, pady=4, fill="x")

        self.freq_order_slider = self._num(
            p, text="Orden (suavidad)", from_=1.0, to=10.0, init_value=2.0,
            value_format="{:.0f}", step=1.0,
            tooltip="Orden n del Butterworth (pendiente de la transición). Ver ayuda.",
            command=lambda _v: self._preview(self._make_frequency_filter),
        )
        self.freq_order_slider.pack(padx=4, pady=4, fill="x")

        self._freq_apply_btn = self._apply_button(
            p, "Aplicar filtro frecuencial", self._apply_frequency_filter
        )
        return p

    def _on_freq_family_change(self) -> None:
        """El 'Orden' sólo aplica a Butterworth: se oculta para el filtro Ideal."""
        if self.freq_family_selector.get() == "Ideal":
            self.freq_order_slider.pack_forget()
        else:
            # Reinsertar el 'Orden' justo antes del botón Aplicar.
            self.freq_order_slider.pack(
                padx=4, pady=4, fill="x", before=self._freq_apply_btn
            )
        self._preview(self._make_frequency_filter)

    def _build_panel_analysis(self, parent) -> ctk.CTkFrame:
        p = self._panel()
        self.object_count_label = ctk.CTkLabel(
            p, text="Total de objetos detectados: —", anchor="w", font=Style.font("count"),
        )
        self.object_count_label.pack(padx=4, pady=(6, 6), fill="x")

        self._section(p, "Filtro de área (descarta ruido)")
        self.min_area_slider = self._num(
            p, text="Área mínima (px)", from_=self.MIN_AREA_MIN, to=self.MIN_AREA_MAX,
            init_value=self.MIN_AREA_INIT, value_format="{:.0f}",
            tooltip="Descarta contornos más pequeños que este área.",
            command=lambda _v: self._preview_analysis(),
        )
        self.min_area_slider.pack(padx=4, pady=4, fill="x")
        self.max_area_slider = self._num(
            p, text="Área máxima (px)", from_=self.MAX_AREA_MIN, to=self.MAX_AREA_MAX,
            init_value=self.MAX_AREA_INIT, value_format="{:.0f}",
            tooltip="Descarta contornos más grandes que este área (tope = sin límite).",
            command=lambda _v: self._preview_analysis(),
        )
        self.max_area_slider.pack(padx=4, pady=4, fill="x")

        self._hint(p, "Dibujar")
        self.draw_mode_selector = ctk.CTkSegmentedButton(
            p, values=list(self.DRAW_MODES.keys()),
            command=lambda _v: self._preview_analysis(),
        )
        self.draw_mode_selector.set("Cajas")
        self.draw_mode_selector.pack(padx=4, pady=(0, 6), fill="x")

        self._hint(p, "Fondo del overlay")
        self.draw_bg_selector = ctk.CTkSegmentedButton(
            p, values=["Máscara", "Buffer activo"],
            command=lambda _v: self._preview_analysis(),
        )
        self.draw_bg_selector.set("Máscara")
        self.draw_bg_selector.pack(padx=4, pady=(0, 6), fill="x")

        self._apply_button(p, "Analizar y dibujar rasgos", self._apply_analysis)
        self._histogram(p, "analysis")
        return p

    def _build_panel_history(self, parent) -> ctk.CTkFrame:
        p = self._panel()
        self._hint(p, "Operaciones aplicadas (de la más antigua a la más reciente, máx. 10).")
        self._history_list = ctk.CTkScrollableFrame(
            p, fg_color=Style.PANEL_BG_ALT, corner_radius=Style.CORNER_RADIUS_SM,
            height=360,
        )
        self._history_list.pack(padx=4, pady=4, fill="both", expand=True)
        self._history_list.grid_columnconfigure(0, weight=1)
        return p

    def _build_layers(self, parent: ctk.CTkBaseClass) -> None:
        self.buffer_name_entry = ctk.CTkEntry(
            parent, placeholder_text="Nombre (opcional, ej. Máscara A)",
            corner_radius=Style.CORNER_RADIUS_SM,
        )
        self.buffer_name_entry.pack(padx=4, pady=(4, 4), fill="x")
        ctk.CTkButton(
            parent, text="Guardar estado en Buffer", height=30,
            corner_radius=Style.CORNER_RADIUS_SM, command=self._on_save_buffer,
        ).pack(padx=4, pady=2, fill="x")

        self._hint(parent, "Buffer activo")
        self.buffer_menu = ctk.CTkOptionMenu(parent, values=[self.BUFFER_PLACEHOLDER])
        self.buffer_menu.pack(padx=4, pady=(0, 4), fill="x")
        ctk.CTkButton(
            parent, text="Eliminar buffer", height=30,
            corner_radius=Style.CORNER_RADIUS_SM,
            fg_color=Style.BUTTON_NEUTRAL_FG, hover_color=Style.BUTTON_NEUTRAL_HOVER,
            command=self._on_delete_buffer,
        ).pack(padx=4, pady=2, fill="x")

        self._section(parent, "Operaciones (Lienzo ⊕ Buffer)")
        arith = ctk.CTkFrame(parent, fg_color="transparent")
        arith.pack(padx=4, pady=2, fill="x")
        arith.grid_columnconfigure((0, 1), weight=1)
        ctk.CTkButton(
            arith, text="Suma", height=30, corner_radius=Style.CORNER_RADIUS_SM,
            command=lambda: self._apply_dual(AddCommand),
        ).grid(row=0, column=0, padx=(0, 3), sticky="ew")
        ctk.CTkButton(
            arith, text="Resta", height=30, corner_radius=Style.CORNER_RADIUS_SM,
            command=lambda: self._apply_dual(SubtractCommand),
        ).grid(row=0, column=1, padx=(3, 0), sticky="ew")

        logic = ctk.CTkFrame(parent, fg_color="transparent")
        logic.pack(padx=4, pady=4, fill="x")
        logic.grid_columnconfigure((0, 1, 2), weight=1)
        ctk.CTkButton(
            logic, text="AND", height=30, corner_radius=Style.CORNER_RADIUS_SM,
            command=lambda: self._apply_dual(BitwiseAndCommand),
        ).grid(row=0, column=0, padx=(0, 3), sticky="ew")
        ctk.CTkButton(
            logic, text="OR", height=30, corner_radius=Style.CORNER_RADIUS_SM,
            command=lambda: self._apply_dual(BitwiseOrCommand),
        ).grid(row=0, column=1, padx=3, sticky="ew")
        ctk.CTkButton(
            logic, text="XOR", height=30, corner_radius=Style.CORNER_RADIUS_SM,
            command=lambda: self._apply_dual(BitwiseXorCommand),
        ).grid(row=0, column=2, padx=(3, 0), sticky="ew")

    # ================================================================== #
    # Carga / guardado
    # ================================================================== #
    def _on_load_image(self) -> None:
        path = filedialog.askopenfilename(
            title="Seleccionar imagen", filetypes=FileHandler.supported_filetypes()
        )
        if not path:
            return
        try:
            image = FileHandler.load(path, color=True)
        except (FileNotFoundError, IOError, ValueError) as exc:
            messagebox.showerror("Error al cargar", str(exc))
            return
        self.history.set_initial(image)
        self._original_image = image.copy()
        self._after_state_change()

    def _on_save_image(self) -> None:
        if not self.history.has_image():
            messagebox.showinfo("Sin imagen", "No hay imagen activa para guardar.")
            return
        path = filedialog.asksaveasfilename(
            title="Guardar imagen", defaultextension=".png", filetypes=self.SAVE_FILETYPES,
        )
        if not path:
            return
        try:
            FileHandler.save(path, self.history.current)
        except (IOError, ValueError) as exc:
            messagebox.showerror("Error al guardar", str(exc))
            return
        messagebox.showinfo("Guardado", "Imagen guardada en:\n{}".format(path))

    # ================================================================== #
    # Comparar con el original (mantener pulsado)
    # ================================================================== #
    def _show_original_hold(self, _event: object) -> None:
        """Mientras se mantiene pulsado: muestra el estado cero (original)."""
        if self._original_image is not None:
            self.workspace_view.display(self._original_image)

    def _restore_after_hold(self, _event: object) -> None:
        """Al soltar: vuelve al estado actual del lienzo."""
        if self.history.has_image():
            self.workspace_view.display(self.history.current)

    # ================================================================== #
    # Previsualización (sobre el estado ACTUAL) y aplicación (apila)
    # ================================================================== #
    def _downscale(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        longest = max(h, w)
        if longest <= self.PREVIEW_MAX_DIM:
            return image
        scale = self.PREVIEW_MAX_DIM / float(longest)
        new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
        return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)

    def _schedule_render(self, render_fn: Callable[[], None]) -> None:
        """Agenda (con debounce) la función de render de previsualización activa."""
        self._pending_render = render_fn
        if self._debounce_job is not None:
            self.after_cancel(self._debounce_job)
        self._debounce_job = self.after(self.DEBOUNCE_MS, self._render_preview)

    def _render_preview(self) -> None:
        """Callback debounced: ejecuta el render pendiente (sea cual sea)."""
        self._debounce_job = None
        if self._pending_render is not None:
            self._pending_render()

    def _preview(self, factory: Callable[[], BaseCommand]) -> None:
        """Previsualiza `factory` sobre una copia reducida del estado ACTUAL.

        Todas las herramientas paramétricas usan esta vía para que NINGÚN filtro
        requiera pulsar «Aplicar» para ver su efecto.
        """
        if self._preview_small is None:
            return
        self._schedule_render(lambda: self._render_factory_preview(factory))

    def _render_factory_preview(self, factory: Callable[[], BaseCommand]) -> None:
        if self._preview_small is None:
            return
        try:
            preview = factory().execute(self._preview_small)
        except Exception:  # noqa: BLE001 - una previsualización no debe crashear la GUI
            return
        self.workspace_view.display(preview)
        # Misma cadencia (debounce) para la guía del espectro frecuencial.
        self._refresh_spectrum()

    def _preview_analysis(self) -> None:
        """Previsualiza el análisis a resolución COMPLETA (los contornos y el

        filtrado por área dependen de la escala real, por lo que no se reduce).
        """
        if not self.history.has_image():
            return
        self._schedule_render(self._render_analysis_preview)

    def _render_analysis_preview(self) -> None:
        cur = self.history.current
        if cur is None:
            return
        command = self._make_analysis()
        try:
            preview = command.execute(cur)
        except Exception:  # noqa: BLE001
            return
        self.workspace_view.display(preview)
        self._set_object_count(command.last_count)

    def _apply(self, command: BaseCommand) -> None:
        """Ejecuta `command` sobre el estado ACTUAL y lo apila (encadenamiento)."""
        if not self.history.has_image():
            messagebox.showinfo("Sin imagen", "Cargue una imagen primero.")
            return
        result = self.history.execute(command)
        self._after_state_change()

    def _cancel_preview(self) -> None:
        if self._debounce_job is not None:
            self.after_cancel(self._debounce_job)
            self._debounce_job = None
        self._pending_render = None

    def _show_current(self) -> None:
        """Descarta la previsualización pendiente y muestra el estado actual."""
        self._cancel_preview()
        if self.history.has_image():
            self.workspace_view.display(self.history.current)

    def _after_state_change(self) -> None:
        """Tras cambiar el estado (aplicar/undo/redo/carga): refresca todo."""
        cur = self.history.current
        self._preview_small = self._downscale(cur) if cur is not None else None
        self._cancel_preview()
        self._reset_inputs()
        if cur is not None:
            self.workspace_view.display(cur)
        self._refresh_history_buttons()
        self._update_object_count()
        self._refresh_histograms()
        self._refresh_spectrum()
        self._refresh_history_list()

    def _refresh_histograms(self) -> None:
        """Actualiza el histograma de la herramienta activa (Original vs Resultado)."""
        view = self._histograms.get(self._active_tool)
        if view is not None:
            view.update_histogram(self._original_image, self.history.current)

    def _refresh_history_list(self) -> None:
        """Reconstruye la lista textual de la pila del historial."""
        if self._history_list is None:
            return
        for child in self._history_list.winfo_children():
            child.destroy()

        labels = self.history.history_labels()
        if not labels:
            ctk.CTkLabel(
                self._history_list, text="(sin operaciones)", anchor="w",
                text_color=Style.SUBTLE_TEXT_COLOR, font=Style.font("hint"),
            ).grid(row=0, column=0, sticky="ew", padx=6, pady=4)
            return

        last = len(labels) - 1
        for i, name in enumerate(labels):
            is_last = i == last
            row = ctk.CTkFrame(
                self._history_list,
                fg_color=Style.TOOL_ACTIVE_FG if is_last else "transparent",
                corner_radius=Style.CORNER_RADIUS_SM,
            )
            row.grid(row=i, column=0, sticky="ew", padx=2, pady=1)
            row.grid_columnconfigure(1, weight=1)
            ctk.CTkLabel(
                row, text="{}.".format(i + 1), width=22, anchor="e",
                text_color=Style.HINT_TEXT_COLOR, font=Style.font("hint"),
            ).grid(row=0, column=0, padx=(6, 4), pady=2)
            ctk.CTkLabel(
                row, text=name, anchor="w", font=Style.font("hint"),
            ).grid(row=0, column=1, sticky="w", padx=(0, 6), pady=2)

    # ================================================================== #
    # Cuentagotas HSV (eyedropper)
    # ================================================================== #
    def _toggle_eyedropper(self) -> None:
        """Activa/desactiva el modo cuentagotas para muestrear un color del lienzo."""
        if self.workspace_view.is_picking():
            self.workspace_view.disable_pick()
            self.eyedropper_button.configure(fg_color=Style.BUTTON_NEUTRAL_FG)
            return
        if not self.history.has_image():
            messagebox.showinfo("Sin imagen", "Cargue una imagen primero.")
            return
        # Mostrar el estado actual a resolución completa para muestrear con precisión.
        self._show_current()
        self.workspace_view.enable_pick(self._on_color_picked)
        self.eyedropper_button.configure(fg_color=Style.TOOL_ACTIVE_FG)

    def _on_color_picked(self, col: int, row: int) -> None:
        """Recibe el píxel elegido y ajusta los 6 sliders HSV con tolerancia."""
        self.workspace_view.disable_pick()
        self.eyedropper_button.configure(fg_color=Style.BUTTON_NEUTRAL_FG)

        image = self.history.current
        if image is None:
            return
        if image.ndim != 3 or image.shape[2] != 3:
            messagebox.showinfo(
                "Cuentagotas", "El cuentagotas necesita una imagen a color (BGR)."
            )
            return
        if not (0 <= row < image.shape[0] and 0 <= col < image.shape[1]):
            return

        # Convertir el píxel BGR a HSV (OpenCV: H 0..179, S/V 0..255).
        bgr = np.uint8([[image[row, col]]])
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[0, 0]
        h, s, v = int(hsv[0]), int(hsv[1]), int(hsv[2])
        th, ts, tv = self.HSV_TOL["h"], self.HSV_TOL["s"], self.HSV_TOL["v"]

        self.hsv_sliders["h_min"].set_silent(max(0, h - th))
        self.hsv_sliders["h_max"].set_silent(min(179, h + th))
        self.hsv_sliders["s_min"].set_silent(max(0, s - ts))
        self.hsv_sliders["s_max"].set_silent(min(255, s + ts))
        self.hsv_sliders["v_min"].set_silent(max(0, v - tv))
        self.hsv_sliders["v_max"].set_silent(min(255, v + tv))
        # Previsualizar la máscara resultante de inmediato.
        self._preview(self._make_color_mask)

    def _refresh_spectrum(self) -> None:
        """Refresca la vista del espectro si la herramienta activa es Frecuencia."""
        if self._active_tool != "frequency" or self._spectrum_view is None:
            return
        if self._preview_small is None:
            self._spectrum_view.update_spectrum(None)
            return
        try:
            vis = Frequency.masked_spectrum(
                self._preview_small,
                self.FREQ_FAMILIES[self.freq_family_selector.get()],
                self.FREQ_MODES[self.freq_mode_selector.get()],
                self.freq_radius_slider.get(),
                int(self.freq_order_slider.get()),
            )
        except Exception:  # noqa: BLE001 - el espectro es una guía, no debe romper la GUI
            return
        self._spectrum_view.update_spectrum(vis)

    def _reset_inputs(self) -> None:
        """Devuelve todos los `NumericSlider` a su valor neutro (sin callbacks)."""
        for widget in self._numeric_inputs:
            widget.reset()

    # ================================================================== #
    # Factories de comandos (variables continuas)
    # ================================================================== #
    def _make_brightness_contrast(self) -> BaseCommand:
        return BrightnessContrastCommand(self.contrast_slider.get(), self.brightness_slider.get())

    def _make_gaussian_noise(self) -> BaseCommand:
        return GaussianNoiseCommand(mean=0.0, sigma=self.gnoise_slider.get())

    def _make_saltpepper_noise(self) -> BaseCommand:
        return SaltPepperNoiseCommand(amount=self.spnoise_slider.get())

    def _make_speckle_noise(self) -> BaseCommand:
        return SpeckleNoiseCommand(sigma=self.speckle_slider.get())

    def _make_rotate(self) -> BaseCommand:
        return RotateCommand(self.angle_slider.get())

    def _make_scale(self) -> BaseCommand:
        factor = self.scale_slider.get()
        return ScaleCommand(factor, factor)

    def _make_shear(self) -> BaseCommand:
        return ShearCommand(self.shearx_slider.get(), self.sheary_slider.get())

    def _make_color_mask(self) -> BaseCommand:
        return ColorMaskCommand(
            int(self.hsv_sliders["h_min"].get()), int(self.hsv_sliders["h_max"].get()),
            int(self.hsv_sliders["s_min"].get()), int(self.hsv_sliders["s_max"].get()),
            int(self.hsv_sliders["v_min"].get()), int(self.hsv_sliders["v_max"].get()),
        )

    def _make_frequency_filter(self) -> BaseCommand:
        return FrequencyFilterCommand(
            family=self.FREQ_FAMILIES[self.freq_family_selector.get()],
            mode=self.FREQ_MODES[self.freq_mode_selector.get()],
            radius=self.freq_radius_slider.get(),
            order=int(self.freq_order_slider.get()),
        )

    def _make_smooth(self) -> BaseCommand:
        ksize = int(self.kernel_selector.get())
        if self.smooth_type_selector.get() == "Mediana":
            return MedianBlurCommand(ksize)
        return GaussianBlurCommand(ksize)

    def _make_adaptive(self) -> BaseCommand:
        block = int(self.adaptive_block_selector.get())
        c = self.adaptive_c_slider.get()
        method = "gaussian" if self.adaptive_method_selector.get() == "Gaussiana" else "mean"
        return AdaptiveThresholdCommand(block, c, method)

    def _make_morphology(self) -> BaseCommand:
        operation = self.MORPH_OPS[self.morph_op_selector.get()]
        shape = self.MORPH_SHAPES[self.morph_shape_selector.get()]
        ksize = int(self.morph_kernel_selector.get())
        iterations = int(self.morph_iter_selector.get())
        return MorphologyCommand(operation, shape, ksize, iterations)

    def _make_pseudocolor(self) -> BaseCommand:
        label = self.colormap_selector.get()
        return PseudocolorCommand(self.COLORMAPS[label], label)

    def _make_analysis(self) -> AnalysisCommand:
        background = None
        if self.draw_bg_selector.get() == "Buffer activo":
            background = self.workspace.get(self.buffer_menu.get())
        mode = self.DRAW_MODES[self.draw_mode_selector.get()]
        min_area = int(self.min_area_slider.get())
        max_val = int(self.max_area_slider.get())
        # En el tope del rango el límite superior se interpreta como "sin límite".
        max_area = None if max_val >= int(self.MAX_AREA_MAX) else max_val
        return AnalysisCommand(
            background=background, mode=mode, min_area=min_area, max_area=max_area
        )

    # ================================================================== #
    # Acciones "Aplicar"
    # ================================================================== #
    def _apply_adjust(self) -> None:
        self._apply(self._make_brightness_contrast())

    def _apply_gaussian_noise(self) -> None:
        self._apply(self._make_gaussian_noise())

    def _apply_saltpepper_noise(self) -> None:
        self._apply(self._make_saltpepper_noise())

    def _apply_speckle_noise(self) -> None:
        self._apply(self._make_speckle_noise())

    def _apply_smooth(self) -> None:
        self._apply(self._make_smooth())

    def _apply_grayscale(self) -> None:
        self._apply(GrayscaleCommand())

    def _apply_channel(self, space: str, channel: int, label: str) -> None:
        self._apply(ChannelCommand(space, channel, label))

    def _apply_rotate(self) -> None:
        self._apply(self._make_rotate())

    def _apply_scale(self) -> None:
        self._apply(self._make_scale())

    def _apply_shear(self) -> None:
        self._apply(self._make_shear())

    def _apply_otsu(self) -> None:
        self._apply(OtsuThresholdCommand())

    def _apply_adaptive(self) -> None:
        self._apply(self._make_adaptive())

    def _apply_color_mask(self) -> None:
        self._apply(self._make_color_mask())

    def _apply_morphology(self) -> None:
        self._apply(self._make_morphology())

    def _apply_pseudocolor(self) -> None:
        self._apply(self._make_pseudocolor())

    def _apply_frequency_filter(self) -> None:
        # Solo el resultado espacial (IFFT) se apila; el espectro es guía visual.
        self._apply(self._make_frequency_filter())

    def _apply_analysis(self) -> None:
        if not self.history.has_image():
            messagebox.showinfo("Sin imagen", "Cargue una imagen primero.")
            return
        command = self._make_analysis()
        self.history.execute(command)
        self._after_state_change()
        self._set_object_count(command.last_count)

    def _save_mask_to_buffer(self) -> None:
        if not self.history.has_image():
            messagebox.showinfo("Sin imagen", "Cargue una imagen primero.")
            return
        try:
            mask = self._make_color_mask().execute(self.history.current)
        except Exception as exc:  # noqa: BLE001 - se reporta al usuario
            messagebox.showerror("Error en máscara", str(exc))
            return
        name = self.workspace.next_default_name("Máscara")
        self.workspace.save(name, mask)
        self._refresh_buffer_menu(select=name)

    # ================================================================== #
    # Análisis: conteo
    # ================================================================== #
    def _update_object_count(self) -> None:
        current = self.history.current
        if current is None or current.ndim != 2:
            self._set_object_count(None)
            return
        try:
            count = len(analyze_components(current))
        except Exception:  # noqa: BLE001
            self._set_object_count(None)
            return
        self._set_object_count(count)

    def _set_object_count(self, count: Optional[int]) -> None:
        text = "Total de objetos detectados: {}".format("—" if count is None else count)
        self.object_count_label.configure(text=text)

    # ================================================================== #
    # Buffers / operaciones duales
    # ================================================================== #
    def _on_save_buffer(self) -> None:
        if not self.history.has_image():
            messagebox.showinfo("Sin imagen", "Cargue una imagen antes de guardar.")
            return
        name = self.buffer_name_entry.get().strip() or self.workspace.next_default_name()
        self.workspace.save(name, self.history.current)
        self.buffer_name_entry.delete(0, "end")
        self._refresh_buffer_menu(select=name)

    def _on_delete_buffer(self) -> None:
        name = self.buffer_menu.get()
        if name == self.BUFFER_PLACEHOLDER:
            return
        self.workspace.delete(name)
        self._refresh_buffer_menu()

    def _apply_dual(self, command_cls) -> None:
        if not self.history.has_image():
            messagebox.showinfo("Sin imagen", "Cargue una imagen en el lienzo primero.")
            return
        operand = self.workspace.get(self.buffer_menu.get())
        if operand is None:
            messagebox.showwarning(
                "Buffer no válido", "Seleccione un buffer guardado para operar."
            )
            return
        self._apply(command_cls(operand))

    def _refresh_buffer_menu(self, select: Optional[str] = None) -> None:
        names = self.workspace.names()
        if names:
            self.buffer_menu.configure(values=names)
            self.buffer_menu.set(select if select in names else names[-1])
        else:
            self.buffer_menu.configure(values=[self.BUFFER_PLACEHOLDER])
            self.buffer_menu.set(self.BUFFER_PLACEHOLDER)

    # ================================================================== #
    # Undo / Redo
    # ================================================================== #
    def _on_undo(self) -> None:
        if self.history.undo() is not None:
            self._after_state_change()

    def _on_redo(self) -> None:
        if self.history.redo() is not None:
            self._after_state_change()

    def _refresh_history_buttons(self) -> None:
        self.undo_button.configure(state="normal" if self.history.can_undo() else "disabled")
        self.redo_button.configure(state="normal" if self.history.can_redo() else "disabled")
