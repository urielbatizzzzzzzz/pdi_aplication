"""
gui/components.py
=================
Widgets reutilizables de la interfaz PDI (rediseño estilo "Affinity Photo").

Contiene:
    * `ToolTip`         -> ayuda flotante ligera para cualquier widget Tk/CTk.
    * `_ImageCanvas`    -> un `tkinter.Canvas` que dibuja una matriz OpenCV como
                           `ImageTk.PhotoImage`, aplicando zoom y paneo como
                           transformaciones EXCLUSIVAS de la vista (jamás
                           redimensiona la matriz original).
    * `WorkspaceCanvas` -> lienzo principal del área de trabajo (columna central)
                           con zoom (rueda), paneo (clic central/derecho) y barra
                           de estado (zoom + ajustar vista).
    * `NumericSlider`   -> control compuesto de PRECISIÓN: un `CTkSlider`
                           sincronizado con un `CTkEntry` numérico. Escribir en la
                           caja mueve el slider y viceversa. Sustituye al slider
                           "a secas" para variables continuas (alpha, beta,
                           intensidades, ángulos, etc.).

Reglas respetadas:
    * El zoom/paneo nunca toca la matriz de OpenCV (sólo el render).
    * Las variables continuas usan `NumericSlider`; las discretas se manejan en
      `app.py` con `CTkSegmentedButton` / `CTkOptionMenu`.

Compatibilidad: Python 3.14 / NumPy 2.x (sin dependencias de versión concretas;
`from __future__ import annotations` mantiene los anotados perezosos).
"""

from __future__ import annotations

import tkinter as tk
from typing import Callable, Optional, Tuple

import customtkinter as ctk
import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageTk

matplotlib.use("TkAgg")  # Backend Tk para embeber figuras en CustomTkinter.
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from gui.styles import Style
from utils.helpers import cv2_to_ctk, cv2_to_pil

# Filtros de remuestreo de Pillow, resueltos una sola vez (compat. amplia).
try:  # Pillow >= 9.1
    _RESAMPLE_DOWN = Image.Resampling.LANCZOS
    _RESAMPLE_UP = Image.Resampling.BILINEAR
except AttributeError:  # Pillow antiguo
    _RESAMPLE_DOWN = Image.LANCZOS  # type: ignore[attr-defined]
    _RESAMPLE_UP = Image.BILINEAR  # type: ignore[attr-defined]


# =========================================================================== #
# ToolTip
# =========================================================================== #
class ToolTip:
    """Ayuda flotante ligera que aparece al pasar el ratón sobre un widget."""

    DELAY_MS = 450

    def __init__(
        self,
        widget: tk.Misc,
        text: str,
        delay_ms: int = DELAY_MS,
        wraplength: int = 240,
    ) -> None:
        self.widget = widget
        self.text = text
        self.delay_ms = delay_ms
        self.wraplength = wraplength
        self._after_id: Optional[str] = None
        self._tip: Optional[tk.Toplevel] = None

        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")

    def _schedule(self, _event: object = None) -> None:
        self._cancel()
        self._after_id = self.widget.after(self.delay_ms, self._show)

    def _cancel(self) -> None:
        if self._after_id is not None:
            try:
                self.widget.after_cancel(self._after_id)
            except Exception:  # noqa: BLE001 - el widget pudo destruirse
                pass
            self._after_id = None

    def _show(self) -> None:
        if self._tip is not None or not self.text:
            return
        try:
            x = self.widget.winfo_rootx() + 18
            y = self.widget.winfo_rooty() + self.widget.winfo_height() + 8
        except Exception:  # noqa: BLE001
            return
        self._tip = tip = tk.Toplevel(self.widget)
        tip.wm_overrideredirect(True)
        tip.wm_geometry("+{}+{}".format(int(x), int(y)))
        try:
            tip.attributes("-topmost", True)
        except Exception:  # noqa: BLE001
            pass
        label = tk.Label(
            tip,
            text=self.text,
            justify="left",
            background="#23262b",
            foreground="#dce4ee",
            relief="solid",
            borderwidth=1,
            font=("Segoe UI", 9),
            wraplength=self.wraplength,
            padx=8,
            pady=4,
        )
        label.pack()

    def _hide(self, _event: object = None) -> None:
        self._cancel()
        if self._tip is not None:
            try:
                self._tip.destroy()
            except Exception:  # noqa: BLE001
                pass
            self._tip = None


# =========================================================================== #
# Lienzo individual (Canvas real con zoom/paneo de SOLO VISTA)
# =========================================================================== #
class _ImageCanvas(tk.Canvas):
    """`tkinter.Canvas` que dibuja una imagen OpenCV con zoom/paneo de SOLO VISTA.

    El estado de la transformación (zoom y desplazamiento) lo impone el contenedor
    en cada llamada a :meth:`render`. La matriz original nunca se redimensiona:
    sólo se re-muestrea el `PhotoImage` que se pinta.
    """

    def __init__(self, master: tk.Misc, placeholder: str = "", **kwargs) -> None:
        super().__init__(
            master,
            highlightthickness=0,
            borderwidth=0,
            background=Style.CANVAS_BG,
            **kwargs,
        )
        self._placeholder = placeholder
        self._pil: Optional[Image.Image] = None      # Imagen base RGB (full-res).
        self._photo: Optional[ImageTk.PhotoImage] = None
        self._item: Optional[int] = None
        self._text_item: Optional[int] = None
        self._rendered_size: Optional[Tuple[int, int]] = None

    # ------------------------------------------------------------------ #
    def set_image(self, cv_image: Optional[np.ndarray]) -> None:
        """Define la imagen base a mostrar (o ``None`` para limpiar)."""
        self._pil = cv2_to_pil(cv_image) if cv_image is not None else None
        self._photo = None
        self._rendered_size = None
        if self._item is not None:
            self.delete(self._item)
            self._item = None

    def has_image(self) -> bool:
        return self._pil is not None

    def image_size(self) -> Optional[Tuple[int, int]]:
        return self._pil.size if self._pil is not None else None

    def render(self, zoom: float, pan_x: float, pan_y: float) -> None:
        """Redibuja aplicando ``zoom`` y paneo ``(pan_x, pan_y)`` (en píxeles).

        ``zoom == 1.0`` => imagen ajustada y centrada. Si sólo cambia el paneo
        (mismo tamaño de photo) se reposiciona el item existente sin re-muestrear.
        """
        cw = self.winfo_width()
        ch = self.winfo_height()
        if cw <= 1 or ch <= 1:
            return

        if self._pil is None:
            self._draw_placeholder(cw, ch)
            return

        if self._text_item is not None:
            self.delete(self._text_item)
            self._text_item = None

        iw, ih = self._pil.size
        fit = min(cw / iw, ch / ih)
        total = fit * zoom
        disp_w = max(1, int(round(iw * total)))
        disp_h = max(1, int(round(ih * total)))

        x = (cw - disp_w) / 2.0 + pan_x
        y = (ch - disp_h) / 2.0 + pan_y

        if self._rendered_size != (disp_w, disp_h) or self._photo is None:
            resample = _RESAMPLE_DOWN if total < 1.0 else _RESAMPLE_UP
            resized = self._pil.resize((disp_w, disp_h), resample)
            self._photo = ImageTk.PhotoImage(resized)
            self._rendered_size = (disp_w, disp_h)
            if self._item is not None:
                self.delete(self._item)
            self._item = self.create_image(x, y, anchor="nw", image=self._photo)
        else:
            self.coords(self._item, x, y)

    # ------------------------------------------------------------------ #
    def _draw_placeholder(self, cw: int, ch: int) -> None:
        if self._item is not None:
            self.delete(self._item)
            self._item = None
            self._photo = None
            self._rendered_size = None
        if self._text_item is not None:
            self.delete(self._text_item)
        self._text_item = self.create_text(
            cw / 2.0,
            ch / 2.0,
            text=self._placeholder,
            fill=Style.PLACEHOLDER_TEXT_COLOR,
            font=("Segoe UI", 14),
            width=max(120, cw - 60),
            justify="center",
        )


# =========================================================================== #
# Lienzo principal del área de trabajo (columna central)
# =========================================================================== #
class WorkspaceCanvas(ctk.CTkFrame):
    """Área de trabajo: un único lienzo con zoom (rueda) y paneo (clic medio/der.).

    El zoom y el paneo se aplican SÓLO a la vista (factor de escala y
    desplazamiento del Canvas / tamaño del `PhotoImage`); la matriz de OpenCV
    permanece intacta.
    """

    ZOOM_MIN = 0.1
    ZOOM_MAX = 16.0
    ZOOM_STEP = 1.15
    RESIZE_DEBOUNCE_MS = 60

    def __init__(self, master: ctk.CTkBaseClass, **kwargs) -> None:
        super().__init__(master, **kwargs)

        self._zoom = 1.0
        self._pan_x = 0.0
        self._pan_y = 0.0
        self._pan_last: Optional[Tuple[int, int]] = None
        self._resize_job: Optional[str] = None
        # Cuentagotas: callback que recibe (col, row) en coordenadas de imagen.
        self._pick_callback: Optional[Callable[[int, int], None]] = None

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self._canvas = _ImageCanvas(
            self, placeholder="Carga una imagen para comenzar a trabajar"
        )
        self._canvas.grid(row=0, column=0, sticky="nsew", padx=1, pady=1)

        # Barra de estado inferior.
        bar = ctk.CTkFrame(self, fg_color=Style.TOPBAR_BG, corner_radius=0, height=30)
        bar.grid(row=1, column=0, sticky="ew")
        bar.grid_columnconfigure(0, weight=1)
        self._hint = ctk.CTkLabel(
            bar,
            text="Rueda: zoom  ·  Clic central/derecho: paneo  ·  Doble clic: ajustar",
            anchor="w", text_color=Style.HINT_TEXT_COLOR, font=Style.font("hint"),
        )
        self._hint.grid(row=0, column=0, sticky="w", padx=10, pady=4)
        self._zoom_label = ctk.CTkLabel(
            bar, text="100%", width=52, anchor="e", text_color=Style.HINT_TEXT_COLOR,
        )
        self._zoom_label.grid(row=0, column=1, padx=(6, 6))
        self._reset_btn = ctk.CTkButton(
            bar, text="Ajustar", width=78, height=22, corner_radius=Style.CORNER_RADIUS_SM,
            command=self.reset_view,
        )
        self._reset_btn.grid(row=0, column=2, padx=(0, 8), pady=4)
        ToolTip(self._reset_btn, "Restablece zoom y paneo (100%, centrado).")

        self._bind_canvas(self._canvas)
        self.bind("<Configure>", self._on_configure)

    # ------------------------------------------------------------------ #
    # API
    # ------------------------------------------------------------------ #
    def display(self, cv_image: Optional[np.ndarray]) -> None:
        """Muestra una imagen OpenCV (sin alterar el estado de zoom/paneo)."""
        self._canvas.set_image(cv_image)
        self._render()

    def clear(self) -> None:
        self._canvas.set_image(None)
        self.reset_view()

    def reset_view(self) -> None:
        self._zoom = 1.0
        self._pan_x = 0.0
        self._pan_y = 0.0
        self._render()

    # ------------------------------------------------------------------ #
    # Cuentagotas (eyedropper)
    # ------------------------------------------------------------------ #
    def enable_pick(self, callback: Callable[[int, int], None]) -> None:
        """Activa el modo cuentagotas: el próximo clic izquierdo llama a `callback`."""
        self._pick_callback = callback
        self._canvas.configure(cursor="crosshair")

    def disable_pick(self) -> None:
        """Desactiva el modo cuentagotas y restaura el cursor."""
        self._pick_callback = None
        self._canvas.configure(cursor="")

    def is_picking(self) -> bool:
        return self._pick_callback is not None

    def canvas_to_image(self, ex: float, ey: float) -> Optional[Tuple[int, int]]:
        """Convierte coordenadas del Canvas a ``(col, row)`` de la imagen mostrada.

        Devuelve ``None`` si no hay imagen o el punto cae fuera de ella.
        """
        size = self._canvas.image_size()
        if size is None:
            return None
        cw = self._canvas.winfo_width()
        ch = self._canvas.winfo_height()
        iw, ih = size
        if cw <= 1 or ch <= 1:
            return None
        fit = min(cw / iw, ch / ih)
        total = fit * self._zoom
        if total <= 0:
            return None
        x = (cw - iw * total) / 2.0 + self._pan_x
        y = (ch - ih * total) / 2.0 + self._pan_y
        col = int((ex - x) / total)
        row = int((ey - y) / total)
        if 0 <= col < iw and 0 <= row < ih:
            return (col, row)
        return None

    def _on_left_click(self, event: tk.Event) -> None:
        if self._pick_callback is None:
            return
        coords = self.canvas_to_image(event.x, event.y)
        if coords is not None:
            self._pick_callback(coords[0], coords[1])

    # ------------------------------------------------------------------ #
    # Render
    # ------------------------------------------------------------------ #
    def _render(self) -> None:
        self._canvas.render(self._zoom, self._pan_x, self._pan_y)
        self._zoom_label.configure(text="{:.0f}%".format(self._zoom * 100))

    def _on_configure(self, _event: object) -> None:
        if self._resize_job is not None:
            self.after_cancel(self._resize_job)
        self._resize_job = self.after(self.RESIZE_DEBOUNCE_MS, self._render)

    # ------------------------------------------------------------------ #
    # Interacción (zoom / paneo) — SOLO vista
    # ------------------------------------------------------------------ #
    def _bind_canvas(self, canvas: _ImageCanvas) -> None:
        canvas.bind("<MouseWheel>", self._on_wheel)
        canvas.bind("<Button-4>", self._on_wheel)
        canvas.bind("<Button-5>", self._on_wheel)
        for num in (2, 3):
            canvas.bind("<Button-{}>".format(num), self._on_pan_start)
            canvas.bind("<B{}-Motion>".format(num), self._on_pan_move)
            canvas.bind("<ButtonRelease-{}>".format(num), self._on_pan_end)
        canvas.bind("<Button-1>", self._on_left_click)  # Cuentagotas (si activo).
        canvas.bind("<Double-Button-1>", lambda _e: self.reset_view())

    def _on_wheel(self, event: tk.Event) -> None:
        size = self._canvas.image_size()
        if size is None:
            return
        going_down = getattr(event, "num", None) == 5 or getattr(event, "delta", 0) < 0
        step = (1.0 / self.ZOOM_STEP) if going_down else self.ZOOM_STEP
        new_zoom = max(self.ZOOM_MIN, min(self.ZOOM_MAX, self._zoom * step))
        if abs(new_zoom - self._zoom) < 1e-9:
            return

        cw = self._canvas.winfo_width()
        ch = self._canvas.winfo_height()
        iw, ih = size
        if cw <= 1 or ch <= 1:
            return
        fit = min(cw / iw, ch / ih)
        total_old = fit * self._zoom
        if total_old <= 0:
            return

        # Anclar el zoom al cursor: el punto de imagen bajo el ratón queda fijo.
        x_old = (cw - iw * total_old) / 2.0 + self._pan_x
        y_old = (ch - ih * total_old) / 2.0 + self._pan_y
        img_x = (event.x - x_old) / total_old
        img_y = (event.y - y_old) / total_old

        total_new = fit * new_zoom
        self._pan_x = event.x - img_x * total_new - (cw - iw * total_new) / 2.0
        self._pan_y = event.y - img_y * total_new - (ch - ih * total_new) / 2.0
        self._zoom = new_zoom
        self._render()

    def _on_pan_start(self, event: tk.Event) -> None:
        self._pan_last = (event.x_root, event.y_root)

    def _on_pan_move(self, event: tk.Event) -> None:
        if self._pan_last is None:
            return
        dx = event.x_root - self._pan_last[0]
        dy = event.y_root - self._pan_last[1]
        self._pan_last = (event.x_root, event.y_root)
        self._pan_x += dx
        self._pan_y += dy
        self._render()

    def _on_pan_end(self, _event: object) -> None:
        self._pan_last = None


# =========================================================================== #
# Control numérico de precisión: Slider + Entry sincronizados
# =========================================================================== #
class NumericSlider(ctk.CTkFrame):
    """Slider sincronizado con una caja numérica (`CTkEntry`).

    * Mover el slider actualiza la caja.
    * Escribir un número (Enter o al perder el foco) mueve el slider.
    El valor se acota siempre al rango ``[from_, to]``.

    Args:
        master: contenedor padre.
        text: título mostrado encima.
        from_, to: límites del rango.
        init_value: valor inicial / neutro.
        value_format: formato de la caja (ej. ``"{:.2f}"`` o ``"{:.0f}"``).
        step: incremento del slider (``None`` => continuo).
        command: callback ``fn(value: float)`` al cambiar (slider o caja).
        tooltip: ayuda flotante opcional sobre el título.
    """

    ENTRY_WIDTH = 66

    def __init__(
        self,
        master: ctk.CTkBaseClass,
        text: str,
        from_: float,
        to: float,
        init_value: float = 0.0,
        value_format: str = "{:.2f}",
        step: Optional[float] = None,
        command: Optional[Callable[[float], None]] = None,
        tooltip: Optional[str] = None,
        **kwargs,
    ) -> None:
        super().__init__(master, fg_color="transparent", **kwargs)

        self._from = float(from_)
        self._to = float(to)
        self._fmt = value_format
        self._command = command
        self.init_value = float(init_value)

        self.grid_columnconfigure(0, weight=1)

        # Encabezado: título a la izquierda, caja numérica a la derecha.
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew")
        header.grid_columnconfigure(0, weight=1)

        self._title_label = ctk.CTkLabel(
            header, text=text, anchor="w", font=Style.font("slider_title")
        )
        self._title_label.grid(row=0, column=0, sticky="w")

        self._entry_var = tk.StringVar(value=self._fmt.format(self.init_value))
        self._entry = ctk.CTkEntry(
            header, width=self.ENTRY_WIDTH, height=26, justify="right",
            textvariable=self._entry_var, corner_radius=Style.CORNER_RADIUS_SM,
        )
        self._entry.grid(row=0, column=1, sticky="e", padx=(6, 0))
        self._entry.bind("<Return>", self._commit_entry)
        self._entry.bind("<FocusOut>", self._commit_entry)

        # Slider.
        slider_kwargs = {
            "from_": self._from, "to": self._to, "command": self._on_slider,
        }
        if step is not None and step > 0:
            n_steps = int(round((self._to - self._from) / step))
            if n_steps > 0:
                slider_kwargs["number_of_steps"] = n_steps
        self._slider = ctk.CTkSlider(self, **slider_kwargs)
        self._slider.grid(row=1, column=0, sticky="ew", pady=(5, 0))
        self._slider.set(self.init_value)

        # Doble clic sobre la barra -> vuelve al valor neutro (init).
        self._bind_double_click(self._on_double_click)

        if tooltip:
            ToolTip(self._title_label, tooltip)

    # ------------------------------------------------------------------ #
    # API pública
    # ------------------------------------------------------------------ #
    def get(self) -> float:
        return float(self._slider.get())

    def set_silent(self, value: float) -> None:
        """Fija el valor (slider + caja) sin invocar `command`."""
        value = self._clamp(value)
        self._slider.set(value)
        self._entry_var.set(self._fmt.format(value))

    def reset(self) -> None:
        self.set_silent(self.init_value)

    def is_neutral(self, eps: float = 1e-6) -> bool:
        return abs(self.get() - self.init_value) < eps

    # ------------------------------------------------------------------ #
    # Internos (sincronización)
    # ------------------------------------------------------------------ #
    def _bind_double_click(self, callback: Callable[[object], None]) -> None:
        """Enlaza <Double-Button-1> de forma robusta sobre el CTkSlider.

        El CTkSlider entrega los clics en un `CTkCanvas` interno; para asegurar
        la captura en cualquier versión se enlaza en el propio slider, su canvas
        y sus hijos directos (con ``add="+"`` para no pisar bindings internos).
        """
        targets = [self._slider]
        inner = getattr(self._slider, "canvas", None)
        if inner is not None:
            targets.append(inner)
        try:
            targets.extend(self._slider.winfo_children())
        except Exception:
            pass
        seen = set()
        for widget in targets:
            if widget is None or id(widget) in seen:
                continue
            seen.add(id(widget))
            try:
                widget.bind("<Double-Button-1>", callback, add="+")
            except Exception:
                pass

    def _on_double_click(self, _event: object) -> None:
        """Restablece el valor por defecto y notifica (para refrescar preview)."""
        self.set_silent(self.init_value)
        if self._command is not None:
            self._command(self.init_value)

    def _clamp(self, value: float) -> float:
        return max(self._from, min(self._to, float(value)))

    def _on_slider(self, value: float) -> None:
        # El slider movió: refrescar la caja y notificar.
        self._entry_var.set(self._fmt.format(value))
        if self._command is not None:
            self._command(float(value))

    def _commit_entry(self, _event: object = None) -> None:
        raw = self._entry_var.get().strip().replace(",", ".")
        try:
            value = float(raw)
        except ValueError:
            # Entrada inválida: restaurar el valor vigente.
            self._entry_var.set(self._fmt.format(self.get()))
            return
        value = self._clamp(value)
        self._slider.set(value)                  # CTkSlider.set NO dispara command.
        self._entry_var.set(self._fmt.format(value))
        if self._command is not None:
            self._command(value)


# =========================================================================== #
# Vista secundaria del espectro FFT (guía visual de la máscara) — Iteración 9
# =========================================================================== #
class SpectrumView(ctk.CTkFrame):
    """Recuadro que muestra el espectro de magnitud con la máscara aplicada.

    Es una guía visual estricta: refleja en tiempo real cómo el filtro corta las
    frecuencias (zonas oscuras = atenuadas). No forma parte del historial ni
    altera la imagen del lienzo principal.
    """

    BOX = (276, 150)  # Caja de ajuste del espectro (ancho, alto).

    def __init__(self, master: ctk.CTkBaseClass, **kwargs) -> None:
        super().__init__(
            master, fg_color=Style.CANVAS_BG,
            corner_radius=Style.CORNER_RADIUS_SM, height=self.BOX[1] + 10, **kwargs
        )
        self.grid_propagate(False)
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self._ctk_image: Optional[ctk.CTkImage] = None
        self._label = ctk.CTkLabel(
            self, text="Carga una imagen para ver el espectro",
            text_color=Style.PLACEHOLDER_TEXT_COLOR, font=Style.font("hint"),
        )
        self._label.grid(row=0, column=0, sticky="nsew", padx=5, pady=5)

    def update_spectrum(self, cv_image: Optional[np.ndarray]) -> None:
        """Actualiza el espectro mostrado (o limpia si ``cv_image`` es ``None``)."""
        if cv_image is None:
            self._ctk_image = None
            self._label.configure(image=None, text="Carga una imagen para ver el espectro")
            return
        self._ctk_image = cv2_to_ctk(cv_image, fit_to=self.BOX)
        self._label.configure(image=self._ctk_image, text="")


# =========================================================================== #
# Histograma comparativo (Original vs Resultado) — Iteración 9
# =========================================================================== #
class HistogramView(ctk.CTkFrame):
    """Histograma de intensidades con dos curvas: "Original" y "Resultado".

    Embebe una figura de Matplotlib (backend Tk) con estilo oscuro acorde al
    Inspector. La curva "Original" usa el estado base (imagen cargada) y la curva
    "Resultado" el estado activo del lienzo.
    """

    HEIGHT = 184
    BINS = 256

    _FG = "#1b1d21"
    _AXES_BG = "#0d0e10"
    _GRID = "#2c2f35"
    _TEXT = "#b9c0ca"
    _ORIGINAL_COLOR = "#7f8896"
    _RESULT_COLOR = "#4f9bff"

    def __init__(self, master: ctk.CTkBaseClass, **kwargs) -> None:
        super().__init__(master, fg_color="transparent", height=self.HEIGHT, **kwargs)
        self.grid_propagate(False)
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self._figure = Figure(figsize=(3.0, 1.7), dpi=100)
        self._figure.patch.set_facecolor(self._FG)
        self._ax = self._figure.add_subplot(111)
        self._figure.subplots_adjust(left=0.12, right=0.97, top=0.86, bottom=0.18)

        self._mpl_canvas = FigureCanvasTkAgg(self._figure, master=self)
        self._widget = self._mpl_canvas.get_tk_widget()
        self._widget.configure(highlightthickness=0, background=self._FG)
        self._widget.grid(row=0, column=0, sticky="nsew")

        self._style_axes()
        self._draw_empty()

    # ------------------------------------------------------------------ #
    def _style_axes(self) -> None:
        ax = self._ax
        ax.set_facecolor(self._AXES_BG)
        for spine in ax.spines.values():
            spine.set_color(self._GRID)
        ax.tick_params(colors=self._TEXT, labelsize=7, length=2)
        ax.set_xlim(0, 255)
        ax.grid(True, color=self._GRID, linewidth=0.5, alpha=0.6)

    def _draw_empty(self) -> None:
        self._ax.set_title(
            "Histograma (sin imagen)", color=self._TEXT, fontsize=8
        )
        self._mpl_canvas.draw_idle()

    @staticmethod
    def _intensity_hist(image: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """Histograma de intensidad (0..255) como vector de 256 posiciones."""
        if image is None:
            return None
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        hist = cv2.calcHist([gray], [0], None, [HistogramView.BINS], [0, 256])
        return hist.flatten()

    def update_histogram(
        self,
        original: Optional[np.ndarray],
        result: Optional[np.ndarray],
    ) -> None:
        """Recalcula y redibuja las dos curvas comparativas."""
        self._ax.clear()
        self._style_axes()

        bins = np.arange(self.BINS)
        plotted = False

        hist_o = self._intensity_hist(original)
        if hist_o is not None:
            self._ax.plot(
                bins, hist_o, color=self._ORIGINAL_COLOR, linewidth=1.0,
                label="Original",
            )
            self._ax.fill_between(bins, hist_o, color=self._ORIGINAL_COLOR, alpha=0.18)
            plotted = True

        hist_r = self._intensity_hist(result)
        if hist_r is not None:
            self._ax.plot(
                bins, hist_r, color=self._RESULT_COLOR, linewidth=1.2,
                label="Resultado",
            )
            self._ax.fill_between(bins, hist_r, color=self._RESULT_COLOR, alpha=0.18)
            plotted = True

        if plotted:
            self._ax.set_title("Histograma comparativo", color=self._TEXT, fontsize=8)
            legend = self._ax.legend(
                loc="upper right", fontsize=6, framealpha=0.25,
                facecolor=self._AXES_BG, edgecolor=self._GRID,
            )
            for text in legend.get_texts():
                text.set_color(self._TEXT)
        else:
            self._ax.set_title("Histograma (sin imagen)", color=self._TEXT, fontsize=8)

        self._mpl_canvas.draw_idle()
