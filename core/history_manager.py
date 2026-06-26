"""
core/history_manager.py
=======================
Gestor de historial Undo/Redo limitado a **10 pasos**, basado en una **pila de
comandos** (Command Pattern).

Evolución respecto a la Iteración 1: en lugar de guardar snapshots sueltos, el
historial almacena los propios objetos `BaseCommand`, que ya encapsulan su
estado "antes/después". Así:
    * `execute(cmd)`  -> aplica y apila el comando.
    * `undo()`        -> saca el último comando y restaura su `_before`.
    * `redo()`        -> reaplica devolviendo su `_after`.

El límite de 10 pasos se garantiza con `collections.deque(maxlen=10)`, que
descarta automáticamente el comando más antiguo al exceder la capacidad.

Compatibilidad: Python 3.9 (type hinting importado desde `typing`).
"""

from __future__ import annotations

from collections import deque
from typing import Deque, List, Optional

import numpy as np

from core.commands import BaseCommand

#: Profundidad máxima del historial (requerimiento explícito).
HISTORY_LIMIT: int = 10


class HistoryManager:
    """Controla la imagen activa y las pilas de undo/redo de comandos.

    Uso típico:
        hm = HistoryManager()
        hm.set_initial(img)                       # al cargar una imagen
        hm.execute(BrightnessContrastCommand(1.2, 10))
        hm.undo()
        hm.redo()
        actual = hm.current
    """

    def __init__(self, limit: int = HISTORY_LIMIT) -> None:
        self._limit = limit
        # `maxlen` recorta de forma transparente a los últimos `limit` pasos.
        self._undo_stack: Deque[BaseCommand] = deque(maxlen=limit)
        self._redo_stack: List[BaseCommand] = []
        self._current: Optional[np.ndarray] = None

    # ------------------------------------------------------------------ #
    # Estado
    # ------------------------------------------------------------------ #
    @property
    def current(self) -> Optional[np.ndarray]:
        """Imagen actualmente activa (o ``None`` si no se ha cargado nada)."""
        return self._current

    def has_image(self) -> bool:
        return self._current is not None

    def set_initial(self, image: np.ndarray) -> None:
        """Define la imagen base (al abrir un archivo) y limpia el historial."""
        self._current = image.copy()
        self._undo_stack.clear()
        self._redo_stack.clear()

    # ------------------------------------------------------------------ #
    # Ejecución de comandos
    # ------------------------------------------------------------------ #
    def execute(self, command: BaseCommand) -> np.ndarray:
        """Aplica un comando sobre el estado actual y lo apila.

        Returns:
            La nueva imagen resultante (también guardada como estado actual).

        Raises:
            RuntimeError: si no hay imagen base cargada.
        """
        if self._current is None:
            raise RuntimeError("No hay imagen cargada: use set_initial() primero.")

        result = command.execute(self._current)
        self._undo_stack.append(command)
        # Una nueva acción invalida la rama de rehacer.
        self._redo_stack.clear()
        self._current = result
        return result

    # ------------------------------------------------------------------ #
    # Undo / Redo
    # ------------------------------------------------------------------ #
    def can_undo(self) -> bool:
        return len(self._undo_stack) > 0

    def can_redo(self) -> bool:
        return len(self._redo_stack) > 0

    def undo(self) -> Optional[np.ndarray]:
        """Deshace el último comando. Devuelve la imagen restaurada o ``None``."""
        if not self.can_undo():
            return None
        command = self._undo_stack.pop()
        self._current = command.undo()
        self._redo_stack.append(command)
        return self._current

    def redo(self) -> Optional[np.ndarray]:
        """Rehace el último comando deshecho. Devuelve la imagen o ``None``."""
        if not self.can_redo():
            return None
        command = self._redo_stack.pop()
        self._current = command.redo()
        self._undo_stack.append(command)
        return self._current

    # ------------------------------------------------------------------ #
    # Introspección
    # ------------------------------------------------------------------ #
    def history_labels(self) -> List[str]:
        """Nombres de los comandos deshacibles, del más antiguo al más reciente."""
        return [command.name for command in self._undo_stack]

    def __len__(self) -> int:
        return len(self._undo_stack)
