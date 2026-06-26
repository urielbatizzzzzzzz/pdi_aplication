"""
core/workspace.py
=================
Gestor de Buffers / Espacio de Trabajo (Capas temporales).

Permite al usuario almacenar máscaras o estados intermedios de imagen bajo un
nombre, para reutilizarlos después en operaciones lógicas (AND, OR, XOR) o
aritméticas contra la imagen del Canvas. Es la pieza que habilita los
**flujos no lineales** descritos en la arquitectura.

Ejemplos de uso:
    * Guardar una máscara HSV ("mascara_rojo") y combinarla luego con otra.
    * Conservar la imagen original mientras se experimenta sobre una copia.

Este módulo solo gestiona el almacenamiento (CRUD de buffers). La matemática de
las operaciones lógicas vivirá en `core.processor`.

Compatibilidad: Python 3.9.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np


class Workspace:
    """Almacén nombrado de capas/buffers (máscaras o imágenes)."""

    def __init__(self) -> None:
        # Diccionario {nombre -> matriz NumPy}. El orden de inserción se
        # preserva (Python 3.7+), útil para poblar el combobox de la GUI.
        self._buffers: Dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------ #
    # Operaciones CRUD
    # ------------------------------------------------------------------ #
    def save(self, name: str, image: np.ndarray, overwrite: bool = True) -> str:
        """Guarda (o reemplaza) una capa bajo `name`.

        Se almacena una COPIA para aislar el buffer de mutaciones externas.

        Args:
            name: Identificador de la capa.
            image: Matriz a guardar.
            overwrite: Si es ``False`` y el nombre existe, lanza ``KeyError``.

        Returns:
            El nombre con el que se almacenó la capa.
        """
        name = name.strip()
        if not name:
            raise ValueError("El nombre del buffer no puede estar vacío.")
        if not overwrite and name in self._buffers:
            raise KeyError("Ya existe un buffer llamado '{}'.".format(name))
        self._buffers[name] = image.copy()
        return name

    def get(self, name: str) -> Optional[np.ndarray]:
        """Devuelve una COPIA de la capa indicada, o ``None`` si no existe."""
        buf = self._buffers.get(name)
        return None if buf is None else buf.copy()

    def delete(self, name: str) -> bool:
        """Elimina una capa. Devuelve ``True`` si existía."""
        return self._buffers.pop(name, None) is not None

    def clear(self) -> None:
        """Vacía por completo el espacio de trabajo."""
        self._buffers.clear()

    # ------------------------------------------------------------------ #
    # Introspección (para alimentar el selector de buffers en la GUI)
    # ------------------------------------------------------------------ #
    def names(self) -> List[str]:
        """Lista de nombres de capas, en orden de inserción."""
        return list(self._buffers.keys())

    def next_default_name(self, prefix: str = "Buffer") -> str:
        """Genera un nombre único tipo ``'Buffer 1'``, ``'Buffer 2'``, ...

        Útil cuando el usuario guarda un estado sin teclear una etiqueta.
        """
        index = len(self._buffers) + 1
        candidate = "{} {}".format(prefix, index)
        while candidate in self._buffers:
            index += 1
            candidate = "{} {}".format(prefix, index)
        return candidate

    def exists(self, name: str) -> bool:
        return name in self._buffers

    def __len__(self) -> int:
        return len(self._buffers)

    def __contains__(self, name: object) -> bool:
        return name in self._buffers
