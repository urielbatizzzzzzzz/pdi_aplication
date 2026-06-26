"""
main.py
=======
Punto de entrada del Sistema de Procesamiento Digital de Imágenes (PDI).

Instituto Politécnico Nacional - ESCOM
Autor: Uriel Castorela Cuevas

Arranca la ventana principal (CustomTkinter). La lógica de procesamiento,
comandos, historial y buffers se gestiona en el paquete `core`; la presentación
en el paquete `gui`.

Ejecución:
    python main.py

Requisitos: Python 3.9 (ver requirements.txt).
"""

from __future__ import annotations

from gui.app import App


def main() -> None:
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
