"""Closed-loop hardware control of the PS600 cart-pole through a PoKeys57U.

Layers (each importable without torch or Qt unless stated):

- ``config``      HardwareConfig dataclasses and JSON persistence.
- ``protocol``    GUI <-> controller UDP message formats.
- ``policy``      NumPy policy bundle, observation builder, export (export needs torch).
- ``pokeys``      Raw USB-HID PoKeys protocol (needs the optional ``hidapi`` package).
- ``backends``    Simulated and PoKeys I/O backends with SI units.
- ``controller``  The separate 100 Hz control process.
- ``gui``         PySide6 operator GUI (needs PySide6-Essentials and pyqtgraph).
"""
