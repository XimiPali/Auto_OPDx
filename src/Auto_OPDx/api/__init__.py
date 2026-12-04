"""Python functions for aligning a plate photo with its profilometer scan.

::

    from Auto_OPDx.api import align_plate, align_cell

    plate = align_plate("chip.jpg", "chip.OPDx")   # all 64 cells
    cell = align_cell("chip.jpg", "chip.OPDx", row=3, col=7)

See ``README.md`` in this folder for what comes back and how it works.
"""

from Auto_OPDx.api.align import AlignedCell, AlignedPlate, align_cell, align_plate

__all__ = ["AlignedCell", "AlignedPlate", "align_cell", "align_plate"]
