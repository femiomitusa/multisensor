"""MCIT-anchored multisensor frame products for PyMOSAIC.

This package builds reusable multisensor frame NetCDFs from NEXRAD-native radar
cells plus colocated GOES/OT/AACP/CAPPI context. Downstream packages such as
``cell_selection`` should consume these products rather than rebuilding the
sensor joins themselves.
"""

from .io.product import load_multisensor_frame, write_multisensor_frame

__all__ = [
    "load_multisensor_frame",
    "write_multisensor_frame",
]
