"""F-22 airframe for the pure-Python backend.

Same pattern as ``f15.py`` / ``f18.py``: the class only sets the airframe name, and
``JSBSimFDM`` loads ``bvr_sim/resources/jsbsim/aircraft/f22/f22.xml`` (model string
``f22``), i.e. the same model the C++ backend uses for unit spec ``F22``.

Known limitation, recorded on purpose: this port models only aerodynamics and
kinematics. F-22 stealth (RCS reduction) and its AESA radar are *not* modelled,
because the C++ backend does not model them either -- ``Radar::RADAR_SPECS`` holds
a single F16 entry and every other airframe falls back to it
(``sense/radar.cxx:66-67``). Papers/exports built on this backend must state that
fairly; the F22 is therefore "an airframe with different flight dynamics", not a
stealth-capable sensor platform.
"""
from .f16 import F16


class F22(F16):
    MODEL = 'F22'
    NUM_MISSILES = 6