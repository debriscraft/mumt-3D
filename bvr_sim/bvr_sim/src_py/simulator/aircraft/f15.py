"""F-15 airframe for the pure-Python backend.

The F-15 reuses the flight-control and step logic of :class:`F16`; what differs is
the airframe data that ``JSBSimFDM`` loads, here
``bvr_sim/resources/jsbsim/aircraft/f15`` (model string ``f15``, already shipped
with the repository -- the same file the C++ backend uses for unit spec ``F15``).

Sensor and weapon numbers are deliberately *not* overridden:

* radar -- the C++ backend keeps ``Radar::RADAR_SPECS`` with a single entry (F16)
  and falls back to it for every other airframe (``sense/radar.cxx:66-67``); the
  Python ``Radar.RADAR_SPECS`` lookup falls back the same way, so no F15 radar
  numbers are invented here;
* missiles -- six AIM-120C7, the pylon load used by the C++ engagement configs.

So a mixed F15/F16 formation differs in aerodynamics and kinematics, not in
sensor or weapon abstraction, which is exactly the factor E5 wants to isolate.
"""
from .f16 import F16


class F15(F16):
    MODEL = 'F15'
    NUM_MISSILES = 6