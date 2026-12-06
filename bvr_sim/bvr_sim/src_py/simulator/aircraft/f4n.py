"""F-4 Phantom (F4N) airframe for the pure-Python backend.

Model string ``F4N`` is lower-cased to ``f4n`` by ``JSBSimFDM`` and resolved to
``bvr_sim/resources/jsbsim/aircraft/F4N/F4N.xml`` (Windows paths are
case-insensitive; the same directory is what the C++ backend loads for unit spec
``F4N``). No extra model file is needed.

Two deviations from the real aircraft are deliberate and must be stated wherever
results are reported:

* radar -- the project keeps one radar spec (F16, AN/APG-68 class, 110 km) and
  falls back to it for every airframe (``sense/radar.cxx:66-67``). For an F-4 this
  substantially *overstates* detection range; the airframe is therefore usable as
  a flight-dynamics factor, not as a faithful sensor model;
* missiles -- six AIM-120C7, the project-wide pylon load, whereas the real F-4
  carried AIM-7/AIM-9. Kept identical on purpose so that the comparison isolates
  aerodynamics.

Both are engineering conventions of this testbed, not claims about the aircraft.
"""
from .f16 import F16


class F4N(F16):
    MODEL = 'F4N'
    NUM_MISSILES = 6