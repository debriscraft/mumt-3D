"""F/A-18 airframe for the pure-Python backend.

Same design as ``f15.py``: identical flight-control/step logic to :class:`F16`,
airframe difference carried by the JSBSim model
``bvr_sim/resources/jsbsim/aircraft/f18`` (model string ``f18``, shipped with the
repository and used by the C++ backend for unit spec ``F18``).

Radar and missile numbers are inherited rather than invented -- the C++ backend
has no separate F/A-18 radar entry either (``Radar::RADAR_SPECS`` lists F16 only,
``sense/radar.cxx:66-67``), so both backends treat the airframe as the factor.
"""
from .f16 import F16


class F18(F16):
    MODEL = 'F18'
    NUM_MISSILES = 6