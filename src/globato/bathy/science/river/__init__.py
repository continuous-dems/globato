"""River bathymetry provider package.

The package root intentionally performs no eager imports. Application code
imports :mod:`river.run` directly, which keeps shared-domain bootstrap imports
from loading the complete six-stage river implementation.
"""

__all__: tuple[str, ...] = ()
