"""
`primorial` — Official Brand Alias for the `surfaceos` Unified SDK
==================================================================

Allows developers to write either:
  `import surfaceos as sos`
or:
  `import primorial as pri`
with 100% identical Write-Once classes and ExecutionContext behavior.
"""

from surfaceos import *  # noqa: F401,F403
from surfaceos import __all__, __getattr__, __version__  # noqa: F401
