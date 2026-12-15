"""Features that are in the development version but not in the public release yet.

The development repository keeps them on. The public release commit sets them to False: the code
stays, but the command line, ``state`` and the Windows app no longer offer them.
"""

# Concerto mode (``up --mode conductor``, ``team``, the chat page, the picture and video members).
CONCERTO = True
# Fortissimo mode (``up --mode fortissimo``, ``worker --lend-ram``, ``--pool-ram``): other PCs' RAM too.
FORTISSIMO = True
# Cadenza (Aria speaks first in the chat pages). Off: no Cadenza object, so the page hides its button.
CADENZA = False
