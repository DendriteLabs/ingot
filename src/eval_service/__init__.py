"""UNIQUE → WON | LOST: how far the challenger and the king drift from the teacher."""

import os

# numpy asks the kernel for huge pages for its large arrays; on a box whose memory is mostly page
# cache the kernel compacts memory for each such request and the process stalls. Set before numpy
# is first imported.
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
