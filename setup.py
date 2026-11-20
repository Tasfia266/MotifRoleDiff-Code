"""Build hook for the Cython SENT kernels.

Project metadata lives in ``pyproject.toml``; this file exists only to compile
``motifrole_diff/tokenizer/sent_utils.pyx``, the traversal sampler that turns a
molecular graph into a token sequence. It is written in Cython because the
traversal is the per-molecule hot path during tokenization.

If Cython or NumPy is unavailable at build time the extension is skipped and the
rest of the package still installs; the tokenizer then raises on first use with
instructions to rebuild.
"""
from setuptools import setup

try:
    import numpy as np
    from Cython.Build import cythonize

    ext_modules = cythonize(
        ["motifrole_diff/tokenizer/sent_utils.pyx"],
        language_level=3,
        compiler_directives={"boundscheck": False, "wraparound": False},
    )
    include_dirs = [np.get_include()]
except ImportError:  # pragma: no cover - build-environment dependent
    print("Cython/NumPy not available: skipping the SENT kernel extension.")
    ext_modules, include_dirs = [], []

setup(ext_modules=ext_modules, include_dirs=include_dirs)
