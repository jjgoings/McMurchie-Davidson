"""The integrals are written in Cython (see the cython folder), which has to be
compiled before Python can use it. Here we check that the compiled files exist
and that nobody has edited the Cython since. Otherwise your changes would be
ignored without any warning.
"""
import glob
import os
import sysconfig

here = os.path.dirname(__file__)
cython   = os.path.join(here,'..','..','cython')
source   = glob.glob(os.path.join(cython,'*.pyx')) + glob.glob(os.path.join(cython,'*.pxi'))
compiled = glob.glob(os.path.join(here,'*' + sysconfig.get_config_var('EXT_SUFFIX')))

if not compiled:
    raise ImportError("The integrals haven't been compiled for this Python yet. "
                      "In the McMurchie-Davidson folder, run\n\n"
                      "    pip install -e .\n")

# source is empty if you didn't install with -e, and then there is nothing to compare
newest_source   = max([os.path.getmtime(f) for f in source],default=0)
newest_compiled = max([os.path.getmtime(f) for f in compiled])

if newest_source > newest_compiled:
    raise ImportError("The files in the cython folder have changed since they were "
                      "compiled. To use your changes, run\n\n"
                      "    pip install -e .\n")
