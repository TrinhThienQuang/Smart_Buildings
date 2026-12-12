"""Offline branch isolation helpers; never imported by submission policies."""
import copy
import random
import numpy as np
from numba import _helperlib


def capture_rng():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'numba_numpy': _helperlib.rnd_get_state(_helperlib.rnd_get_np_state_ptr()),
            'numba_python': _helperlib.rnd_get_state(_helperlib.rnd_get_py_state_ptr())}


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    _helperlib.rnd_set_state(_helperlib.rnd_get_np_state_ptr(), state['numba_numpy'])
    _helperlib.rnd_set_state(_helperlib.rnd_get_py_state_ptr(), state['numba_python'])


def clone_environment(env):
    # SuperLU cannot be pickled. Rebuild its cache on the copied solver's
    # first step; do not share its handle or change the original solver.
    solver = env.building.simulator._solver
    memo = {id(solver._factorization): None} if solver._factorization is not None else {}
    before = capture_rng()
    try:
        cloned = copy.deepcopy(env, memo)
    finally:
        restore_rng(before)
    assert not np.shares_memory(solver._mass_temp, cloned.building.simulator._solver._mass_temp)
    return cloned
