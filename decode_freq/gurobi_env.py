"""Gurobi environment setup.

Gurobi's bundled trial license caps model size well below what these models
need once candidate counts grow, so the solvers look for WLS credentials in a
`gurobi.json` at the repository root (see gurobi.json.example). That file
holds a licence secret and is gitignored -- if it is absent we fall back to
the default environment, which is enough for the small examples.

One Env is created on first use and reused for every model in the process.
That is a correctness requirement under WLS, not a style preference: Gurobi
counts one licence *session* per live Env, and an academic WLS licence allows
only two at a time. A session is released when its Env is disposed AND its
token expires -- five minutes at minimum -- so a fresh Env per solve walks a
sweep straight into "no more sessions available" partway through the grid,
after the earlier solves have already been paid for. Reusing one Env also
keeps a long grid from re-contacting the licence server on every solve.
"""

import atexit
import json
import os

import gurobipy as gp

GUROBI_JSON = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gurobi.json"
)

_ENV = None


def gurobi_env():
    """The process-wide Gurobi Env, built on first call and cached.

    Uses the WLS credentials in gurobi.json if present, the default
    environment otherwise. Every call returns the same Env -- see this
    module's docstring for why handing out a fresh one per solve is a bug.
    """
    global _ENV
    if _ENV is None:
        if os.path.exists(GUROBI_JSON):
            with open(GUROBI_JSON) as f:
                params = json.load(f)
            _ENV = gp.Env(params=params)
        else:
            _ENV = gp.Env()
        atexit.register(dispose_gurobi_env)
    return _ENV


def dispose_gurobi_env():
    """Release the Env, handing its WLS session back.

    Registered to run at interpreter exit, which is the only time most callers
    need it. Call it directly to return the session earlier -- but note that
    Gurobi ignores the request while any model built from the Env is still
    alive, so dispose those first."""
    global _ENV
    if _ENV is None:
        return
    env, _ENV = _ENV, None
    try:
        env.dispose()
    except gp.GurobiError:
        # Exit-time cleanup: the session lapses with the process anyway, and
        # a traceback from an atexit hook would bury the run's real output.
        pass
