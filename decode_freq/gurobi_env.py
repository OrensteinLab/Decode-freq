"""Gurobi environment setup.

Gurobi's bundled trial license caps model size well below what these models
need once candidate counts grow, so the solvers look for WLS credentials in a
`gurobi.json` at the repository root (see gurobi.json.example). That file
holds a licence secret and is gitignored -- if it is absent we fall back to
the default environment, which is enough for the small examples.
"""

import json
import os

import gurobipy as gp

GUROBI_JSON = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gurobi.json"
)


def gurobi_env():
    """A Gurobi Env using the WLS credentials in gurobi.json if present."""
    if os.path.exists(GUROBI_JSON):
        with open(GUROBI_JSON) as f:
            params = json.load(f)
        return gp.Env(params=params)
    return gp.Env()
