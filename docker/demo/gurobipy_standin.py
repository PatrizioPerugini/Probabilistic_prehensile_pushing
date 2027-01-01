"""Empty stand-in for gurobipy (not the Gurobi package): any use raises."""


class _Absent:
    def __getattr__(self, name):
        raise RuntimeError("gurobipy is a stand-in in this image; Gurobi is not installed")


GRB = _Absent()


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    raise RuntimeError("gurobipy is a stand-in in this image; Gurobi is not installed")
