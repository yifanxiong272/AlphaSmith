"""Coverage of a framework's own code while test cases run on it.

A meter measures each native execution in its worker and the checking process merges what the executions covered.
Two kinds exist. `statements` counts the statements and branches covered in the framework's measured files
(`python.py`, by coverage.py; `javascript.py`, by Istanbul, for the frameworks in Node, whose packages
`instrument.mjs` instruments first). `contexts` counts the edges covered in Python code together with the calling
contexts they were covered in (`contexts.py`). What counts as a framework's code is the same for both: the scopes
of its entry in `backends/catalog.py`.

Every meter has the same interface: `preload()` before any worker starts, `execution()` around one native
execution and `executed()` after it, in the worker; `merge(arcs)`, `snapshot(detail=False)` and `checkpoint()` in
the checking process. What `executed()` returns is never empty, so that an execution whose worker returned no
measurement (an empty dictionary) is told from one that covered nothing.
"""

from ..backends.catalog import PROJECTS

KINDS = ("statements", "contexts")
MEASURED = "(measured)"  # An entry of every statement measurement, beside the files' own.


def meter(projects: tuple[str, ...], kind: str):
    """The meter of `kind` for the code of the selected frameworks."""
    if kind not in KINDS:
        raise ValueError(f"coverage is one of {KINDS}")
    selected = [PROJECTS[project] for project in projects]
    scopes = {name: prefixes for item in selected for name, prefixes in item.scopes.items()}
    if any(item.javascript for item in selected):
        if len(projects) != 1 or kind != "statements":
            raise ValueError("a framework in Node is measured alone, by statements")
        from .javascript import JsCoverage
        return JsCoverage(projects[0], selected[0].backend().bridge, scopes)
    if kind == "contexts":
        from .contexts import Contexts
        return Contexts(scopes)
    from .python import CodeCoverage
    return CodeCoverage.installed(tuple(package for item in selected for package in item.packages), scopes)
