"""Statement and branch coverage of a framework's Python code, in fixed scopes, by coverage.py."""

from importlib import import_module
from importlib.metadata import distribution
from pathlib import Path

from . import MEASURED


class CodeCoverage:
    """Branch coverage of the named scopes' union, measured only during native execution."""

    def __init__(self, files: dict[str, Path], scopes: dict[str, tuple[str, ...]]):
        import coverage
        from coverage import Coverage
        from coverage.python import PythonFileReporter

        from ..execution import SHIELDED

        if Coverage.current() is not None:
            raise ValueError("implementation measurement cannot nest inside another coverage collector")
        prefixes = tuple(prefix for group in scopes.values() for prefix in group)
        self.files = {name: path.resolve() for name, path in sorted(files.items()) if name.startswith(prefixes)}
        if not self.files:
            raise ValueError("implementation measurement requires a nonempty source manifest")
        self.scopes = {"all": tuple(self.files), **{
            scope: tuple(name for name in self.files if name.startswith(prefixes))
            for scope, prefixes in scopes.items()
        }}
        if "all" in scopes or any(not names for names in self.scopes.values()):
            raise ValueError("scopes must be nonempty; 'all' is reserved")
        SHIELDED.append(str(Path(coverage.__file__).parent))  # Its tracers lock shared data.
        self.collector = Coverage(branch=True, data_file=None, config_file=False,
                                  concurrency=["thread"], include=[str(path) for path in self.files.values()])
        # Register unexecuted files too: the denominator cannot depend on hits.
        self.collector.get_data().add_arcs({str(path): [] for path in self.files.values()})
        # Static analysis once; progress snapshots map executed lines onto these statements.
        self.reporters = {name: PythonFileReporter(str(path), self.collector) for name, path in self.files.items()}
        self.statements = {name: reporter.lines() for name, reporter in self.reporters.items()}
        # A branch is an arc out of a statement with several exits.
        self.branches = {name: {arc for arc in reporter.arcs() if reporter.exit_counts().get(arc[0], 0) > 1}
                         for name, reporter in self.reporters.items()}
        self.merged: dict[str, set] = {}  # Arcs the checking process has merged.
        self.checkpointed: dict[str, set] = {}  # Merged arcs that a checkpoint has already recorded.

    @classmethod
    def installed(cls, packages: tuple[str, ...], scopes: dict[str, tuple[str, ...]]):
        files = {}
        for package in packages:
            dist = distribution(package)
            for entry in dist.files or ():
                if entry.suffix == ".py":
                    if str(entry) in files:
                        raise ValueError(f"overlapping source ownership: {entry}")
                    files[str(entry)] = Path(dist.locate_file(entry))
        return cls(files, scopes)

    def preload(self):
        """Import every measured module before any worker forks, so no execution measures import-time code."""
        for name in self.files:
            try:
                import_module(name.removesuffix(".py").replace("/", ".").removesuffix(".__init__"))
            except (Exception, SystemExit):  # Optional integrations whose own dependencies are absent.
                pass

    def collect(self):
        return self.collector.collect()

    def execution(self):
        """Measure one execution in its fresh worker; discard any data inherited from the parent."""
        self.collector.erase()
        return self.collect()

    def executed(self) -> dict[str, set]:
        """The arcs of the last measured execution: whether they count is decided once it is judged."""
        data = self.collector.get_data()
        return {MEASURED: {True}, **{path: set(arcs) for path in data.measured_files() if (arcs := data.arcs(path))}}

    def merge(self, arcs: dict[str, set]):
        """Add the arcs of an accepted execution to those measured here."""
        arcs = {path: values for path, values in arcs.items() if path != MEASURED}
        for path, values in arcs.items():
            self.merged.setdefault(path, set()).update(values)
        self.collector.get_data().add_arcs({path: list(values) for path, values in arcs.items()})

    def checkpoint(self) -> dict[str, dict]:
        """Per file, the statements and branches that the arcs merged since the last checkpoint newly cover,
        so that checkpoints record each once."""
        delta = {}
        for name, path in self.files.items():
            arcs, before = self.merged.get(str(path), set()), self.checkpointed.setdefault(name, set())
            if not arcs - before:
                continue
            (old_lines, old_branches), (lines, branches) = self.covered(name, before), self.covered(name, arcs)
            delta[name] = {"lines": sorted(lines - old_lines), "branches": sorted(branches - old_branches)}
            self.checkpointed[name] = set(arcs)
        return delta

    def covered(self, name: str, arcs) -> tuple[set, set]:
        """The statements and the branches of a file that executed arcs cover."""
        reporter = self.reporters[name]
        lines = self.statements[name] & reporter.translate_lines({line for arc in arcs for line in arc if line > 0})
        return lines, self.branches[name] & set(reporter.translate_arcs(arcs))

    def snapshot(self, *, detail=False):
        """Covered statements and executed arcs per scope; `detail` adds each file's branches, counted as a
        checkpoint counts them."""
        data = self.collector.get_data()
        files = {}
        for name, path in self.files.items():
            lines, arcs = data.lines(str(path)) or (), data.arcs(str(path)) or ()
            covered = self.statements[name] & self.reporters[name].translate_lines(lines)
            files[name] = {"statements": len(self.statements[name]), "covered_statements": len(covered),
                           "covered_arcs": len(arcs)}
            if detail:
                files[name].update(branches=len(self.branches[name]),
                                   covered_branches=len(self.covered(name, arcs)[1]))
        metrics = tuple(next(iter(files.values()))) if files else ()
        scopes = {scope: {metric: sum(files[name][metric] for name in names) for metric in metrics}
                  for scope, names in self.scopes.items()}
        return {"scopes": scopes, "files": files} if detail else scopes
