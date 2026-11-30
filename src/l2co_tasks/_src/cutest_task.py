"""
CUTEst problems as tasks, through pycutest (ADR 0004).

CUTEst is the standard collection of nonlinear-optimization test
problems, written in SIF (a modelling format) and compiled to Fortran.
pycutest compiles a problem on first use and evaluates it, value and
gradient, in the compiled code. :func:`create_cutest_task` turns one
(problem, size) into a :class:`~l2co_tasks.Task` whose loss is a
:func:`~l2co_tasks.host_loss` (ADR 0003), so every optimizer runs on it.

What a CUTEst task looks like:

* **Its model is the problem's prescribed start** ``x0``, in the problem's
  own coordinates. This deliberately breaks the package convention of a
  ``[0, 1]^d`` model rescaled inside the loss: the start is part of the
  problem, and CUTEst variables differ in scale by orders of magnitude.
* **Unconstrained problems only.** l2co passes one ``(lo, hi)`` pair to
  every optimizer (l2co ADR 0020), and CUTEst's bounds are per variable.
  Problems whose only constraints are fixed variables count as
  unconstrained: pycutest drops fixed variables, so the model holds the
  free ones (ADR 0006).
* **``global_min`` comes from a committed table**, one row per (problem,
  size), so a task's identity is the same on every machine. A row also
  records the hash of the problem's SIF file: a problem corrected upstream
  no longer matches its row, and building it refuses until the table is
  regenerated. Passing ``global_min`` explicitly bypasses the table; that
  is how the table itself is built. The values the experiment can't reach
  by itself -- from the formula, from a special run, or an exclusion --
  are committed beside it as overrides (ADR 0006).
* **The tag is flat**, with the SIF parameters as one canonical string
  (``"N=10"``). A dict inside a tag would not hash the same in every
  process.

pycutest is GPL and needs a system CUTEst, so it is the optional
``[cutest]`` extra and is imported only when a CUTEst task is built or
evaluated. Even ``import pycutest`` fails until ``CUTEST`` is set.
"""

#                                                                       Modules
# =============================================================================

# Standard
from __future__ import annotations

import csv
import functools
import hashlib
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Third-party
import jax.numpy as jnp
import numpy as np
import pandas as pd
from f3dasm import Block, ExperimentData

# Local
from .constraints import Box
from .cutest_sif import INSTALL_HINT, sif_path
from .host_objective import host_loss
from .task import Task

#                                                          Authorship & Credits
# =============================================================================
__author__ = "Martin van der Schelling (M.P.vanderSchelling@tudelft.nl)"
__credits__ = ["Martin van der Schelling"]
__status__ = "Stable"
# =============================================================================

__all__ = [
    "CutestOverride",
    "CutestTableSampler",
    "create_cutest_task",
    "cutest_global_min_overrides",
]

#: The committed ``global_min`` table (ADR 0004).
_TABLE_PATH = Path(__file__).with_name("cutest_global_min.csv")

#: Its columns, in order. ``sif_params`` is the canonical string
#: (:func:`_sif_params_str`); ``source`` names the evidence the value rests
#: on: ``"override"``, ``"reached"`` or ``"soltn"`` (ADR 0006), or
#: ``"estimate"`` on a row written before ADR 0006; ``excluded`` is empty,
#: or the reason the problem is left out, in which case ``global_min`` is
#: empty. ``n`` may be empty only on an excluded row: a size that fails to
#: build has no known number of variables.
_TABLE_COLUMNS = (
    "problem",
    "sif_params",
    "n",
    "sif_sha256",
    "global_min",
    "source",
    "excluded",
)

#: The committed overrides (ADR 0006): values and exclusions the table
#: experiment applies instead of what it reaches by itself.
_OVERRIDES_PATH = Path(__file__).with_name("cutest_global_min_overrides.csv")

#: Their columns, in order. A row gives ``global_min`` or ``excluded``,
#: never both, and always a ``basis``.
_OVERRIDE_COLUMNS = (
    "problem",
    "sif_params",
    "sif_sha256",
    "global_min",
    "excluded",
    "basis",
)

#: The constraint classes built as unconstrained tasks: pycutest drops
#: fixed variables, so a ``"fixed"`` problem is unconstrained in the
#: variables that remain (ADR 0006).
_UNCONSTRAINED_CLASSES = ("unconstrained", "fixed")

#: pycutest's value for "no bound".
_NO_BOUND = 1e20

SifParams = tuple[tuple[str, int | float], ...]


def _pycutest() -> Any:
    """Import pycutest, or explain what is missing."""
    try:
        import pycutest
    except (ImportError, RuntimeError) as error:
        raise ImportError(
            "CUTEst tasks need pycutest and a CUTEst installation: "
            + INSTALL_HINT
        ) from error
    return pycutest


def _parse_sif_value(text: str) -> int | float:
    """A SIF-parameter value from its canonical string: int if it is one."""
    try:
        return int(text)
    except ValueError:
        return float(text)


def _canonical_sif_params(
    sif_params: Mapping[str, int | float] | str | None,
) -> SifParams:
    """``sif_params`` as a sorted, hashable tuple of pairs.

    Accepts a mapping, or the canonical string a table row and a task tag
    hold (``"M=20,N=10"``), so a task-set row can carry it as one column.
    """
    if isinstance(sif_params, str):
        pairs = {}
        for item in filter(None, sif_params.split(",")):
            name, sep, value = item.partition("=")
            if not sep or not name:
                raise ValueError(
                    f"SIF parameters as a string are 'NAME=VALUE,...'; "
                    f"got {sif_params!r}"
                )
            pairs[name] = _parse_sif_value(value)
        sif_params = pairs
    return tuple(sorted((sif_params or {}).items()))


def _sif_params_str(sif_params: SifParams) -> str:
    """The canonical string form, e.g. ``"N=10"``; empty for none."""
    return ",".join(f"{name}={value}" for name, value in sif_params)


def _sif_sha256(problem: str) -> str:
    """sha256 of the problem's SIF file in ``$MASTSIF``."""
    return hashlib.sha256(sif_path(problem).read_bytes()).hexdigest()


@dataclass(frozen=True)
class _TableRow:
    """One row of the ``global_min`` table; see :data:`_TABLE_COLUMNS`."""

    n: int | None
    sif_sha256: str
    global_min: float | None
    source: str
    excluded: str


@functools.cache
def _read_table(path: Path) -> dict[tuple[str, str], _TableRow]:
    """The table at ``path``, keyed by ``(problem, sif_params)``."""
    rows: dict[tuple[str, str], _TableRow] = {}
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != _TABLE_COLUMNS:
            raise ValueError(
                f"{path} has columns {reader.fieldnames}, expected "
                f"{list(_TABLE_COLUMNS)}"
            )
        for record in reader:
            key = (record["problem"], record["sif_params"])
            if key in rows:
                raise ValueError(f"{path} lists {key} twice")
            if not record["n"] and not record["excluded"]:
                raise ValueError(
                    f"{path} gives {key} no n; only an excluded row may "
                    "leave it empty"
                )
            rows[key] = _TableRow(
                n=int(record["n"]) if record["n"] else None,
                sif_sha256=record["sif_sha256"],
                global_min=(
                    float(record["global_min"])
                    if record["global_min"]
                    else None
                ),
                source=record["source"],
                excluded=record["excluded"],
            )
    return rows


def _table_global_min(
    problem: str, params_str: str, sif_sha256: str, table: Path
) -> float:
    """``global_min`` for one (problem, size) from the table at ``table``.

    Raises
    ------
    ValueError
        If the table has no row for it, the row records an exclusion, or
        the problem's SIF file no longer matches the row.
    """
    label = f"{problem}({params_str})" if params_str else problem
    row = _read_table(table).get((problem, params_str))
    if row is None:
        raise ValueError(
            f"CUTEst problem {label} is not in the global_min table "
            f"({table}). The table is built by the "
            "cutest_global_min_table experiment in l2co_experiments; to "
            "build a task outside it, pass global_min explicitly (ADR 0004)."
        )
    if row.excluded:
        raise ValueError(
            f"CUTEst problem {label} is excluded from the task set: "
            f"{row.excluded}"
        )
    if row.sif_sha256 != sif_sha256:
        raise ValueError(
            f"CUTEst problem {label} has changed since the global_min table "
            "was built (its SIF file no longer matches the recorded hash). "
            "Regenerate the table (ADR 0004)."
        )
    if row.global_min is None:
        raise ValueError(f"the global_min table has no value for {label}")
    return row.global_min


@dataclass(frozen=True)
class CutestOverride:
    """One committed override of the CUTEst ``global_min`` table.

    The table experiment applies an override instead of, or on top of,
    what its arms reach (ADR 0006). Exactly one of ``global_min`` and
    ``excluded`` is set.

    Attributes
    ----------
    sif_sha256 : str
        sha256 of the SIF file the override was derived from. If the
        problem's file has changed since, the override is stale.
    global_min : float or None
        The value: from the formula, or reached only by a special run. The
        table stores the lower of it and what the arms reach.
    excluded : str
        The reason the row is excluded; empty for a value override.
    basis : str
        The evidence: the formula, the derivation or the run.
    """

    sif_sha256: str
    global_min: float | None
    excluded: str
    basis: str


@functools.cache
def _read_overrides(path: Path) -> dict[tuple[str, str], CutestOverride]:
    """The overrides at ``path``, keyed by ``(problem, sif_params)``."""
    rows: dict[tuple[str, str], CutestOverride] = {}
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != _OVERRIDE_COLUMNS:
            raise ValueError(
                f"{path} has columns {reader.fieldnames}, expected "
                f"{list(_OVERRIDE_COLUMNS)}"
            )
        for record in reader:
            key = (record["problem"], record["sif_params"])
            if key in rows:
                raise ValueError(f"{path} lists {key} twice")
            value, excluded = record["global_min"], record["excluded"]
            if bool(value) == bool(excluded):
                raise ValueError(
                    f"{path} gives {key} "
                    + ("both a value and" if value else "neither a value nor")
                    + " an exclusion; an override gives exactly one"
                )
            if not record["basis"].strip():
                raise ValueError(f"{path} gives {key} no basis")
            if not record["sif_sha256"]:
                raise ValueError(f"{path} gives {key} no sif_sha256")
            global_min = float(value) if value else None
            if global_min is not None and not math.isfinite(global_min):
                raise ValueError(
                    f"{path} gives {key} a non-finite value, {value}"
                )
            rows[key] = CutestOverride(
                sif_sha256=record["sif_sha256"],
                global_min=global_min,
                excluded=excluded,
                basis=record["basis"],
            )
    return rows


def cutest_global_min_overrides(
    path: str | Path | None = None,
) -> dict[tuple[str, str], CutestOverride]:
    """The committed overrides of the CUTEst ``global_min`` table.

    The values and exclusions the table experiment can't reach by itself
    (ADR 0006): formula values, values only a special run reached, and
    exclusions, each with its basis. l2co_experiments'
    ``cutest_global_min_table`` reads them; building a task does not.

    Parameters
    ----------
    path : str or Path or None, optional
        The overrides file; ``None`` (the default) is the committed one.

    Returns
    -------
    dict[tuple[str, str], CutestOverride]
        Keyed by ``(problem, sif_params)``, with ``sif_params`` the
        canonical string the table uses (``"N=10"``, ``""`` for none).

    Raises
    ------
    ValueError
        If the file's columns are wrong, or a row is listed twice, gives
        both a value and an exclusion or neither, has no basis or SIF
        hash, or has a non-finite value.
    """
    return dict(
        _read_overrides(_OVERRIDES_PATH if path is None else Path(path))
    )


class _CutestObjective:
    """A compiled CUTEst problem as a host objective (ADR 0003)."""

    def __init__(self, problem: Any):
        self._problem = problem

    def value(self, x: np.ndarray) -> float:
        return float(self._problem.obj(x))

    def value_and_grad(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        f, g = self._problem.obj(x, gradient=True)
        return float(f), np.asarray(g, dtype=np.float64)

    def hessian(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self._problem.hess(x), dtype=np.float64)


@dataclass(frozen=True)
class _CutestOpener:
    """Opens one CUTEst (problem, size); picklable and hashable.

    Attributes
    ----------
    problem : str
        CUTEst problem name.
    sif_params : SifParams
        SIF parameters as a sorted tuple of ``(name, value)`` pairs.
    """

    problem: str
    sif_params: SifParams = ()

    def __call__(self) -> _CutestObjective:
        problem = _pycutest().import_problem(
            self.problem, sifParams=dict(self.sif_params) or None
        )
        return _CutestObjective(problem)


def create_cutest_task(
    problem: str,
    sif_params: Mapping[str, int | float] | str | None = None,
    *,
    global_min: float | None = None,
    table: str | Path | None = None,
    box: tuple[float, float] | None = None,
) -> Task:
    """Create a task from an unconstrained CUTEst problem (ADR 0004).

    Needs the ``[cutest]`` extra and a CUTEst installation (``CUTEST``,
    ``SIFDECODE`` and ``MASTSIF`` set). The problem is compiled on first
    use, into ``PYCUTEST_CACHE``. A problem whose only constraints are
    fixed variables (class X) is unconstrained in the variables that
    remain once pycutest drops the fixed ones, and is built as such
    (ADR 0006).

    Parameters
    ----------
    problem : str
        CUTEst problem name, e.g. ``"ROSENBR"``.
    sif_params : Mapping[str, int | float] or str or None, optional
        SIF parameters selecting the size, e.g. ``{"N": 10}``, or their
        canonical string, ``"N=10"``, as a table row holds it; ``None``
        (the default) uses the problem's default. Use the values the SIF
        file lists, with integers for integer parameters: the table is
        keyed by the canonical string, so ``{"N": 10.0}`` is not
        ``{"N": 10}``.
    global_min : float or None, optional
        The task's ``global_min``. ``None`` (the default) reads it from the
        table; pass a value to build a task outside any table, as the
        experiment that builds the table does.
    table : str or Path or None, optional
        The table to read ``global_min`` from. ``None`` (the default) is
        the committed one; a path points at a provisional table, as the
        floor-test run does with the table experiment's output.
    box : tuple[float, float] or None, optional
        ``(lower, upper)`` limits on every variable, for a problem that is
        unbounded below without them: the task then carries a
        :class:`~l2co_tasks.Box`. BRKMCC is the one so far, with
        ``(1.05, 6.0)`` and a minimum of ``0.16904267919645`` (ADR 0004).
        A boxed task is not the unconstrained problem the table describes,
        so ``global_min`` must be given with it. ``None`` (the default)
        leaves the task unconstrained.

    Returns
    -------
    Task
        A task whose model is the problem's prescribed start ``x0`` (its
        free variables), in the problem's own coordinates, and whose loss
        is a host loss over the compiled problem. ``pass_rng`` is
        ``False`` and there is no dataset. The tag holds ``task_name``
        (``"cutest"``), ``fn_name`` (the problem), ``dimensionality``,
        ``noise`` (``False``), ``sif_params`` (canonical string),
        ``sif_sha256`` and the classification fields
        ``cutest_objective``, ``cutest_regular``, ``cutest_degree``,
        ``cutest_origin`` and ``cutest_internal``.

    Raises
    ------
    ImportError
        If pycutest or a CUTEst installation is missing.
    ValueError
        If the problem has constraints or bounds (other than fixed
        variables), integer or boolean variables, no SIF file, or -- when
        ``global_min`` is not given --
        no usable row in the table: missing, excluded, or built from a SIF
        file that has since changed. Also if ``box`` is given without
        ``global_min``, or does not contain the prescribed start.
    """
    if box is not None and global_min is None:
        raise ValueError(
            f"a box changes CUTEst problem {problem!r}, so the "
            "unconstrained table's global_min does not apply: pass "
            "global_min with box (ADR 0004)"
        )
    pycutest = _pycutest()
    properties = pycutest.problem_properties(problem)
    if properties["constraints"] not in _UNCONSTRAINED_CLASSES:
        raise ValueError(
            f"CUTEst problem {problem!r} has {properties['constraints']} "
            "constraints. Only unconstrained problems are supported, and "
            "those whose only constraints are fixed variables: optimizers "
            "take one (lo, hi) box for every parameter (l2co ADR 0020, "
            "ADR 0004)."
        )
    params = _canonical_sif_params(sif_params)
    params_str = _sif_params_str(params)
    sif_sha256 = _sif_sha256(problem)
    if global_min is None:
        global_min = _table_global_min(
            problem,
            params_str,
            sif_sha256,
            _TABLE_PATH if table is None else Path(table),
        )
    elif not math.isfinite(global_min):
        raise ValueError(f"global_min must be finite, got {global_min}")

    compiled = pycutest.import_problem(problem, sifParams=dict(params) or None)
    if np.any(np.asarray(compiled.vartype) != 0):
        raise ValueError(
            f"CUTEst problem {problem!r} has integer or boolean variables"
        )
    if np.any(compiled.bl > -_NO_BOUND) or np.any(compiled.bu < _NO_BOUND):
        raise ValueError(
            f"CUTEst problem {problem!r} is classified "
            f"{properties['constraints']} but bounds variables that "
            "pycutest leaves free; only unconstrained problems are "
            "supported (l2co ADR 0020)"
        )

    tag = {
        "task_name": "cutest",
        "fn_name": problem,
        "dimensionality": int(compiled.n),
        "noise": False,
        "sif_params": params_str,
        "sif_sha256": sif_sha256,
        "cutest_objective": properties["objective"],
        "cutest_regular": properties["regular"],
        "cutest_degree": properties["degree"],
        "cutest_origin": properties["origin"],
        "cutest_internal": properties["internal"],
    }
    constraints = (
        () if box is None else (Box(lower=float(box[0]), upper=float(box[1])),)
    )
    return Task(
        model=jnp.asarray(compiled.x0),
        loss_fn=host_loss(_CutestOpener(problem, params)),
        global_min=float(global_min),
        tag=tag,
        constraints=constraints,
    )


def cutest_problem_split(
    problems: Iterable[str], seed: int = 0
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Split SIF problem names into a train and a test half.

    Each problem is ranked by the sha256 of ``"{seed}:{problem}"``; the
    first half (rounded up) is train, the rest test. The rule uses only
    the standard library, so a split depends on the seed and the names
    alone, not on a library version. Every size of a problem lands on the
    same side, since the split sees only the name.

    Parameters
    ----------
    problems : iterable of str
        SIF problem names; duplicates count once.
    seed : int, optional
        Which split. ``0`` (the default) is the one ``cutest_train`` and
        ``cutest_test`` use.

    Returns
    -------
    train, test : tuple of str
        The two halves, each sorted by name.
    """
    ranked = sorted(
        set(problems),
        key=lambda problem: hashlib.sha256(
            f"{seed}:{problem}".encode()
        ).hexdigest(),
    )
    cut = math.ceil(len(ranked) / 2)
    return tuple(sorted(ranked[:cut])), tuple(sorted(ranked[cut:]))


class CutestTableSampler(Block):
    """The CUTEst task set: one row per valued row of a ``global_min`` table.

    The sampler behind ``conf/tasks/cutest.yaml``. It reads the committed
    table, or the one at ``table``, and emits a ``problem`` and a
    ``sif_params`` (canonical string) column for every row that has a
    value. Excluded rows are left out, since they can't be built. Pass the
    same ``table`` to :func:`create_cutest_task` through ``task_kwargs``,
    so the tasks read their ``global_min`` from the table that listed
    them.

    One table holds every (problem, size), whatever task set it belongs
    to; ``min_n`` and ``max_n`` pick a set's sizes out of it (ADR 0006).

    Parameters
    ----------
    table : str or Path or None, optional
        The table to list; ``None`` (the default) is the committed one.
    min_n, max_n : int or None, optional
        List only rows with ``min_n <= n <= max_n`` variables; ``None``
        (the default) leaves that side open.
    split : {None, "train", "test"}, optional
        List only the rows of one half of the problems those rows cover,
        as :func:`cutest_problem_split` splits them; ``None`` (the
        default) lists every row. The rows are the same as without a
        split, in the same order, so a half's tasks have the same IDs as
        in the whole set.
    split_seed : int, optional
        The seed of the split (default ``0``).

    Raises
    ------
    ValueError
        If ``split`` is not ``None``, ``"train"`` or ``"test"``.
    """

    def __init__(
        self,
        table: str | Path | None = None,
        min_n: int | None = None,
        max_n: int | None = None,
        split: str | None = None,
        split_seed: int = 0,
    ):
        self.table = None if table is None else Path(table)
        self.min_n = None if min_n is None else int(min_n)
        self.max_n = None if max_n is None else int(max_n)
        if split not in (None, "train", "test"):
            raise ValueError(
                f"split must be 'train', 'test' or None, not {split!r}"
            )
        self.split = split
        self.split_seed = int(split_seed)

    def _in_range(self, n: int | None) -> bool:
        if n is None:
            return False
        return (self.min_n is None or n >= self.min_n) and (
            self.max_n is None or n <= self.max_n
        )

    def call(self, data: ExperimentData, **kwargs: Any) -> ExperimentData:
        """The task-set rows, on ``data``'s domain.

        Raises
        ------
        ValueError
            If the table has no row with a value in the size range: a
            CUTEst task set with no tasks is a misconfiguration, not an
            empty result.
        """
        path = _TABLE_PATH if self.table is None else self.table
        rows = [
            {"problem": problem, "sif_params": params}
            for (problem, params), row in sorted(_read_table(path).items())
            if not row.excluded and self._in_range(row.n)
        ]
        if self.split is not None:
            train, test = cutest_problem_split(
                {row["problem"] for row in rows}, seed=self.split_seed
            )
            half = set(train if self.split == "train" else test)
            rows = [row for row in rows if row["problem"] in half]
        if not rows:
            raise ValueError(
                f"the CUTEst table {path} has no row with a value and "
                f"{self.min_n or 0} <= n <= {self.max_n or 'inf'}; build it "
                "with l2co_experiments' cutest_global_min_table (ADR 0004)"
            )
        domain = data.domain
        for name in ("problem", "sif_params"):
            if name not in domain.input_names:
                domain.add_parameter(name)
        return ExperimentData(
            domain=domain,
            input_data=pd.DataFrame(rows),
            project_dir=data.project_dir,
        )
