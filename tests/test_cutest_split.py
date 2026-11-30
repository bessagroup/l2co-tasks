"""The CUTEst train/test split: ``cutest_train`` and ``cutest_test``.

The split is by SIF problem (every size of a problem on one side), a
seeded 50/50 over the problems of ``cutest``. None of this needs pycutest:
the sampler only reads the committed table. The one test that builds
tasks is skipped without CUTEst.
"""

from __future__ import annotations

import hashlib
from importlib import resources

import pytest
from f3dasm import ExperimentData
from f3dasm.design import Domain
from hydra.utils import instantiate
from omegaconf import OmegaConf

from l2co_tasks import CutestTableSampler, cutest_problem_split

# The seed-0 train half of ``cutest`` (n <= 100) on the committed table,
# written down when the split was introduced (l2co-tasks#62). Results for
# both halves are read by task ID from the databank store
# databank_2026_11/cutest_modopt_fixed2000.zarr, so a change here is a
# change of which problems are trained on and which are held out.
_TRAIN_SEED_0 = (
    "ARGLINA ARGLINB ARGLINC ARWHEAD BA-L1LS BARD BENNETT5LS BOX BOX3 "
    "BOXPOWER BROWNAL BROYDN7D CERI651DLS CERI651ELS CHWIRUT1LS CLUSTERLS "
    "COSINE CRAGGLVY CUBE CURLY10 CURLY30 DANIWOODLS DENSCHNB DENSCHNE "
    "DEVGLA1 DEVGLA2 DIAMON3DLS DIXMAANA1 DIXMAAND DIXMAANE1 DIXMAANF "
    "DIXMAANH DIXMAANI1 DIXMAANJ DIXMAANL DIXMAANP DIXON3DQ DMN15102LS "
    "DMN15103LS DMN15333LS DQDRTIC DQRTIC ECKERLE4LS EIGENALS EIGENCLS "
    "ELATVIDU ENSOLS ERRINROS EXP2 EXPFIT EXTROSNB FBRAIN3LS FLETCBV3 "
    "FMINSRF2 GAUSS1LS GAUSSIAN GBRAINLS GENHUMPS GENROSE GROWTHLS HATFLDE "
    "HATFLDFL HATFLDFLS HELIX HIMMELBB HIMMELBCLS HIMMELBF HIMMELBG "
    "HYDCAR6LS JUDGE KIRBY2LS KOWOSB LANCZOS1LS LANCZOS2LS LRIJCNN1 LSC2LS "
    "LUKSAN11LS LUKSAN12LS LUKSAN13LS LUKSAN14LS MARATOSB METHANL8LS MEXHAT "
    "MEYER3 MGH10LS MGH10SLS MGH17LS MGH17SLS MISRA1ALS NCB20B NELSONLS "
    "NONCVXU2 PALMER2C PALMER5D PALMER6C PALMER7C PENALTY1 POWELLSG PRICE4 "
    "QING RAT43LS RECIPELS ROSENBRTU SCHMVETT SCOSINE SCURLY10 SCURLY30 "
    "SENSORS SINEVAL SINQUAD SINQUAD2 SISSER SPIN2LS SROSENBR SSI STREG "
    "TESTQUAD THURBERLS TOINTGOR TOINTPSP TOINTQOR TQUARTIC TRIGON1 TRIGON2 "
    "VANDANMSLS VARDIM VESUVIOLS VESUVIOULS VIBRBEAM WATSON WAYSEA2 WOODS "
    "YATP2CLS YFITU ZANGWIL2"
).split()
# sha256 of the seed-0 test half's sorted names joined by newlines.
_TEST_SEED_0_SHA256 = (
    "87e2b3412db04795f2eab52f4659caefccf3a0cc2edded13fb9e65bed931e385"
)
_REREAD = (
    "the CUTEst split changed (seed, rule or committed table): the "
    "cutest_train / cutest_test halves read from "
    "databank_2026_11/cutest_modopt_fixed2000.zarr must be re-read and "
    "anything chosen on the old train half re-chosen"
)


def _rows(tmp_path, **kwargs):
    data = ExperimentData(domain=Domain(), project_dir=tmp_path)
    out = CutestTableSampler(max_n=100, **kwargs).call(data=data)
    return [
        (sample.input_data["problem"], sample.input_data["sif_params"])
        for _, sample in out
    ]


def test_split_halves_partition_the_problems():
    problems = [f"P{i:03d}" for i in range(7)]
    train, test = cutest_problem_split(problems, seed=0)
    assert len(train) == 4 and len(test) == 3
    assert set(train).isdisjoint(test)
    assert sorted([*train, *test]) == problems
    assert list(train) == sorted(train) and list(test) == sorted(test)


def test_seed_0_split_of_the_committed_table_is_pinned(tmp_path):
    problems = sorted({problem for problem, _ in _rows(tmp_path)})
    assert len(problems) == 270, _REREAD
    train, test = cutest_problem_split(problems, seed=0)
    assert list(train) == _TRAIN_SEED_0, _REREAD
    digest = hashlib.sha256("\n".join(test).encode()).hexdigest()
    assert digest == _TEST_SEED_0_SHA256, _REREAD


def test_sampler_halves_split_the_cutest_rows_by_problem(tmp_path):
    full = _rows(tmp_path)
    train = _rows(tmp_path, split="train")
    test = _rows(tmp_path, split="test")
    assert len(full) == 467
    assert len(train) + len(test) == 467
    train_problems = {problem for problem, _ in train}
    test_problems = {problem for problem, _ in test}
    # Disjoint by problem: no problem has sizes on both sides.
    assert train_problems.isdisjoint(test_problems)
    assert sorted(train_problems) == _TRAIN_SEED_0
    # Each half is the full set's rows, unchanged and in the same order.
    assert train == [row for row in full if row[0] in train_problems]
    assert test == [row for row in full if row[0] in test_problems]


def test_sampler_refuses_an_unknown_split():
    with pytest.raises(ValueError, match="'train', 'test' or None"):
        CutestTableSampler(split="validation")


def _shipped(name):
    raw = OmegaConf.create(
        resources.files("l2co_tasks.conf.tasks")
        .joinpath(f"{name}.yaml")
        .read_text()
    )
    return OmegaConf.create({"seed": 0, "tasks": raw}).tasks


@pytest.mark.parametrize("split", ["train", "test"])
def test_shipped_half_is_cutest_with_a_split(split, tmp_path):
    half = _shipped(f"cutest_{split}")
    assert half.sampler.split == split
    assert half.sampler.split_seed == 0
    # Apart from the split, the half is configured exactly as cutest.yaml.
    trimmed = OmegaConf.to_container(half, resolve=True)
    del trimmed["sampler"]["split"], trimmed["sampler"]["split_seed"]
    assert trimmed == OmegaConf.to_container(_shipped("cutest"), resolve=True)
    # The sampler it configures lists that half.
    data = ExperimentData(domain=Domain(), project_dir=tmp_path / "ed")
    rows = [
        (sample.input_data["problem"], sample.input_data["sif_params"])
        for _, sample in instantiate(half.sampler).call(data=data)
    ]
    assert rows == _rows(tmp_path, split=split)


def _cutest_available() -> bool:
    try:
        import pycutest  # noqa: F401
    except (ImportError, RuntimeError):
        return False
    return True


@pytest.mark.skipif(
    not _cutest_available(),
    reason="needs pycutest and a CUTEst installation (CUTEST, SIFDECODE, "
    "MASTSIF)",
)
@pytest.mark.parametrize("split", ["train", "test"])
def test_half_tasks_have_their_cutest_ids(split, tmp_path):
    """A half's task is the cutest task: same ID, read from the same store."""

    def build(cfg, problem, sif_params):
        factory = instantiate(cfg.data_generator)
        kwargs = OmegaConf.to_container(cfg.task_kwargs, resolve=True)
        return factory(problem=problem, sif_params=sif_params, **kwargs)

    half, full = _shipped(f"cutest_{split}"), _shipped("cutest")
    for problem, sif_params in _rows(tmp_path, split=split)[:3]:
        assert (
            build(half, problem, sif_params).hash
            == build(full, problem, sif_params).hash
        )
