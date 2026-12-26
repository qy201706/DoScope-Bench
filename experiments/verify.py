"""Offline integrity checks. Only pass/fail status is exposed."""

import json
from collections import Counter, defaultdict
from hashlib import sha256

import numpy as np
import pyarrow.parquet as pq

from doscope.data import DATA, ROOT, dataset, require_data_bundle, split
from doscope.history import replay

from .aggregate import FAMILIES, WORKFLOWS, completion, matrices, tables
from .cohorts import family, holdout, workflow
from .timing import profiles


def require(test, reason):
    if not test:
        raise ValueError(reason)


def integrity():
    require_data_bundle()
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        if not line.strip():
            continue
        h, name = line.split("  ", 1)
        p = ROOT / name
        if not p.exists():
            raise FileNotFoundError(
                f"Missing benchmark file {name}. Extract DoScope-Bench-core-v1.0.0.tar.gz "
                "from https://doi.org/10.5281/zenodo.25655955 into the repository root."
            )
        require(
            p.resolve().is_relative_to(ROOT)
            and not p.is_symlink()
            and sha256(p.read_bytes()).hexdigest() == h,
            "Checksum mismatch in " + name,
        )


def verify():
    integrity()
    obs, labels = dataset()

    def load(f):
        return pq.read_table(DATA / (f + ".parquet")).to_pylist()

    names = ["train", "calibration", "test"]
    splits = [split(k) for k in names]
    require(list(map(len, splits)) == [5980, 2736, 2308], "Split sizes")
    require(sorted(np.concatenate(splits).tolist()) == list(range(11024)), "Incomplete partition")
    for name, ids in zip(names, splits):
        require(all(labels[i]["split"] == name for i in ids), "Incorrect split assignment")
    require(
        Counter(r["request_class_id"] for r in labels) == {0: 3544, 1: 3740, 2: 3740},
        "Class counts",
    )
    require(
        Counter(labels[i]["request_class_id"] for i in splits[2]) == {0: 714, 1: 800, 2: 794},
        "Test counts",
    )
    ids = [r["request_id"] for r in labels]
    require(
        len(set(ids)) == 11024
        and all([r["request_id"] for r in load(k)] == ids for k in ("schedule", "outcomes")),
        "Request key alignment",
    )
    bank = {r["prompt_id"] for r in load("prompts")}
    require(
        bank == {r["prompt_id"] for r in labels}
        and len(bank) == len({o["prompt_text"] for o in obs}) == 7806,
        "Prompt coverage",
    )
    windows = load("windows")
    require(
        len(windows) == 316
        and Counter(r["episode_id"] for r in labels)
        == {w["episode_id"]: w["requests"] for w in windows},
        "Window coverage",
    )
    arms = defaultdict(set)
    for r in windows:
        require(r["collection_condition"] != "H_SHARED", "Excluded window")
        if r["paired_block_id"]:
            arms[r["paired_block_id"]].add(r["arm"])
    require(
        len(arms) == 41 and all(a == {"0", "P", "C", "PC"} for a in arms.values()),
        "Incomplete matched blocks",
    )
    for data, keys in [
        (labels, ("episode_id", "prompt_id", "source_component", "paired_block_id")),
        (obs, ("principal_id", "prompt_text")),
    ]:
        for key in keys:
            groups = [{data[i][key] for i in group if data[i][key]} for group in splits]
            require(len(set.union(*groups)) == sum(map(len, groups)), "Split leak in " + key)
    require(
        not set(obs[0]).intersection(labels[0].keys() - {"request_id", "episode_id"}),
        "Labels as features",
    )
    require(all(o["parse_complete_ns"] >= o["arrival_ns"] >= 0 for o in obs), "Bad arrival order")
    with np.load(DATA / "features/inputs.npz", allow_pickle=False) as x:
        require(
            set(x.files)
            == {"history", "nfstream", "lucid", "exosphere", "traffic_bytes", "tokens", "segments"},
            "Feature schema",
        )
        require(
            all(len(x[k]) == len(obs) and np.isfinite(x[k]).all() for k in x.files),
            "Invalid inputs",
        )
        np.testing.assert_allclose(x["history"], replay(obs)[0], rtol=1e-13, atol=1e-14)
    holdout(labels)
    for part, expected in zip(names, [(2916, 264, 1142), (1296, 132, 528), (868, 132, 528)]):
        require(
            tuple(len(workflow(labels, m, part)) for m in WORKFLOWS) == expected,
            "Workflow populations",
        )
    require(
        [len(family(labels, m, "test")) - 714 for m in FAMILIES] == [800, 160, 160, 160, 155, 159],
        "Family counts",
    )
    require(
        tuple(round(v, 2) for v in completion().values()) == (24.31, 31.97, 35.62, 46.42),
        "Section III-C",
    )
    require(tables() == json.loads((ROOT / "paper/expected.json").read_text()), "Tables IV-VIII")
    require(tuple(x.shape for x in matrices()) == ((3, 3), (7, 7)), "Transfer grids")
    values = profiles()
    require(
        all(np.isfinite(v).all() for x in values for v in x.values()), "Matched timing coverage"
    )


def verify_projection():
    from .aggregate import read
    from .projection import project

    expected = read("embedding.csv")
    points = project()
    require(len(points) == len(expected) == 1320, "Projection size")
    for r, x in zip(expected, points):
        require(
            all(r[k] == x[k] for k in ("scenario", "representation", "role")), "Projection order"
        )
    try:
        np.testing.assert_allclose(
            [[r["x"], r["y"]] for r in points],
            [[float(r["x"]), float(r["y"])] for r in expected],
            rtol=0,
            atol=5e-6,
        )
    except AssertionError as exc:
        import sklearn

        if sklearn.__version__ != "1.7.2":
            raise AssertionError(
                f"{exc}\nNote: Figure 7 exact t-SNE coordinate parity (atol=5e-6) was frozen with "
                f"scikit-learn==1.7.2 (detected {sklearn.__version__}). Install requirements-lock.txt "
                "for strict coordinate verification."
            ) from exc
        raise
