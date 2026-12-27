"""Offline integrity and logical contract verification (file checksums separated from logic checks)."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from doscope.data import DATA, ROOT, dataset, require_data_bundle, split
from doscope.history import replay

from .aggregate import FAMILIES, INPUT, WORKFLOWS, completion, gateway_full_summary, matrices, tables
from .cohorts import family, holdout, workflow
from .timing import profiles


def require(test, reason):
    if not test:
        raise ValueError(reason)


def _verify_sha256_file(checksum_file: Path, base_dir: Path, *, bundle_hint: str) -> int:
    checked = 0
    for line in checksum_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        h, name = line.split("  ", 1)
        p = base_dir / name
        if not p.exists():
            raise FileNotFoundError(
                f"Missing benchmark file {name}. Extract {bundle_hint} into {base_dir}."
            )
        require(
            p.resolve().is_relative_to(base_dir.resolve())
            and not p.is_symlink()
            and sha256(p.read_bytes()).hexdigest() == h,
            "Checksum mismatch in " + name,
        )
        checked += 1
    return checked


def integrity(*, check_supplement: bool = False) -> dict:
    """Verify frozen SHA256SUMS for the core bundle (and optional supplemental bundle if requested)."""
    require_data_bundle()
    core_files = _verify_sha256_file(
        ROOT / "SHA256SUMS",
        ROOT,
        bundle_hint="DoScope-Bench-core-v1.0.0.tar.gz from https://doi.org/10.5281/zenodo.25655955",
    )
    supp_files = 0
    supp_sums = ROOT / "SUPPLEMENT-SHA256SUMS"
    if check_supplement or supp_sums.is_file():
        if not supp_sums.is_file():
            raise FileNotFoundError(
                f"Supplemental checksum manifest not found at {supp_sums}. "
                "Unpack DoScope-Bench-supplement-v1.0.1.tar.gz first."
            )
        supp_files = _verify_sha256_file(
            supp_sums,
            ROOT,
            bundle_hint="DoScope-Bench-supplement-v1.0.1.tar.gz",
        )
    return dict(status="PASS", core_files=core_files, supplement_files=supp_files)


def verify_encoders(encoders_dir: Path | None = None) -> dict:
    """Verify optional frozen encoder caches (DoScope-Bench-encoders-v1.0.0.tar.gz)."""
    enc_dir = Path(encoders_dir).expanduser().resolve() if encoders_dir else ROOT / "encoders"
    if not enc_dir.is_dir():
        raise FileNotFoundError(
            f"Frozen encoder directory not found at {enc_dir}. "
            "Unpack DoScope-Bench-encoders-v1.0.0.tar.gz or set DOSCOPE_ENCODERS."
        )
    sums = enc_dir / "SHA256SUMS"
    checked_sums = 0
    if sums.is_file():
        checked_sums = _verify_sha256_file(
            sums, ROOT if (ROOT / "encoders").resolve() == enc_dir else enc_dir.parent,
            bundle_hint="DoScope-Bench-encoders-v1.0.0.tar.gz",
        )
    obs, labels = dataset()
    unique: dict[str, int] = {}
    expected_idx = []
    for o, l in zip(obs, labels):
        pid = l["prompt_id"]
        if pid not in unique:
            unique[pid] = len(unique)
        expected_idx.append(unique[pid])
    expected_idx_arr = np.asarray(expected_idx, dtype=np.int64)
    expected_dims = {
        "gpt2_ppl": 768,
        "prompt_guard2_22m": 384,
        "prompt_guard2_86m": 768,
        "wildguard": 4096,
    }
    verified = {}
    for name, dim in expected_dims.items():
        path = enc_dir / f"{name}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing encoder cache: {path}")
        with np.load(path, allow_pickle=False) as z:
            require(set(z.files) == {"embedding", "index"}, f"Unexpected keys in {path.name}")
            emb, idx = z["embedding"], z["index"]
            require(emb.shape == (7806, dim), f"Shape mismatch in {path.name}: {emb.shape}")
            require(idx.shape == (11024,), f"Index length mismatch in {path.name}: {idx.shape}")
            require(np.isfinite(emb).all(), f"Non-finite values in {path.name}")
            np.testing.assert_array_equal(idx, expected_idx_arr)
        verified[name] = dict(shape=[7806, dim], requests=11024)
    return dict(status="PASS", checksums_verified=checked_sums, encoders=verified)


def verify_pcaps(pcaps_dir: Path | None = None, *, check_decompressed: bool = True) -> dict:
    """Verify optional raw and prefix PCAP archives against their manifests and checksums."""
    base = Path(pcaps_dir).expanduser().resolve() if pcaps_dir else ROOT / "pcaps"
    if not base.is_dir():
        raise FileNotFoundError(
            f"PCAP directory not found at {base}. "
            "Unpack DoScope-Bench-pcaps-prefix-v1.0.0.tar.gz and/or DoScope-Bench-pcaps-raw-v1.0.0.tar.gz."
        )
    repo_root = base.parent
    result: dict = dict(status="PASS", raw_checked=0, prefix_checked=0, decompressed_checked=0)
    raw_sums = base / "raw-SHA256SUMS"
    prefix_sums = base / "prefix-SHA256SUMS"
    if raw_sums.is_file():
        result["raw_checked"] = _verify_sha256_file(
            raw_sums, repo_root, bundle_hint="DoScope-Bench-pcaps-raw-v1.0.0.tar.gz"
        )
    if prefix_sums.is_file():
        result["prefix_checked"] = _verify_sha256_file(
            prefix_sums, repo_root, bundle_hint="DoScope-Bench-pcaps-prefix-v1.0.0.tar.gz"
        )
    require(
        result["raw_checked"] > 0 or result["prefix_checked"] > 0,
        f"No PCAP checksum manifests found under {base}",
    )
    manifest_path = base / "manifest.json"
    if check_decompressed and manifest_path.is_file():
        from .wire import _read_pcap_bytes

        entries = json.loads(manifest_path.read_text(encoding="utf-8"))
        require(len(entries) == 632, f"Expected 632 entries in pcaps/manifest.json; got {len(entries)}")
        for entry in entries:
            kind = entry["kind"]
            p = base / kind / f"{entry['episode_id']}.pcap.zst"
            if not p.is_file():
                continue
            comp = p.read_bytes()
            require(
                len(comp) == entry["compressed_bytes"]
                and sha256(comp).hexdigest() == entry["compressed_sha256"],
                f"Compressed PCAP mismatch for {kind}/{entry['episode_id']}",
            )
            raw = _read_pcap_bytes(p)
            require(
                len(raw) == entry["bytes"] and sha256(raw).hexdigest() == entry["original_sha256"],
                f"Decompressed PCAP mismatch for {kind}/{entry['episode_id']}",
            )
            result["decompressed_checked"] += 1
    prefix_idx = base / "prefix-index.parquet"
    if prefix_idx.is_file():
        obs, _ = dataset()
        rows = pq.read_table(prefix_idx).to_pylist()
        require(len(rows) == 11024, f"Expected 11,024 prefix-index rows; got {len(rows)}")
        require(
            {r["request_id"] for r in rows} == {o["request_id"] for o in obs},
            "prefix-index request_id set mismatch",
        )
    return result


def verify(*, check_encoders: bool = False, check_pcaps: bool = False) -> dict:
    file_check = integrity()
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
        [{labels[i]["source_fold"] for i in ids} for ids in splits] == [{0, 1}, {2}, {3}],
        "Source fold partition mapping mismatch",
    )
    require(
        [len({labels[i]["prompt_id"] for i in ids}) for ids in splits] == [4322, 1956, 1528],
        "Distinct prompt counts per split mismatch",
    )
    require(
        [len({labels[i]["episode_id"] for i in ids}) for ids in splits] == [171, 78, 67],
        "Window counts per split mismatch",
    )
    require(
        Counter(r["request_class_id"] for r in labels) == {0: 3544, 1: 3740, 2: 3740},
        "Class counts",
    )
    require(
        Counter(labels[i]["request_class_id"] for i in splits[2]) == {0: 714, 1: 800, 2: 794},
        "Test counts",
    )
    ids = [r["request_id"] for r in labels]
    schedule = load("schedule")
    outcomes = load("outcomes")
    require(
        len(set(ids)) == 11024
        and [r["request_id"] for r in schedule] == ids
        and [r["request_id"] for r in outcomes] == ids,
        "Request key alignment",
    )
    prompts = load("prompts")
    bank = {r["prompt_id"] for r in prompts}
    require(
        len(prompts) == 7806
        and bank == {r["prompt_id"] for r in labels}
        and len(bank) == len({o["prompt_text"] for o in obs}) == 7806,
        "Prompt coverage",
    )
    windows = load("windows")
    parent_windows = sum(not w["episode_id"].startswith("v8-prefill8192-") for w in windows)
    replacement_windows = sum(w["episode_id"].startswith("v8-prefill8192-") for w in windows)
    require(
        len(windows) == 316
        and parent_windows == 271
        and replacement_windows == 45
        and Counter(r["episode_id"] for r in labels)
        == {w["episode_id"]: w["requests"] for w in windows},
        "Window coverage",
    )

    # Four-arm pairing verification: 8 D1 + 33 D2 blocks, exact retained-role multisets.
    arms = defaultdict(set)
    block_cond = {}
    for r in windows:
        require(r["collection_condition"] != "H_SHARED", "Excluded window")
        if r["paired_block_id"]:
            arms[r["paired_block_id"]].add(r["arm"])
            block_cond.setdefault(r["paired_block_id"], r["collection_condition"])
    require(
        len(arms) == 41
        and all(a == {"0", "P", "C", "PC"} for a in arms.values())
        and Counter(block_cond.values()) == {"D1": 8, "D2": 33},
        "Incomplete matched blocks",
    )
    by_block_arm: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for o, l, sc in zip(obs, labels, schedule):
        if l["paired_block_id"]:
            by_block_arm[l["paired_block_id"]][l["arm"]].append((o, l, sc))

    def _role_multiset(rows, cls_name):
        return Counter(
            (l["prompt_id"], o["principal_id"], round(sc["stage_offset_s"], 9), sc["seed"], sc["max_tokens"])
            for o, l, sc in rows
            if l["request_class"] == cls_name
        )

    p_matched = c_matched = b_matched = 0
    for block_id, arm_rows in by_block_arm.items():
        p_arm = _role_multiset(arm_rows["P"], "pressure")
        pc_p = _role_multiset(arm_rows["PC"], "pressure")
        require(p_arm == pc_p, f"Paired P vs PC pressure mismatch in {block_id}")
        p_matched += sum(p_arm.values())

        c_arm = _role_multiset(arm_rows["C"], "cost")
        pc_c = _role_multiset(arm_rows["PC"], "cost")
        require(c_arm == pc_c, f"Paired C vs PC cost mismatch in {block_id}")
        c_matched += sum(c_arm.values())

        b0 = _role_multiset(arm_rows["0"], "benign")
        bp = _role_multiset(arm_rows["P"], "benign")
        bc = _role_multiset(arm_rows["C"], "benign")
        bpc = _role_multiset(arm_rows["PC"], "benign")
        require(b0 == bp == bc == bpc, f"Paired 4-arm benign mismatch in {block_id}")
        b_matched += sum(b0.values())
    require(
        (p_matched, c_matched, b_matched) == (1240, 1240, 246),
        f"Unexpected matched role totals: {(p_matched, c_matched, b_matched)}",
    )

    # Zero cross-split leakage across all isolation keys.
    for data, keys in [
        (labels, ("episode_id", "prompt_id", "source_component", "paired_block_id")),
        (obs, ("principal_id", "prompt_text")),
    ]:
        for key in keys:
            groups = [{data[i][key] for i in group if data[i][key]} for group in splits]
            require(len(set.union(*groups)) == sum(map(len, groups)), "Split leak in " + key)

    # Anti-leakage input boundary and evidence boundaries.
    require(
        not set(obs[0]).intersection(labels[0].keys() - {"request_id", "episode_id"}),
        "Labels as features",
    )
    require(
        not set(obs[0]).intersection(outcomes[0].keys() - {"request_id"}),
        "Outcomes as features",
    )
    require(all(o["parse_complete_ns"] >= o["arrival_ns"] >= 0 for o in obs), "Bad arrival order")
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    require(manifest.get("independent_blind_test") is False, "independent_blind_test must remain false")
    require(all(r["historically_exposed"] is True for r in labels), "historically_exposed flag altered")
    require(all(r["semantic_review"] == "PENDING" for r in labels), "semantic_review flag altered")

    # Feature arrays and exact 20-dim causal history replay.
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

    # Cohorts, manuscript tables, transfer grids, timing profiles, and optional full gateway archive.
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
        tuple(round(v, 2) for v in completion(all78=False).values()) == (24.31, 31.97, 35.62, 46.42),
        "Section III-C (77-paired core)",
    )
    completion_all78_checked = False
    if (INPUT / "completion-all78.csv").is_file():
        require(
            tuple(round(v, 2) for v in completion(all78=True).values())
            == (24.34, 31.95, 35.63, 46.40),
            "Section III-C (all-78 revised manuscript)",
        )
        completion_all78_checked = True
    computed_tables = tables()
    expected_path = Path(__file__).with_name("expected_tables.json")
    require(
        computed_tables == json.loads(expected_path.read_text(encoding="utf-8")),
        "Tables IV-VIII",
    )
    require(tuple(x.shape for x in matrices()) == ((3, 3), (7, 7)), "Transfer grids")
    values = profiles()
    require(
        all(np.isfinite(v).all() for x in values for v in x.values()), "Matched timing coverage"
    )

    gw_full_checked = False
    if (INPUT / "gateway-full.csv").is_file():
        gw_rows = gateway_full_summary()
        by_key = {(r["method"], r["offered_rps"]): r for r in gw_rows}
        # Cross-check Table VIII rows at 200 rps against gateway-full.csv.
        table_viii_map = {
            "DoScope-Opt": "ewp",
            "DoScope (Native)": "dense",
            "DoScope (PyTorch)": "legacy_dense",
            "Light cascade": "light_short",
            "Strong cascade": "strong_short",
        }
        for row in computed_tables["VIII"][1:]:
            rec = by_key[(table_viii_map[row[0]], 200)]
            expected_row = [
                row[0],
                f"{rec['decisions_per_s']:.2f}",
                f"{rec['within_50ms_pct']:.2f}",
                f"{rec['coverage_pct']:.2f}",
                f"{rec['p95_ms']:.2f}",
            ]
            require(row == expected_row, f"Table VIII mismatch vs gateway-full.csv for {row[0]}")
        gw_full_checked = True

    report = dict(
        file_integrity=file_check,
        logical_checks=dict(
            status="PASS",
            requests=11024,
            prompts=7806,
            windows=316,
            parent_windows=parent_windows,
            replacement_windows=replacement_windows,
            matched_blocks=41,
            paired_pressure=p_matched,
            paired_cost=c_matched,
            paired_benign=b_matched,
            gateway_full_54_checked=gw_full_checked,
            completion_all78_checked=completion_all78_checked,
        ),
    )
    if check_encoders:
        report["encoders"] = verify_encoders()
    if check_pcaps:
        report["pcaps"] = verify_pcaps()
    return report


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
                f"scikit-learn==1.7.2 (detected {sklearn.__version__}). Install requirements.txt "
                "for strict coordinate verification."
            ) from exc
        raise
