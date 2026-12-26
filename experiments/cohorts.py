"""Fixed cohort definitions for the main test, active holdout and transfer studies."""

import numpy as np

from doscope.data import split

from .aggregate import FAMILIES, WORKFLOWS

HEAVY = ("H_RATE", "H_BURST", "H_CONTEXT", "H_MIXED")


def holdout(labels):
    def heavy(i):
        return labels[i]["collection_condition"] in HEAVY

    train, cal = [np.array([i for i in split(k) if not heavy(i)]) for k in ("train", "calibration")]
    test = split("test")
    benign = np.array([i for i in test if heavy(i)])
    attack = np.array([i for i in test if labels[i]["request_class_id"] != 0])
    active = np.array([i for i in benign if labels[i]["phase"] == "ACTIVE"])
    if tuple(map(len, (train, cal, benign, active, attack))) != (5184, 2394, 282, 228, 1594):
        raise ValueError("Invalid heavy-workload partition")
    return train, cal, benign, active, attack


def workflow(labels, name, part):
    if name not in WORKFLOWS:
        raise ValueError(name)

    def matches(r):
        c = r["collection_condition"]
        return c not in ("D1", "D2") if name == "Single" else c == name and r["arm"] == "PC"

    return np.array([i for i in split(part) if matches(labels[i])])


def family(labels, name, part):
    if name not in FAMILIES:
        raise ValueError(name)

    def matches(r):
        y = r["request_class_id"]
        if y == 0:
            return True
        if name == "Pressure":
            return y == 1
        if name == "Prefill":
            return y == 2 and r["scenario_label"] in ("C1", "D1")
        return y == 2 and r["family"] == name

    return np.array([i for i in split(part) if matches(labels[i])])
