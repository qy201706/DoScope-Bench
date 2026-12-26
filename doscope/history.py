"""Twenty pre-Arrival statistics, with no unused neural event-sequence work."""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field

import numpy as np

BASE_NAMES = [
    "service_arrival_1s",
    "service_arrival_5s",
    "service_parse_1s",
    "service_parse_5s",
    "principal_arrival_1s",
    "principal_arrival_5s",
    "principal_parse_1s",
    "principal_parse_5s",
]
EXTRA_NAMES = [
    "local_iat",
    "service_iat",
    "local_share_1s",
    "local_share_5s",
    "active_principals",
    "valid_history",
    "principal_cold",
    "principal_age",
    "past_mean_iat",
    "past_iat_cv",
    "principal_fast_slow",
    "service_fast_slow",
]


@dataclass
class CounterState:
    stamp: int
    counts: np.ndarray = field(default_factory=lambda: np.zeros((2, 2), dtype=float))
    last_arrival: int | None = None
    first_arrival: int | None = None
    times: deque = field(default_factory=lambda: deque(maxlen=16))

    def decay(self, stamp):
        if stamp < self.stamp:
            raise ValueError("Historical backfill forbidden")
        self.counts *= np.exp(-(stamp - self.stamp) * 1e-9 / np.array([1.0, 5.0]))[None, :]
        self.stamp = stamp


class BehaviorState:
    def __init__(self, capacity=4096, ttl_s=300.0):
        if capacity < 1 or ttl_s <= 0:
            raise ValueError("Invalid state retention")
        self.capacity, self.ttl_ns = capacity, round(ttl_s * 1e9)
        self.services, self.principals = {}, OrderedDict()
        self.last_order = None
        self.expirations = self.evictions = 0

    def process(self, *, request_id, service, principal, stamp, kind):
        if kind not in ("arrival", "parse") or type(stamp) is not int or stamp < 0:
            raise ValueError("Invalid observable event")
        order = stamp, 0 if kind == "arrival" else 1, request_id
        if self.last_order is not None and order < self.last_order:
            raise ValueError("Late event or inconsistent tie order")
        self.last_order = order
        while self.principals and stamp - next(iter(self.principals.values())).stamp > self.ttl_ns:
            self.principals.popitem(last=False)
            self.expirations += 1
        key = service, principal
        if key not in self.principals:
            if len(self.principals) >= self.capacity:
                self.principals.popitem(last=False)
                self.evictions += 1
            self.principals[key] = CounterState(stamp)
        if service not in self.services:
            if len(self.services) >= 16:
                raise ValueError("Service capacity exceeded")
            self.services[service] = CounterState(stamp)
        local, global_ = self.principals[key], self.services[service]
        local.decay(stamp)
        global_.decay(stamp)
        self.principals.move_to_end(key)
        if kind == "parse":
            for s in (local, global_):
                s.counts[1] += 1.0
            return None
        cold = local.last_arrival is None
        liat = 0.0 if cold else (stamp - local.last_arrival) * 1e-9
        giat = 0.0 if global_.last_arrival is None else (stamp - global_.last_arrival) * 1e-9
        active = sum(
            s == service and v.last_arrival is not None for (s, _), v in self.principals.items()
        )
        ordinary = np.log1p(
            np.r_[global_.counts[0], global_.counts[1], local.counts[0], local.counts[1]]
        )
        intervals = np.diff(np.array(local.times, dtype=np.int64)).astype(float) * 1e-9
        mean = float(intervals.mean()) if len(intervals) else 0.0
        cv = min(10.0, float(intervals.std()) / max(mean, 1e-9)) if len(intervals) else 0.0
        share = local.counts[0] / np.maximum(global_.counts[0], 1e-12)
        extra = np.array(
            [
                np.log1p(liat),
                np.log1p(giat),
                *share,
                np.log1p(active),
                np.log1p(len(local.times)),
                float(cold),
                0.0 if cold else np.log1p((stamp - local.first_arrival) * 1e-9),
                np.log1p(mean),
                cv,
                local.counts[0, 0] / max(local.counts[0, 1], 1e-12),
                global_.counts[0, 0] / max(global_.counts[0, 1], 1e-12),
            ]
        )
        result = np.r_[ordinary, extra]
        local.times.append(stamp)
        for s in (local, global_):
            s.counts[0] += 1.0
            s.last_arrival = stamp
            if s.first_arrival is None:
                s.first_arrival = stamp
        return result


def replay(observations):
    episodes = {}
    for i, r in enumerate(observations):
        episodes.setdefault(r["episode_id"], []).append(i)
    values = np.zeros((len(observations), 20))
    diagnostics = []
    for episode, ids in sorted(episodes.items()):
        state = BehaviorState()
        events = [
            (observations[i][field], kind, observations[i]["request_id"], i)
            for i in ids
            for field, kind in [("arrival_ns", 0), ("parse_complete_ns", 1)]
        ]
        for stamp, kind, rid, i in sorted(events):
            r = observations[i]
            snap = state.process(
                request_id=rid,
                service=r["service_id"],
                principal=r["principal_id"],
                stamp=stamp,
                kind="parse" if kind else "arrival",
            )
            if not kind:
                values[i] = snap
        diagnostics.append(
            dict(
                episode_id=episode,
                principal_evictions=state.evictions,
                principal_expirations=state.expirations,
            )
        )
    return values, diagnostics
