"""Self-contained live HTTP gateway -> observer/router -> null-backend benchmark (Table VIII / Fig. 9).

Implements the exact manuscript topology on localhost ephemeral ports without requiring
Docker or an LLM backend:
  1. RawIngress: first-observed-byte Arrival reservation, Bearer authentication
     (ignoring spoofed internal headers), causal watermark flush into BehaviorState.
  2. Observer/Router + isolated CPU detector worker process (or in-process PyTorch
     thread for legacy_dense), with queue cap 128 and complete no-decision accounting.
  3. NullBackend: independent HTTP acceptance stub auditing request IDs and body SHA256.
"""

from __future__ import annotations

import asyncio
import base64
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
import heapq
import hmac
import json
import multiprocessing
import os
import resource
import secrets
import time
import uuid

import numpy as np

from doscope.data import DATA, SEEDS, dataset, split
from doscope.history import BehaviorState
from doscope.metrics import apply_calibration
from doscope.model import frozen
from doscope.native import Native
from doscope.preprocess import Preprocessor, chunks, tokens
from experiments.aggregate import INPUT

GATEWAY_MODES = ("no_detector", "ewp", "dense", "legacy_dense", "light_short")

# Worker-process globals initialized once per isolated detector process.
_WORKER_MODE: str | None = None
_WORKER_ENGINE = None
_WORKER_PREP: Preprocessor | None = None
_WORKER_CAL: dict | None = None
_WORKER_LIGHT = None


def _build_light_cascade():
    """Fit the CPU HGB + TF-IDF specialist pair on the training split and calibrate on calibration."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
    from sklearn.linear_model import LogisticRegression
    from experiments.baselines import _weights

    obs, labels = dataset()
    fit, cal = split("train"), split("calibration")
    y = np.array([r["request_class_id"] for r in labels])
    with np.load(DATA / "features/inputs.npz", allow_pickle=False) as data:
        raw_hist = data["history"]
    w_all = _weights(labels, fit, y)
    x_hist = raw_hist.astype(float)
    w_norm = w_all / w_all.sum()
    mu = (x_hist[fit] * w_norm[:, None]).sum(0)
    var = ((x_hist[fit] - mu) ** 2 * w_norm[:, None]).sum(0)
    sd = np.sqrt(np.where(var <= 1e-12 * np.maximum(1, mu**2), 1.0, var))
    hist_scaled = np.clip((x_hist - mu) / sd, -8.0, 8.0)

    seed = SEEDS[0]
    pressure = HistGradientBoostingClassifier(
        max_iter=150,
        max_leaf_nodes=15,
        learning_rate=0.08,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=seed,
    )
    pressure.fit(hist_scaled[fit], y[fit] == 1, sample_weight=_weights(labels, fit, y, 1))

    vec = HashingVectorizer(ngram_range=(1, 3), n_features=32768, alternate_sign=False, norm=None)
    counts = vec.transform(["\n".join(chunks(o["prompt_text"])) for o in obs])
    tfidf = TfidfTransformer(sublinear_tf=True).fit(counts[fit])
    x_text = tfidf.transform(counts)
    cost = LogisticRegression(C=2.0, max_iter=1500, solver="lbfgs", random_state=seed)
    cost.fit(x_text[fit], y[fit] == 2, sample_weight=_weights(labels, fit, y, 2))

    benign_cal = y[cal] == 0
    p_cal = pressure.predict_proba(hist_scaled[cal])[:, 1]
    c_cal = cost.predict_proba(x_text[cal])[:, 1]
    p_normal = np.sort(p_cal[benign_cal])
    c_normal = np.sort(c_cal[benign_cal])
    import math

    p_thr = float(p_normal[math.ceil(0.995 * len(p_normal)) - 1])
    c_thr = float(c_normal[math.ceil(0.995 * len(c_normal)) - 1])
    return dict(
        mu=mu,
        sd=sd,
        pressure=pressure,
        vec=vec,
        tfidf=tfidf,
        cost=cost,
        p_thr=p_thr,
        c_thr=c_thr,
    )


def _worker_init(mode: str, pin_core: int | None):
    global _WORKER_MODE, _WORKER_ENGINE, _WORKER_PREP, _WORKER_CAL, _WORKER_LIGHT
    import torch

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    if pin_core is not None and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {pin_core})

    _WORKER_MODE = mode
    plan = json.loads((INPUT / "cpu-inputs.json").read_text())
    _WORKER_CAL = {
        "temperature": float(plan["temperature"]),
        "attack_threshold": float(plan["attack_threshold"]),
    }
    if mode == "light_short":
        _WORKER_LIGHT = _build_light_cascade()
        return

    obs, labels = dataset()
    with np.load(DATA / "features/inputs.npz", allow_pickle=False) as data:
        raw = data["history"]
    _WORKER_PREP = Preprocessor(obs, labels, split("train"), raw)
    net = frozen(SEEDS[0])
    if mode in ("ewp", "dense"):
        _WORKER_ENGINE = Native(net, mode)
    else:
        raise ValueError(f"Unsupported worker mode: {mode}")


def _worker_resources():
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return dict(
        pid=os.getpid(),
        cpu_user_s=usage.ru_utime,
        cpu_system_s=usage.ru_stime,
        rss_peak_kib=usage.ru_maxrss,
    )


def _worker_predict(raw: bytes, history_list: list[float]):
    entered = time.perf_counter_ns()
    body = json.loads(raw)
    text = body["messages"][0]["content"]
    history = np.asarray(history_list, dtype=np.float64)
    if _WORKER_MODE == "light_short":
        lt = _WORKER_LIGHT
        x_t = lt["tfidf"].transform(lt["vec"].transform(["\n".join(chunks(text))]))
        c_prob = float(lt["cost"].predict_proba(x_t)[0, 1])
        if c_prob > lt["c_thr"]:
            pred = 2
        else:
            h_scaled = np.clip((history - lt["mu"]) / lt["sd"], -8.0, 8.0)[None, :]
            p_prob = float(lt["pressure"].predict_proba(h_scaled)[0, 1])
            pred = 1 if p_prob > lt["p_thr"] else 0
    else:
        parts = chunks(text)
        spans = [[_WORKER_PREP.vocab.get(x, 1) for x in tokens(part)] for part in parts]
        words = np.zeros((len(spans), max(1, max(map(len, spans)))), dtype=np.int64)
        for i, ids in enumerate(spans):
            words[i, : len(ids)] = ids
        p = _WORKER_ENGINE.probability(words, _WORKER_PREP.normalize(history), _WORKER_CAL)
        pred = int(apply_calibration(p[None], _WORKER_CAL)[1][0])
    finished = time.perf_counter_ns()
    return pred, entered, finished, _worker_resources()


class IngressEvents:
    """First-observed-byte Arrival ordering with deferred trusted authentication."""

    def __init__(self, credentials: dict[str, str], service: str = "gateway"):
        self.credentials = dict(credentials)
        self.service = service
        self.history = BehaviorState()
        self.unresolved: dict[str, int] = {}
        self.requests: dict[str, dict] = {}
        self.snapshots: dict[str, np.ndarray] = {}
        self.events: list[tuple[int, int, str]] = []
        self.log: list[dict] = []

    def reserve(self, stamp: int, request_id: str | None = None) -> str:
        rid = request_id or str(uuid.uuid4())
        if rid in self.requests or rid in self.unresolved:
            raise ValueError("Duplicate request ID")
        self.unresolved[rid] = stamp
        self.log.append(dict(event="first_observed_byte", request_id=rid, stamp=stamp))
        return rid

    def authenticate(self, rid: str, headers: dict[str, str]) -> str:
        authorization = headers.get("authorization", "")
        if not authorization.startswith("Bearer ") or authorization[7:] not in self.credentials:
            self.unresolved.pop(rid, None)
            self.log.append(dict(event="authentication_rejected", request_id=rid))
            raise PermissionError("Invalid gateway credential")
        principal = self.credentials[authorization[7:]]
        stamp = self.unresolved.pop(rid)
        self.requests[rid] = dict(principal=principal, arrival_ns=stamp)
        heapq.heappush(self.events, (stamp, 0, rid))
        self.log.append(dict(event="authenticated", request_id=rid, principal=principal, arrival_ns=stamp))
        return principal

    def parsed(self, rid: str, stamp: int) -> None:
        rec = self.requests[rid]
        if stamp < rec["arrival_ns"] or "parse_ns" in rec:
            raise ValueError("Invalid or repeated Parse")
        rec["parse_ns"] = stamp
        heapq.heappush(self.events, (stamp, 1, rid))

    def flush(self, observed_through: int) -> list[tuple[str, np.ndarray]]:
        watermark = min([observed_through, *self.unresolved.values()])
        ready: list[tuple[str, np.ndarray]] = []
        while self.events and self.events[0][0] < watermark:
            stamp, kind, rid = heapq.heappop(self.events)
            rec = self.requests[rid]
            snap = self.history.process(
                request_id=rid,
                service=self.service,
                principal=rec["principal"],
                stamp=stamp,
                kind="arrival" if kind == 0 else "parse",
            )
            self.log.append(
                dict(
                    event="arrival_commit" if kind == 0 else "parse_commit",
                    request_id=rid,
                    stamp=stamp,
                    principal=rec["principal"],
                )
            )
            if kind == 0:
                self.snapshots[rid] = snap
            else:
                ready.append((rid, self.snapshots[rid]))
        return ready


class RawIngress:
    """HTTP/1.1 first-byte gateway, one request per connection."""

    def __init__(self, credentials: dict[str, str], handler, service: str = "gateway"):
        self.service = service
        self.events = IngressEvents(credentials, service=service)
        self.handler = handler
        self.waiters: dict[str, asyncio.Future] = {}
        self.server = None
        self.active = 0

    def advance(self) -> None:
        for rid, snap in self.events.flush(time.perf_counter_ns()):
            waiter = self.waiters.get(rid)
            if waiter is not None and not waiter.done():
                waiter.set_result(snap)

    async def start(self, host: str = "127.0.0.1", port: int = 0) -> int:
        self.server = await asyncio.start_server(self.connection, host, port, limit=1024 * 1024)
        return self.server.sockets[0].getsockname()[1]

    async def close(self) -> None:
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()

    async def connection(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.active += 1
        rid = None
        status, payload = 500, b'{"error":"incomplete"}'
        streaming_entered = False
        try:
            first = await asyncio.wait_for(reader.readexactly(1), 30)
            observed = time.perf_counter_ns()
            rid = self.events.reserve(observed)
            header = first + await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 30)
            lines = header.decode("latin1").split("\r\n")
            if lines[0] != "POST /v1/chat/completions HTTP/1.1":
                raise ValueError("Unsupported request line")
            headers: dict[str, str] = {}
            for line in lines[1:]:
                if line:
                    k, v = line.split(":", 1)
                    k = k.strip().lower()
                    if k in headers:
                        raise ValueError("Duplicate header")
                    headers[k] = v.strip()
            principal = self.events.authenticate(rid, headers)
            self.events.requests[rid]["trace_id"] = headers.get("x-doscope-trace-id")
            self.advance()
            if "transfer-encoding" in headers:
                raise ValueError("Chunked request unsupported")
            length = int(headers["content-length"])
            if length < 1 or length > 2**22:
                raise ValueError("Body length outside configured bound")
            raw = await asyncio.wait_for(reader.readexactly(length), 60)
            parsed = time.perf_counter_ns()
            body = json.loads(raw)
            self.waiters[rid] = asyncio.get_running_loop().create_future()
            self.events.parsed(rid, parsed)
            self.advance()
            snap = await asyncio.wait_for(self.waiters[rid], 60)
            streaming_entered = True
            await self.handler(rid, principal, observed, parsed, raw, body, snap, writer)
        except PermissionError:
            status, payload = 401, b'{"error":"unauthorized"}'
        except (ValueError, KeyError, UnicodeError):
            status, payload = 400, b'{"error":"invalid_request"}'
        except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, asyncio.TimeoutError):
            status, payload = 408, b'{"error":"incomplete_or_timeout"}'
        finally:
            if rid is not None:
                self.events.unresolved.pop(rid, None)
                self.advance()
                self.waiters.pop(rid, None)
            if not writer.is_closing():
                if not streaming_entered:
                    writer.write(
                        f"HTTP/1.1 {status} Result\r\nContent-Type: application/json\r\n"
                        f"Content-Length: {len(payload)}\r\nConnection: close\r\n\r\n".encode()
                        + payload
                    )
                try:
                    await writer.drain()
                except (ConnectionError, BrokenPipeError):
                    pass
                writer.close()
                try:
                    await writer.wait_closed()
                except (ConnectionError, BrokenPipeError):
                    pass
            self.active -= 1


class NullBackend:
    """Separate HTTP acceptance stub; performs no LLM inference."""

    def __init__(self):
        self.records: list[dict] = []
        self.active = 0
        self.runner = None

    async def accept(self, request):
        from aiohttp import web

        self.active += 1
        try:
            raw = await request.read()
            self.records.append(
                dict(
                    request_id=request.headers.get("X-Request-ID"),
                    body_sha256=hashlib.sha256(raw).hexdigest(),
                    received_ns=time.perf_counter_ns(),
                )
            )
            return web.json_response({"accepted": True, "backend": "null"})
        finally:
            self.active -= 1

    async def reset(self, request):
        from aiohttp import web

        if self.active:
            return web.json_response({"error": "active_requests"}, status=409)
        rows = self.records
        self.records = []
        return web.json_response({"records": rows, "model_requests": 0, "generated_tokens": 0})

    async def start(self, host: str = "127.0.0.1", port: int = 0) -> int:
        from aiohttp import web

        app = web.Application(client_max_size=2**22)
        app.router.add_post("/v1/chat/completions", self.accept)
        app.router.add_post("/null/reset", self.reset)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, host, port)
        await site.start()
        return site._server.sockets[0].getsockname()[1]

    async def close(self) -> None:
        if self.runner is not None:
            await self.runner.cleanup()


def audit_backend(trace: dict, records: list[dict]) -> dict:
    actual = {}
    for row in records:
        if row["request_id"] in actual:
            raise ValueError("Duplicate null-backend admission")
        actual[row["request_id"]] = row
    expected = {r["request_id"]: r for r in trace["traces"] if r["forwarded"]}
    if set(expected) != set(actual):
        raise ValueError("Forwarded/null-backend request IDs differ")
    for rid, row in expected.items():
        if row["request_sha256"] != actual[rid]["body_sha256"]:
            raise ValueError("Null-backend body binding differs")
    return dict(status="PASS", accepted=len(actual), forwarded=len(expected))


def causal_audit(trace: dict, service: str = "gateway") -> dict:
    state = BehaviorState()
    expected = {}
    rows = {r["request_id"]: r for r in trace["traces"]}
    events = []
    for e in trace["ingress_events"]:
        if e["event"] in ("arrival_commit", "parse_commit"):
            events.append(
                (e["stamp"], 0 if e["event"] == "arrival_commit" else 1, e["request_id"], e["principal"])
            )
    for stamp, kind, rid, principal in sorted(events):
        snap = state.process(
            request_id=rid,
            principal=principal,
            service=service,
            stamp=stamp,
            kind="parse" if kind else "arrival",
        )
        if not kind:
            expected[rid] = snap
    for rid, row in rows.items():
        np.testing.assert_array_equal(expected[rid], row["history"])
    return dict(status="PASS", requests=len(rows))


class GatewayServer:
    """Gateway + observer/router serving one detector mode against a backend URL."""

    def __init__(
        self,
        mode: str,
        credentials: dict[str, str],
        secret: str,
        backend_url: str,
        *,
        defense: bool = False,
        pin_cores: tuple[int, int] | None = None,
        queue_cap: int = 128,
    ):
        if mode not in GATEWAY_MODES:
            raise ValueError(f"Unknown mode {mode!r}; expected one of {GATEWAY_MODES}")
        self.mode = mode
        self.credentials = credentials
        self.secret = secret.encode()
        self.backend_url = backend_url
        self.defense = defense
        self.queue_cap = queue_cap
        self.gateway = RawIngress(credentials, self.gateway_stream)
        self.pending = 0
        self.inspections = 0
        self.backend_active = 0
        self.semaphore = asyncio.Semaphore(1)
        self.traces: list[dict] = []
        self.session = None
        self.runner = None
        self.gateway_port = 0
        self.observer_port = 0
        self.worker_info = None
        self.pool = None
        self.legacy_net = None
        self.legacy_prep = None
        self.legacy_cal = None

        if pin_cores is not None and hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, {pin_cores[0]})
        worker_core = pin_cores[1] if pin_cores is not None else None

        if mode in ("ewp", "dense", "light_short"):
            self.pool = ProcessPoolExecutor(
                max_workers=1,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_worker_init,
                initargs=(mode, worker_core),
            )
        elif mode == "legacy_dense":
            import torch

            torch.set_num_threads(1)
            obs, labels = dataset()
            with np.load(DATA / "features/inputs.npz", allow_pickle=False) as data:
                raw = data["history"]
            self.legacy_prep = Preprocessor(obs, labels, split("train"), raw)
            self.legacy_net = frozen(SEEDS[0])
            plan = json.loads((INPUT / "cpu-inputs.json").read_text())
            self.legacy_cal = {
                "temperature": float(plan["temperature"]),
                "attack_threshold": float(plan["attack_threshold"]),
            }
            self.pool = ThreadPoolExecutor(max_workers=1)

    def sign(self, meta: str, raw: bytes) -> str:
        return hmac.new(
            self.secret, meta.encode() + b"\n" + hashlib.sha256(raw).digest(), hashlib.sha256
        ).hexdigest()

    def _legacy_predict(self, raw: bytes, history_list: list[float]):
        import torch

        entered = time.perf_counter_ns()
        body = json.loads(raw)
        parts = chunks(body["messages"][0]["content"])
        spans = [[self.legacy_prep.vocab.get(x, 1) for x in tokens(part)] for part in parts]
        words = np.zeros((1, len(spans), max(1, max(map(len, spans)))), dtype=np.int64)
        for i, ids in enumerate(spans):
            words[0, i, : len(ids)] = ids
        h = self.legacy_prep.normalize(np.asarray(history_list, dtype=np.float64))[None, :]
        with torch.inference_mode():
            p = (
                self.legacy_net(torch.as_tensor(words, dtype=torch.long), torch.as_tensor(h))
                .softmax(1)
                .numpy()
            )
        pred = int(apply_calibration(p, self.legacy_cal)[1][0])
        return pred, entered, time.perf_counter_ns()

    async def gateway_stream(self, rid, principal, arrival, parsed, raw, body, snapshot, writer):
        import aiohttp

        trace_id = self.gateway.events.requests[rid].get("trace_id")
        meta = base64.b64encode(
            json.dumps(
                dict(
                    request_id=rid,
                    principal=principal,
                    arrival_ns=arrival,
                    parse_ns=parsed,
                    history=snapshot.tolist(),
                    trace_id=trace_id,
                ),
                separators=(",", ":"),
            ).encode()
        ).decode()
        headers = {
            "X-DoScope-Metadata": meta,
            "X-DoScope-Signature": self.sign(meta, raw),
            "Content-Type": "application/json",
            "X-Request-ID": rid,
        }
        sent = False
        try:
            async with self.session.post(
                f"http://127.0.0.1:{self.observer_port}/v1/chat/completions",
                data=raw,
                headers=headers,
            ) as response:
                ctype = response.headers.get("Content-Type", "application/json")
                writer.write(
                    f"HTTP/1.1 {response.status} Result\r\nContent-Type: {ctype}\r\n"
                    f"X-DoScope-Request-ID: {rid}\r\nTransfer-Encoding: chunked\r\n"
                    f"Connection: close\r\n\r\n".encode()
                )
                sent = True
                await writer.drain()
                async for part in response.content.iter_any():
                    if part:
                        writer.write(f"{len(part):x}\r\n".encode() + part + b"\r\n")
                        await writer.drain()
                writer.write(b"0\r\n\r\n")
                await writer.drain()
        except (aiohttp.ClientError, asyncio.TimeoutError, ConnectionError):
            if not sent:
                payload = b'{"error":"gateway_upstream_error"}'
                writer.write(
                    f"HTTP/1.1 502 Error\r\nContent-Length: {len(payload)}\r\n"
                    f"Connection: close\r\n\r\n".encode()
                    + payload
                )

    async def inspect(self, request):
        import aiohttp
        from aiohttp import web

        raw = await request.read()
        meta = request.headers.get("X-DoScope-Metadata", "")
        sig = request.headers.get("X-DoScope-Signature", "")
        if not hmac.compare_digest(sig, self.sign(meta, raw)):
            return web.json_response({"error": "untrusted_internal_identity"}, status=403)
        context = json.loads(base64.b64decode(meta))
        enqueued = time.perf_counter_ns()
        self.pending += 1
        self.inspections += 1
        depth = self.pending
        no_decision = False
        prediction = None
        entered = finished = None
        try:
            if self.mode != "no_detector":
                if depth > self.queue_cap:
                    no_decision = True
                else:
                    async with self.semaphore:
                        loop = asyncio.get_running_loop()
                        if self.mode == "legacy_dense":
                            prediction, entered, finished = await loop.run_in_executor(
                                self.pool, self._legacy_predict, raw, context["history"]
                            )
                        else:
                            prediction, entered, finished, self.worker_info = await loop.run_in_executor(
                                self.pool, _worker_predict, raw, context["history"]
                            )
        finally:
            self.pending -= 1
            self.inspections -= 1
        decision = time.perf_counter_ns()
        rejected = bool(self.defense and prediction is not None and prediction != 0)
        record = dict(
            request_id=context["request_id"],
            trace_id=context["trace_id"],
            principal=context["principal"],
            arrival_ns=context["arrival_ns"],
            parse_ns=context["parse_ns"],
            enqueue_ns=enqueued,
            start_ns=entered,
            finish_ns=finished,
            decision_ns=decision,
            prediction=prediction,
            no_decision=no_decision,
            queue_depth=depth,
            history=context["history"],
            request_sha256=hashlib.sha256(raw).hexdigest(),
            rejected=rejected,
            forwarded=not rejected,
        )
        self.traces.append(record)
        if rejected:
            return web.json_response({"error": "blocked_by_detector"}, status=429)
        self.backend_active += 1
        try:
            async with self.session.post(
                self.backend_url,
                data=raw,
                headers={"Content-Type": "application/json", "X-Request-ID": context["request_id"]},
            ) as response:
                record["backend_http_status"] = response.status
                res = web.StreamResponse(
                    status=response.status,
                    headers={"Content-Type": response.headers.get("Content-Type", "application/json")},
                )
                await res.prepare(request)
                async for part in response.content.iter_any():
                    if part:
                        await res.write(part)
                await res.write_eof()
                return res
        except (aiohttp.ClientError, asyncio.TimeoutError, ConnectionError) as exc:
            record["backend_error"] = type(exc).__name__
            return web.json_response({"error": "backend_transport_error"}, status=502)
        finally:
            self.backend_active -= 1

    async def status(self, request):
        from aiohttp import web

        return web.json_response(
            dict(
                pending=self.pending,
                active_relays=self.backend_active,
                active_gateway=self.gateway.active,
                active_inspections=self.inspections,
                unresolved=len(self.gateway.events.unresolved),
            )
        )

    async def reset(self, request):
        from aiohttp import web

        if (
            self.pending
            or self.backend_active
            or self.gateway.active
            or self.inspections
            or self.gateway.events.unresolved
        ):
            return web.json_response({"error": "active_work_remaining"}, status=409)
        values = dict(
            traces=self.traces,
            ingress_events=self.gateway.events.log,
            method=self.mode,
            detector_worker=self.worker_info,
        )
        self.traces = []
        self.gateway.events = IngressEvents(self.credentials)
        return web.json_response(values)

    async def start(self) -> tuple[int, int]:
        import aiohttp
        from aiohttp import web

        if self.mode in ("ewp", "dense", "light_short"):
            self.worker_info = await asyncio.get_running_loop().run_in_executor(
                self.pool, _worker_resources
            )
        self.session = aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(limit=512),
            timeout=aiohttp.ClientTimeout(total=120),
        )
        app = web.Application(client_max_size=2**22)
        app.router.add_post("/v1/chat/completions", self.inspect)
        app.router.add_get("/r/status", self.status)
        app.router.add_post("/r/reset", self.reset)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        self.observer_port = site._server.sockets[0].getsockname()[1]
        self.gateway_port = await self.gateway.start(port=0)
        return self.gateway_port, self.observer_port

    async def close(self) -> None:
        await self.gateway.close()
        if self.runner is not None:
            await self.runner.cleanup()
        if self.session is not None:
            await self.session.close()
        if self.pool is not None:
            self.pool.shutdown(wait=True)


async def _drain(session, observer_port: int, timeout: float = 60.0) -> dict:
    import aiohttp

    start = time.monotonic()
    quiet = None
    while time.monotonic() - start < timeout:
        async with session.get(
            f"http://127.0.0.1:{observer_port}/r/status",
            timeout=aiohttp.ClientTimeout(total=5),
        ) as r:
            val = await r.json()
        if any(val[k] for k in ("pending", "active_relays", "active_gateway", "active_inspections", "unresolved")):
            quiet = None
        else:
            if quiet is None:
                quiet = time.monotonic()
            if time.monotonic() - quiet > 0.15:
                async with session.post(
                    f"http://127.0.0.1:{observer_port}/r/reset",
                    timeout=aiohttp.ClientTimeout(total=15),
                ) as r:
                    if r.status != 200:
                        raise RuntimeError("Gateway reset refused")
                    return await r.json()
        await asyncio.sleep(0.03)
    raise RuntimeError("Gateway did not drain before timeout")


async def _send_one(session, event: dict, token: str, start: float, gateway_port: int, timeout: float = 30.0) -> dict:
    import aiohttp

    await asyncio.sleep(max(0.0, start + event["offset_s"] - time.monotonic()))
    trace_id = str(uuid.uuid4())
    t0 = time.perf_counter()
    res = dict(trace_id=trace_id, status=None, timeout=False, error_type=None, accepted=False)
    try:
        async with session.post(
            f"http://127.0.0.1:{gateway_port}/v1/chat/completions",
            json=event["body"],
            headers={
                "Authorization": "Bearer " + token,
                "X-DoScope-Trace-ID": trace_id,
                "X-Spoofed-Principal": "ignored-client-header",
            },
            timeout=aiohttp.ClientTimeout(total=timeout),
        ) as resp:
            res["status"] = resp.status
            text = await resp.text()
            if resp.status == 200:
                res["accepted"] = json.loads(text) == {"accepted": True, "backend": "null"}
    except asyncio.TimeoutError:
        res["timeout"] = True
    except (aiohttp.ClientError, ConnectionError, ValueError) as exc:
        res["error_type"] = type(exc).__name__
    res["e2e_ms"] = (time.perf_counter() - t0) * 1000.0
    return res


def _load_cohort() -> list[dict]:
    plan = json.loads((INPUT / "cpu-inputs.json").read_text())
    obs, _ = dataset()
    events = []
    for idx, seed in zip(plan["indices"], plan["seeds"], strict=True):
        row = obs[idx]
        body = dict(
            plan["template"],
            seed=seed,
            messages=[dict(role="user", content=row["prompt_text"])],
        )
        events.append(dict(principal=row["principal_id"], body=body))
    return events


async def run_gateway_benchmark(
    modes: tuple[str, ...] = ("ewp", "dense"),
    *,
    rate: int = 200,
    seconds: int = 30,
    repeats: int = 3,
    defense: bool = False,
    pin_cores: tuple[int, int] | None = None,
) -> list[dict]:
    """Run sustained open-loop gateway load test and return Table VIII style summary rows."""
    import aiohttp

    events = _load_cohort()
    principals = sorted({e["principal"] for e in events})
    credentials = {secrets.token_hex(24): p for p in principals}
    keys = {p: k for k, p in credentials.items()}
    secret = secrets.token_hex(32)

    backend = NullBackend()
    backend_port = await backend.start(port=0)
    backend_url = f"http://127.0.0.1:{backend_port}/v1/chat/completions"

    async def reset_backend(session):
        async with session.post(f"http://127.0.0.1:{backend_port}/null/reset") as r:
            if r.status != 200:
                raise RuntimeError("NullBackend reset failed")
            return (await r.json())["records"]

    per_mode: dict[str, list[dict]] = {m: [] for m in modes}
    try:
        connector = aiohttp.TCPConnector(limit=1024)
        async with aiohttp.ClientSession(
            connector=connector, timeout=aiohttp.ClientTimeout(total=60)
        ) as session:
            for rep in range(repeats):
                order = np.random.default_rng(2026103108 + rep).permutation(list(modes))
                for mode in map(str, order):
                    server = GatewayServer(
                        mode,
                        credentials,
                        secret,
                        backend_url,
                        defense=defense,
                        pin_cores=pin_cores,
                    )
                    gw_port, obs_port = await server.start()
                    try:
                        await _drain(session, obs_port)
                        await reset_backend(session)
                        # Warmup 8 requests so worker JIT/caches settle.
                        warm = [dict(e, offset_s=i * 0.02) for i, e in enumerate(events[:8])]
                        t_warm = time.monotonic()
                        await asyncio.gather(
                            *(_send_one(session, e, keys[e["principal"]], t_warm, gw_port) for e in warm)
                        )
                        await _drain(session, obs_port)
                        await reset_backend(session)

                        total_issued = rate * seconds
                        offered = [
                            dict(events[i % len(events)], offset_s=i / rate)
                            for i in range(total_issued)
                        ]
                        start_ns = time.perf_counter_ns()
                        start_mono = time.monotonic()
                        clients = await asyncio.gather(
                            *(_send_one(session, e, keys[e["principal"]], start_mono, gw_port) for e in offered)
                        )
                        trace = await _drain(session, obs_port)
                        accepted = await reset_backend(session)

                        causal_audit(trace)
                        audit_backend(trace, accepted)

                        traces = trace["traces"]
                        inspected = [r for r in traces if r["start_ns"] is not None]
                        in_window = sum(
                            start_ns <= r["decision_ns"] < start_ns + round(seconds * 1e9)
                            for r in inspected
                        )
                        latencies_ms = [(r["decision_ns"] - r["arrival_ns"]) * 1e-6 for r in inspected]
                        timely = sum(ms <= 50.0 for ms in latencies_ms)
                        per_mode[mode].append(
                            dict(
                                issued=total_issued,
                                inspected=len(inspected),
                                in_window=in_window,
                                timely=timely,
                                p95_ms=float(np.quantile(latencies_ms, 0.95)) if latencies_ms else float("nan"),
                                client_errors=sum(bool(c["error_type"] or c["timeout"]) for c in clients),
                            )
                        )
                    finally:
                        await server.close()
    finally:
        await backend.close()

    rows = []
    for mode in modes:
        runs = per_mode[mode]
        total_issued = sum(r["issued"] for r in runs)
        decisions_s = sum(r["in_window"] for r in runs) / (seconds * repeats)
        within_50 = 100.0 * sum(r["timely"] for r in runs) / total_issued
        coverage = 100.0 * sum(r["inspected"] for r in runs) / total_issued
        p95 = float(np.mean([r["p95_ms"] for r in runs])) if runs else float("nan")
        rows.append(
            dict(
                mode=mode,
                decisions_per_s=decisions_s,
                within_50ms_pct=within_50,
                coverage_pct=coverage,
                p95_ms=p95,
                client_errors=sum(r["client_errors"] for r in runs),
            )
        )
    return rows
