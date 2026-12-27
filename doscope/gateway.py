"""Self-contained live HTTP gateway -> observer/router -> null-backend benchmark (Table VIII / Fig. 9).

Matches the manuscript multi-process topology on localhost ephemeral ports without Docker or an LLM:
  1. Parent process (unpinned host cores): open-loop HTTP Client load generator + NullBackend stub.
  2. Dedicated Frontend subprocess (pinned to the 2-core detector CPU budget):
       - RawIngress (first-observed-byte Arrival reservation, Bearer auth, causal BehaviorState)
         + aiohttp Observer/Router (queue cap 128, 30 s client timeout, fail-open bypass, full drain).
       - For ewp / dense / light_short / strong_short: Frontend event loop pins to pin_cores[0]
         and dispatches inference to a persistent detector worker process pinned to pin_cores[1].
       - For no_detector / legacy_dense: Frontend pins to {pin_cores[0], pin_cores[1]};
         legacy_dense runs in-process PyTorch on a ThreadPoolExecutor(max_workers=2) serialized
         by asyncio.Semaphore(1), matching the manuscript Plain(Frontend) control.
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
from pathlib import Path
import resource
import secrets
import time
import uuid

import numpy as np

from doscope.data import DATA, ROOT, SEEDS, dataset, split
from doscope.history import BehaviorState
from doscope.metrics import apply_calibration
from doscope.preprocess import Preprocessor, chunks, tokens
from experiments.aggregate import INPUT

GATEWAY_MODES = ("no_detector", "ewp", "dense", "legacy_dense", "light_short", "strong_short")

# Worker-process globals initialized once per isolated detector process.
_WORKER_MODE: str | None = None
_WORKER_ENGINE = None
_WORKER_PREP: Preprocessor | None = None
_WORKER_CAL: dict | None = None
_WORKER_CASCADE = None


def _raise_nofile_limit(target: int = 65536) -> None:
    """Raise soft RLIMIT_NOFILE toward target (clamped to hard limit) for high-RPS tests."""
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        desired = min(target, hard) if hard != resource.RLIM_INFINITY else target
        if soft < desired:
            resource.setrlimit(resource.RLIMIT_NOFILE, (desired, hard))
    except (OSError, ValueError):
        pass


def _worker_init(
    mode: str,
    pin_core: int | None,
    specialists_dir: str | None,
    assets_dir: str | None,
    strong_weights: str | None,
):
    global _WORKER_MODE, _WORKER_ENGINE, _WORKER_PREP, _WORKER_CAL, _WORKER_CASCADE
    import torch

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.set_num_threads(1)
    if pin_core is not None and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {pin_core})

    _WORKER_MODE = mode
    plan = json.loads((INPUT / "cpu-inputs.json").read_text(encoding="utf-8"))
    _WORKER_CAL = {
        "temperature": float(plan["temperature"]),
        "attack_threshold": float(plan["attack_threshold"]),
    }

    obs, labels = dataset()
    with np.load(DATA / "features/inputs.npz", allow_pickle=False) as data:
        raw_hist = data["history"]

    if mode in ("light_short", "strong_short"):
        from doscope.cascades import SpecialistCascade

        kind = "light" if mode == "light_short" else "strong"
        _WORKER_CASCADE = SpecialistCascade(
            kind,
            specialists_dir=Path(specialists_dir) if specialists_dir else None,
            assets_dir=Path(assets_dir) if assets_dir else None,
            strong_weights=Path(strong_weights) if strong_weights else None,
        )
    elif mode in ("ewp", "dense"):
        from doscope.model import frozen
        from doscope.native import Native

        _WORKER_PREP = Preprocessor(obs, labels, split("train"), raw_hist)
        net = frozen(SEEDS[0])
        _WORKER_ENGINE = Native(net, mode)
    else:
        raise ValueError(f"Unsupported worker mode: {mode}")

    # Pre-warm worker on one representative request per task pool (matching manuscript serving.py).
    for pool in ("normal_short", "normal_context", "complex", "prefill", "decode"):
        idx = next(i for i in plan["indices"] if labels[i]["pool"] == pool)
        body = dict(
            plan["template"],
            seed=plan["seeds"][plan["indices"].index(idx)],
            messages=[dict(role="user", content=obs[idx]["prompt_text"])],
        )
        _worker_predict(json.dumps(body, ensure_ascii=False).encode(), raw_hist[idx].tolist())


def _worker_resources() -> dict:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return dict(
        pid=os.getpid(),
        cpu_user_s=usage.ru_utime,
        cpu_system_s=usage.ru_stime,
        rss_peak_kib=usage.ru_maxrss,
        affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
    )


def _worker_predict(raw: bytes, history_list: list[float]):
    entered = time.perf_counter_ns()
    body = json.loads(raw)
    history = np.asarray(history_list, dtype=np.float64)
    detail = None
    if _WORKER_MODE in ("light_short", "strong_short"):
        pred = int(_WORKER_CASCADE.predict(body, history, "short"))
        d = _WORKER_CASCADE.last_detail
        detail = dict(
            cost_score=d.get("cost_score"),
            pressure_score=d.get("pressure_score"),
            cost_threshold=d.get("cost_threshold"),
            pressure_threshold=d.get("pressure_threshold"),
            pressure_skipped=d.get("pressure_skipped"),
        )
    else:
        text = body["messages"][0]["content"]
        parts = chunks(text)
        spans = [[_WORKER_PREP.vocab.get(x, 1) for x in tokens(part)] for part in parts]
        words = np.zeros((len(spans), max(1, max(map(len, spans)))), dtype=np.int64)
        for i, ids in enumerate(spans):
            words[i, : len(ids)] = ids
        p = _WORKER_ENGINE.probability(words, _WORKER_PREP.normalize(history), _WORKER_CAL)
        pred = int(apply_calibration(p[None], _WORKER_CAL)[1][0])
    finished = time.perf_counter_ns()
    return pred, entered, finished, detail, _worker_resources()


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


def audit_trace_ids(clients: list[dict], trace: dict) -> dict:
    client_ids = {c["trace_id"] for c in clients}
    trace_ids = [r["trace_id"] for r in trace["traces"]]
    if len(set(trace_ids)) != len(trace_ids):
        raise ValueError("Duplicate trace_id recorded in gateway traces")
    if not set(trace_ids).issubset(client_ids):
        raise ValueError("Gateway recorded trace_id not issued by client")
    return dict(status="PASS", issued=len(client_ids), observed=len(trace_ids))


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
        specialists_dir: Path | None = None,
        assets_dir: Path | None = None,
        strong_weights: Path | None = None,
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
        self._shutdown_event: asyncio.Event | None = None

        worker_core = None
        if pin_cores is not None and hasattr(os, "sched_setaffinity"):
            if mode in ("ewp", "dense", "light_short", "strong_short"):
                # Match manuscript Gateway(Frontend): event loop on pin_cores[0], worker on pin_cores[1].
                os.sched_setaffinity(0, {pin_cores[0]})
                worker_core = pin_cores[1]
            else:
                # Match manuscript Plain(Frontend) (--cpuset-cpus C0,C1): shared 2-core budget.
                os.sched_setaffinity(0, {pin_cores[0], pin_cores[1]})

        if mode in ("ewp", "dense", "light_short", "strong_short"):
            self.pool = ProcessPoolExecutor(
                max_workers=1,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_worker_init,
                initargs=(
                    mode,
                    worker_core,
                    str(specialists_dir) if specialists_dir else None,
                    str(assets_dir) if assets_dir else None,
                    str(strong_weights) if strong_weights else None,
                ),
            )
        elif mode == "legacy_dense":
            import torch
            from doscope.model import frozen

            torch.set_num_threads(1)
            obs, labels = dataset()
            with np.load(DATA / "features/inputs.npz", allow_pickle=False) as data:
                raw = data["history"]
            self.legacy_prep = Preprocessor(obs, labels, split("train"), raw)
            self.legacy_net = frozen(SEEDS[0])
            plan = json.loads((INPUT / "cpu-inputs.json").read_text(encoding="utf-8"))
            self.legacy_cal = {
                "temperature": float(plan["temperature"]),
                "attack_threshold": float(plan["attack_threshold"]),
            }
            self.pool = ThreadPoolExecutor(max_workers=2)

    def sign(self, meta: str, raw: bytes) -> str:
        return hmac.new(
            self.secret, meta.encode() + b"\n" + hashlib.sha256(raw).digest(), hashlib.sha256
        ).hexdigest()

    def _legacy_predict(self, body: dict, history_list: list[float]):
        import torch

        entered = time.perf_counter_ns()
        text = "\n".join(m["content"] for m in body["messages"])
        parts = chunks(text)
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
        # Match manuscript Plain(Frontend): parse body on event loop for in-process modes.
        body = json.loads(raw) if self.mode in ("no_detector", "legacy_dense") else None
        enqueued = time.perf_counter_ns()
        self.pending += 1
        self.inspections += 1
        depth = self.pending
        no_decision = False
        prediction = None
        entered = finished = None
        branch_detail = None
        try:
            if self.mode != "no_detector":
                if depth > self.queue_cap:
                    no_decision = True
                else:
                    async with self.semaphore:
                        loop = asyncio.get_running_loop()
                        if self.mode == "legacy_dense":
                            prediction, entered, finished = await loop.run_in_executor(
                                self.pool, self._legacy_predict, body, context["history"]
                            )
                        else:
                            (
                                prediction,
                                entered,
                                finished,
                                branch_detail,
                                self.worker_info,
                            ) = await loop.run_in_executor(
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
        if branch_detail is not None:
            record["branch_detail"] = branch_detail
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
            frontend_pid=os.getpid(),
            frontend_affinity=(
                sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
            ),
            detector_worker=self.worker_info,
        )
        self.traces = []
        self.gateway.events = IngressEvents(self.credentials)
        return web.json_response(values)

    async def shutdown(self, request):
        from aiohttp import web

        if self._shutdown_event is not None:
            self._shutdown_event.set()
        return web.json_response({"stopping": True})

    async def start(self) -> tuple[int, int]:
        import aiohttp
        from aiohttp import web

        self._shutdown_event = asyncio.Event()
        if self.mode in ("ewp", "dense", "light_short", "strong_short"):
            self.worker_info = await asyncio.get_running_loop().run_in_executor(
                self.pool, _worker_resources
            )
        self.session = aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(limit=512),
            timeout=aiohttp.ClientTimeout(total=300),
        )
        app = web.Application(client_max_size=2**22)
        app.router.add_post("/v1/chat/completions", self.inspect)
        app.router.add_get("/r/status", self.status)
        app.router.add_post("/r/reset", self.reset)
        app.router.add_post("/r/shutdown", self.shutdown)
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


def _frontend_subprocess_main(
    mode: str,
    credentials: dict[str, str],
    secret: str,
    backend_url: str,
    defense: bool,
    pin_cores: tuple[int, int] | None,
    queue_cap: int,
    specialists_dir: str | None,
    assets_dir: str | None,
    strong_weights: str | None,
    root_dir: str,
    ready_queue,
) -> None:
    """Entry point for the isolated Frontend subprocess (RawIngress + Observer + detector)."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["DOSCOPE_ROOT"] = root_dir
    _raise_nofile_limit()

    async def _serve():
        server = GatewayServer(
            mode,
            credentials,
            secret,
            backend_url,
            defense=defense,
            pin_cores=pin_cores,
            queue_cap=queue_cap,
            specialists_dir=Path(specialists_dir) if specialists_dir else None,
            assets_dir=Path(assets_dir) if assets_dir else None,
            strong_weights=Path(strong_weights) if strong_weights else None,
        )
        gw_port, obs_port = await server.start()
        aff = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
        ready_queue.put(("ready", gw_port, obs_port, os.getpid(), aff))
        try:
            await server._shutdown_event.wait()
        finally:
            await server.close()

    try:
        asyncio.run(_serve())
    except BaseException as exc:
        try:
            ready_queue.put(("error", f"{type(exc).__name__}: {exc}"))
        except Exception:
            pass
        raise


async def _drain(session, observer_port: int, timeout: float = 180.0) -> dict:
    import aiohttp

    start = time.monotonic()
    quiet = None
    while time.monotonic() - start < timeout:
        async with session.get(
            f"http://127.0.0.1:{observer_port}/r/status",
            timeout=aiohttp.ClientTimeout(total=10),
        ) as r:
            val = await r.json()
        if any(val[k] for k in ("pending", "active_relays", "active_gateway", "active_inspections", "unresolved")):
            quiet = None
        else:
            if quiet is None:
                quiet = time.monotonic()
            if time.monotonic() - quiet > 0.2:
                async with session.post(
                    f"http://127.0.0.1:{observer_port}/r/reset",
                    timeout=aiohttp.ClientTimeout(total=30),
                ) as r:
                    if r.status != 200:
                        raise RuntimeError("Gateway reset refused")
                    return await r.json()
        await asyncio.sleep(0.05)
    raise RuntimeError(f"Gateway did not drain before timeout ({timeout:.1f}s)")


async def _send_one(
    session, event: dict, token: str, start: float, gateway_port: int, timeout: float = 30.0
) -> dict:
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
    plan = json.loads((INPUT / "cpu-inputs.json").read_text(encoding="utf-8"))
    obs, labels = dataset()
    events = []
    for idx, seed in zip(plan["indices"], plan["seeds"], strict=True):
        row = obs[idx]
        body = dict(
            plan["template"],
            seed=seed,
            messages=[dict(role="user", content=row["prompt_text"])],
        )
        events.append(dict(principal=row["principal_id"], pool=labels[idx]["pool"], body=body))
    return events


async def run_gateway_benchmark(
    modes: tuple[str, ...] = ("ewp", "dense"),
    *,
    rate: int = 200,
    seconds: int = 30,
    repeats: int = 3,
    defense: bool = False,
    pin_cores: tuple[int, int] | None = None,
    client_timeout: float = 30.0,
    drain_timeout: float | None = None,
    specialists_dir: Path | None = None,
    assets_dir: Path | None = None,
    strong_weights: Path | None = None,
    out_path: Path | None = None,
) -> list[dict]:
    """Run sustained open-loop gateway load test and return Table VIII style summary rows."""
    import aiohttp

    _raise_nofile_limit()
    events = _load_cohort()
    principals = sorted({e["principal"] for e in events})
    credentials = {secrets.token_hex(24): p for p in principals}
    keys = {p: k for k, p in credentials.items()}
    secret = secrets.token_hex(32)
    eff_drain_timeout = drain_timeout if drain_timeout is not None else max(180.0, float(seconds) * 6.0)

    # Keep parent process (Client + NullBackend) off the 2-core Frontend/Detector budget when possible,
    # matching the manuscript topology where the load generator + NullBackend run outside --cpuset-cpus.
    orig_affinity = None
    parent_affinity = None
    if pin_cores is not None and hasattr(os, "sched_getaffinity"):
        orig_affinity = os.sched_getaffinity(0)
        host_cores = orig_affinity - set(pin_cores)
        if host_cores:
            os.sched_setaffinity(0, host_cores)
        parent_affinity = sorted(os.sched_getaffinity(0))

    # Pick one representative warmup request per task pool (5 pools total).
    warm_pool_events = [
        next(e for e in events if e["pool"] == pool)
        for pool in ("normal_short", "normal_context", "complex", "prefill", "decode")
    ]

    backend = NullBackend()
    backend_port = await backend.start(port=0)
    backend_url = f"http://127.0.0.1:{backend_port}/v1/chat/completions"
    mp_ctx = multiprocessing.get_context("spawn")

    async def reset_backend(session):
        async with session.post(f"http://127.0.0.1:{backend_port}/null/reset") as r:
            if r.status != 200:
                raise RuntimeError("NullBackend reset failed")
            return (await r.json())["records"]

    per_mode: dict[str, list[dict]] = {m: [] for m in modes}
    run_order_log: list[dict] = []
    try:
        connector = aiohttp.TCPConnector(limit=1024)
        async with aiohttp.ClientSession(
            connector=connector, timeout=aiohttp.ClientTimeout(total=300)
        ) as session:
            for rep in range(repeats):
                order = [str(m) for m in np.random.default_rng(2026103108 + rep).permutation(list(modes))]
                run_order_log.append(dict(repeat=rep, order=order))
                for mode in order:
                    ready_q = mp_ctx.Queue()
                    proc = mp_ctx.Process(
                        target=_frontend_subprocess_main,
                        args=(
                            mode,
                            credentials,
                            secret,
                            backend_url,
                            defense,
                            pin_cores,
                            128,
                            str(specialists_dir) if specialists_dir else None,
                            str(assets_dir) if assets_dir else None,
                            str(strong_weights) if strong_weights else None,
                            str(ROOT),
                            ready_q,
                        ),
                    )
                    proc.start()
                    obs_port = None
                    try:
                        msg = await asyncio.to_thread(ready_q.get, True, 180.0)
                        if msg[0] != "ready":
                            raise RuntimeError(f"Frontend failed to start for mode={mode}: {msg[1]}")
                        _, gw_port, obs_port, _fe_pid, _fe_aff = msg

                        await _drain(session, obs_port, timeout=eff_drain_timeout)
                        await reset_backend(session)

                        # Warmup 5 representative requests (one per task pool) and reset state cleanly.
                        warm = [dict(e, offset_s=i * 0.05) for i, e in enumerate(warm_pool_events)]
                        t_warm = time.monotonic()
                        await asyncio.gather(
                            *(
                                _send_one(session, e, keys[e["principal"]], t_warm, gw_port, timeout=client_timeout)
                                for e in warm
                            )
                        )
                        await _drain(session, obs_port, timeout=eff_drain_timeout)
                        await reset_backend(session)

                        total_issued = rate * seconds
                        offered = [
                            dict(events[i % len(events)], offset_s=i / rate)
                            for i in range(total_issued)
                        ]
                        start_ns = time.perf_counter_ns()
                        start_mono = time.monotonic()
                        clients = await asyncio.gather(
                            *(
                                _send_one(
                                    session, e, keys[e["principal"]], start_mono, gw_port, timeout=client_timeout
                                )
                                for e in offered
                            )
                        )
                        trace = await _drain(session, obs_port, timeout=eff_drain_timeout)
                        elapsed_s = time.monotonic() - start_mono
                        accepted = await reset_backend(session)

                        causal = causal_audit(trace)
                        backend_audit = audit_backend(trace, accepted)
                        id_audit = audit_trace_ids(clients, trace)

                        traces = trace["traces"]
                        inspected = [r for r in traces if r["start_ns"] is not None]
                        in_window = sum(
                            start_ns <= r["decision_ns"] < start_ns + round(seconds * 1e9)
                            for r in inspected
                        )
                        all_lat_ms = [(r["decision_ns"] - r["arrival_ns"]) * 1e-6 for r in traces]
                        insp_lat_ms = [(r["decision_ns"] - r["arrival_ns"]) * 1e-6 for r in inspected]
                        queue_ms = [(r["start_ns"] - r["enqueue_ns"]) * 1e-6 for r in inspected]
                        compute_ms = [(r["finish_ns"] - r["start_ns"]) * 1e-6 for r in inspected]
                        timely = sum(ms <= 50.0 for ms in insp_lat_ms)
                        no_decisions = sum(bool(r["no_decision"]) for r in traces)
                        rejected_cnt = sum(bool(r["rejected"]) for r in traces)
                        forwarded_cnt = sum(bool(r["forwarded"]) for r in traces)

                        # Keep up to 10 sample cascade branch details for offline audit spot checks.
                        branch_samples = [
                            dict(
                                request_id=r["request_id"],
                                prediction=r["prediction"],
                                **r["branch_detail"],
                            )
                            for r in inspected
                            if "branch_detail" in r
                        ][:10]

                        per_mode[mode].append(
                            dict(
                                repeat=rep,
                                issued=total_issued,
                                elapsed_s=elapsed_s,
                                actual_arrivals=len(traces),
                                inspected=len(inspected),
                                in_window=in_window,
                                timely_50ms=timely,
                                no_decisions=no_decisions,
                                rejected=rejected_cnt,
                                forwarded=forwarded_cnt,
                                backend_accepted=len(accepted),
                                http_200=sum(c["status"] == 200 for c in clients),
                                http_429=sum(c["status"] == 429 for c in clients),
                                other_http=sum(
                                    c["status"] is not None and c["status"] not in (200, 429) for c in clients
                                ),
                                client_timeouts=sum(bool(c["timeout"]) for c in clients),
                                client_transport_errors=sum(bool(c["error_type"]) for c in clients),
                                client_errors=sum(bool(c["error_type"] or c["timeout"]) for c in clients),
                                p95_ms=(
                                    float(np.quantile(insp_lat_ms, 0.95))
                                    if (mode != "no_detector" and insp_lat_ms)
                                    else None
                                ),
                                forwarding_p95_ms=float(np.quantile(all_lat_ms, 0.95)) if all_lat_ms else None,
                                queue_p95_ms=float(np.quantile(queue_ms, 0.95)) if queue_ms else None,
                                compute_p95_ms=float(np.quantile(compute_ms, 0.95)) if compute_ms else None,
                                causal_audit=causal,
                                backend_audit=backend_audit,
                                id_audit=id_audit,
                                frontend_pid=trace.get("frontend_pid"),
                                frontend_affinity=trace.get("frontend_affinity"),
                                detector_worker=trace.get("detector_worker"),
                                branch_samples=branch_samples,
                            )
                        )
                    finally:
                        if obs_port is not None:
                            try:
                                async with session.post(
                                    f"http://127.0.0.1:{obs_port}/r/shutdown",
                                    timeout=aiohttp.ClientTimeout(total=10),
                                ):
                                    pass
                            except Exception:
                                pass
                        await asyncio.to_thread(proc.join, 30.0)
                        if proc.is_alive():
                            proc.terminate()
                            await asyncio.to_thread(proc.join, 10.0)
                        ready_q.close()
    finally:
        await backend.close()
        if orig_affinity is not None and hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, orig_affinity)

    rows = []
    for mode in modes:
        runs = per_mode[mode]
        total_issued = sum(r["issued"] for r in runs)
        total_arrivals = sum(r["actual_arrivals"] for r in runs)
        total_accepted = sum(r["backend_accepted"] for r in runs)
        total_no_dec = sum(r["no_decisions"] for r in runs)
        total_timeouts = sum(r["client_timeouts"] for r in runs)
        total_transport = sum(r["client_transport_errors"] for r in runs)
        total_rejected = sum(r["rejected"] for r in runs)
        fwd_p95_vals = [r["forwarding_p95_ms"] for r in runs if r["forwarding_p95_ms"] is not None]
        fwd_p95 = float(np.mean(fwd_p95_vals)) if fwd_p95_vals else None

        if mode == "no_detector":
            rows.append(
                dict(
                    mode=mode,
                    issued=total_issued,
                    actual_arrivals=total_arrivals,
                    inspected=None,
                    in_window=None,
                    timely_50ms=None,
                    no_decisions=total_no_dec,
                    rejected=total_rejected,
                    backend_accepted=total_accepted,
                    decisions_per_s=None,
                    within_50ms_pct=None,
                    coverage_pct=None,
                    p95_ms=None,
                    forwarding_p95_ms=fwd_p95,
                    queue_p95_ms=None,
                    compute_p95_ms=None,
                    client_timeouts=total_timeouts,
                    client_transport_errors=total_transport,
                    client_errors=total_timeouts + total_transport,
                    per_repeat=runs,
                )
            )
        else:
            p95_vals = [r["p95_ms"] for r in runs if r["p95_ms"] is not None]
            q_vals = [r["queue_p95_ms"] for r in runs if r["queue_p95_ms"] is not None]
            c_vals = [r["compute_p95_ms"] for r in runs if r["compute_p95_ms"] is not None]
            total_insp = sum(r["inspected"] for r in runs)
            total_inw = sum(r["in_window"] for r in runs)
            total_timely = sum(r["timely_50ms"] for r in runs)
            rows.append(
                dict(
                    mode=mode,
                    issued=total_issued,
                    actual_arrivals=total_arrivals,
                    inspected=total_insp,
                    in_window=total_inw,
                    timely_50ms=total_timely,
                    no_decisions=total_no_dec,
                    rejected=total_rejected,
                    backend_accepted=total_accepted,
                    decisions_per_s=total_inw / (seconds * repeats),
                    within_50ms_pct=100.0 * total_timely / total_issued,
                    coverage_pct=100.0 * total_insp / total_issued,
                    p95_ms=float(np.mean(p95_vals)) if p95_vals else float("nan"),
                    forwarding_p95_ms=fwd_p95,
                    queue_p95_ms=float(np.mean(q_vals)) if q_vals else None,
                    compute_p95_ms=float(np.mean(c_vals)) if c_vals else None,
                    client_timeouts=total_timeouts,
                    client_transport_errors=total_transport,
                    client_errors=total_timeouts + total_transport,
                    per_repeat=runs,
                )
            )

    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(
            architecture="separate_frontend_subprocess",
            rate=rate,
            seconds=seconds,
            repeats=repeats,
            defense=defense,
            pin_cores=list(pin_cores) if pin_cores is not None else None,
            parent_affinity=parent_affinity,
            client_timeout_s=client_timeout,
            drain_timeout_s=eff_drain_timeout,
            queue_cap=128,
            run_order=run_order_log,
            summary=rows,
        )
        dest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return rows
