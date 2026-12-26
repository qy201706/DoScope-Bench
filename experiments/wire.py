"""Causal PCAP-to-feature extraction reference matching data/features/inputs.npz.

Reconstructs ingress HTTP/1.1 requests strictly up to each request's last captured body
packet (zero future or response packets), then computes:
  - Exosphere: last 500 ingress packets (IAT / length normalized, 1000-dim float32)
  - LUCID: first 10 connection packets x 11 transport fields (float32)
  - TrafficFormer byte view: first 10 connection packets x 64 identity-masked bytes (uint8)
  - Optional NFStreamer: 19 src2dst IP-layer flow features over per-request prefix PCAPs
  - Optional TrafficFormer tokens/segments (requires TrafficFormer repo under DOSCOPE_ASSETS)
"""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import io
import ipaddress
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pyarrow.parquet as pq

from doscope.data import DATA, ROOT, dataset

NF_FIELDS = (
    "src2dst_duration_ms",
    "src2dst_packets",
    "src2dst_bytes",
    "src2dst_min_ps",
    "src2dst_mean_ps",
    "src2dst_stddev_ps",
    "src2dst_max_ps",
    "src2dst_min_piat_ms",
    "src2dst_mean_piat_ms",
    "src2dst_stddev_piat_ms",
    "src2dst_max_piat_ms",
    "src2dst_syn_packets",
    "src2dst_ack_packets",
    "src2dst_psh_packets",
    "src2dst_fin_packets",
    "src2dst_rst_packets",
    "src2dst_urg_packets",
    "src2dst_ece_packets",
    "src2dst_cwr_packets",
)


def _read_pcap_bytes(path: Path) -> bytes:
    if path.suffix == ".zst":
        try:
            import zstandard

            with path.open("rb") as fh:
                return zstandard.ZstdDecompressor().stream_reader(fh).read()
        except ImportError:
            zstd_bin = shutil.which("zstd")
            if zstd_bin is None:
                raise RuntimeError(
                    "Reading .pcap.zst requires either the 'zstandard' Python package or the 'zstd' CLI."
                )
            return subprocess.check_output([zstd_bin, "-dc", str(path)])
    return path.read_bytes()


def _decode_frame(frame: bytes, link: int):
    import dpkt

    if link == 1:
        return dpkt.ethernet.Ethernet(frame).data
    if link == 113:
        return dpkt.sll.SLL(frame).data
    if link in (0, 108):
        return dpkt.loopback.Loopback(frame).data
    raw = frame[20:] if link == 276 else frame
    if link not in (12, 101, 276):
        raise ValueError(f"Unsupported PCAP link type: {link}")
    return dpkt.ip.IP(raw) if raw[0] >> 4 == 4 else dpkt.ip6.IP6(raw)


def read_ingress_packets(path: Path, dport: int = 18081) -> list[dict]:
    """Read client-to-observer ingress TCP packets and mask capture-specific identity fields."""
    import dpkt

    raw_bytes = _read_pcap_bytes(path)
    stream = io.BytesIO(raw_bytes)
    try:
        reader = dpkt.pcap.Reader(stream)
    except ValueError:
        stream.seek(0)
        reader = dpkt.pcapng.Reader(stream)
    link = reader.datalink()
    epochs: dict[tuple, tuple[int, int]] = {}
    out: list[dict] = []
    for packet_id, (stamp, frame) in enumerate(reader):
        net = _decode_frame(frame, link)
        tcp = getattr(net, "data", None)
        if not isinstance(tcp, dpkt.tcp.TCP) or tcp.dport != dport:
            continue
        src = str(ipaddress.ip_address(net.src))
        dst = str(ipaddress.ip_address(net.dst))
        key = (src, tcp.sport, dst, tcp.dport)
        if tcp.flags & 2 and epochs.get(key, (None,))[0] != tcp.seq:
            epochs[key] = (tcp.seq, packet_id)
        connection = (*key, epochs.get(key, (None, 0))[1])

        # Mask capture-specific IP/TCP header identifiers and internal correlation headers
        # while preserving packet length and byte positions.
        masked = bytearray(bytes(net))
        ihl = net.hl * 4 if isinstance(net, dpkt.ip.IP) else 40
        if isinstance(net, dpkt.ip.IP):
            masked[4:6] = b"\x00" * 2
            masked[10:20] = b"\x00" * 10
        else:
            masked[8:40] = b"\x00" * 32
        masked[ihl : ihl + 12] = b"\x00" * 12
        masked[ihl + 16 : ihl + 18] = b"\x00" * 2
        for match in re.finditer(rb"(?im)^x-mapdos-[^:\r\n]+:[^\r\n]*", bytes(masked)):
            masked[match.start() : match.end()] = b"x" * (match.end() - match.start())

        out.append(
            dict(
                packet_id=packet_id,
                unix_s=float(stamp),
                packet_len=len(frame),
                src=src,
                dst=dst,
                sport=tcp.sport,
                dport=tcp.dport,
                seq=tcp.seq,
                flags=tcp.flags,
                data=bytes(tcp.data),
                ack=tcp.ack,
                window=tcp.win,
                ip_len=len(net),
                ip_flags=((net.rf << 2) | (net.df << 1) | net.mf) if isinstance(net, dpkt.ip.IP) else 0,
                connection_id=hashlib.sha256(repr(connection).encode()).hexdigest(),
                masked_bytes=bytes(masked[:64]),
                raw_ip=bytes(net),
            )
        )
    return out


def reconstruct_http_requests(packets: list[dict]) -> tuple[list[dict], list[dict]]:
    """Causal TCP stream reassembly and HTTP/1.1 POST /v1/chat/completions extraction."""
    streams: dict[str, list[dict]] = defaultdict(list)
    for p in packets:
        if p["data"]:
            streams[p["connection_id"]].append(p)

    requests: list[dict] = []
    issues: list[dict] = []
    for conn_id, segments in streams.items():
        anchor = segments[0]["seq"]
        offsets = [((p["seq"] - anchor + 2**31) % 2**32) - 2**31 for p in segments]
        origin = min(offsets)
        size = max(o + len(p["data"]) for o, p in zip(offsets, segments)) - origin
        if size > 32 * 1024 * 1024:
            issues.append(dict(connection_id=conn_id, reason="stream_too_large"))
            continue
        buf, seen = bytearray(size), bytearray(size)
        ranges, conflicts = [], []
        for o, p in sorted(zip(offsets, segments), key=lambda x: (x[1]["unix_s"], x[1]["packet_id"])):
            a, b = o - origin, o - origin + len(p["data"])
            if any(seen[a:b]):
                if any(seen[a + i] and buf[a + i] != v for i, v in enumerate(p["data"])):
                    conflicts.append((a, b, p["unix_s"]))
                for i, v in enumerate(p["data"]):
                    if not seen[a + i]:
                        buf[a + i] = v
            else:
                buf[a:b] = p["data"]
            seen[a:b] = b"\x01" * (b - a)
            ranges.append((a, b, p["unix_s"], p["packet_id"]))
        if conflicts:
            issues.append(dict(connection_id=conn_id, reason="conflicting_retransmission"))
        if not all(seen):
            issues.append(dict(connection_id=conn_id, reason="tcp_gap"))
        prefix_len = seen.index(0) if 0 in seen else len(seen)
        raw, cursor, prefix_ready = bytes(buf[:prefix_len]), 0, float("-inf")
        while cursor < len(raw):
            end = raw.find(b"\r\n\r\n", cursor)
            if end < 0:
                issues.append(dict(connection_id=conn_id, reason="incomplete_headers"))
                break
            try:
                lines = raw[cursor:end].decode("latin1").split("\r\n")
                method, path, protocol = lines[0].split(" ")
                headers = {}
                for line in lines[1:]:
                    k, v = line.split(":", 1)
                    if k.lower() in headers:
                        raise ValueError("duplicate_header")
                    headers[k.lower()] = v.strip()
                if method != "POST" or protocol != "HTTP/1.1" or path != "/v1/chat/completions":
                    raise ValueError("unsupported_request")
                if "transfer-encoding" in headers:
                    raise ValueError("unsupported_transfer_encoding")
                length = int(headers["content-length"])
                stop = end + 4 + length
                if length < 0 or stop > len(raw):
                    raise ValueError("incomplete_body")
                body = json.loads(raw[end + 4 : stop])
                intersect = [
                    (max(a, cursor), min(b, stop), t, i)
                    for a, b, t, i in ranges
                    if a < stop and b > cursor
                ]
                covered, ready = bytearray(stop - cursor), float("-inf")
                packet_ids = []
                for a, b, t, i in sorted(intersect, key=lambda x: x[2]):
                    x, y = a - cursor, b - cursor
                    if not all(covered[x:y]):
                        ready = max(ready, t)
                        packet_ids.append(i)
                        covered[x:y] = b"\x01" * (y - x)
                ready = max(ready, prefix_ready)
                prefix_ready = ready
                if any(a < stop and b > cursor and t <= ready for a, b, t in conflicts):
                    cursor = stop
                    continue
                requests.append(
                    dict(
                        connection_id=conn_id,
                        request_id=headers.get("x-mapdos-request-id") or headers.get("x-request-id"),
                        first_byte_unix_s=min(x[2] for x in intersect),
                        body_ready_unix_s=ready,
                        body=body,
                        packet_ids=packet_ids,
                    )
                )
                cursor = stop
            except (ValueError, KeyError, TypeError) as exc:
                issues.append(dict(connection_id=conn_id, reason=str(exc)[:120]))
                break
    return sorted(requests, key=lambda r: r["body_ready_unix_s"]), issues


def extract_wire_episode(pcap_path: Path, request_rows: list[tuple[int, dict]], *, dport: int = 18081) -> dict:
    """Extract Exosphere, LUCID, and TrafficFormer byte-view arrays for one window PCAP."""
    packets = read_ingress_packets(pcap_path, dport=dport)
    wire, issues = reconstruct_http_requests(packets)
    if issues:
        raise ValueError(f"HTTP reconstruction failed for {pcap_path.name}: {issues[:3]}")
    by_id = {r["request_id"]: r for r in wire}
    expected_ids = {row["request_id"] for _, row in request_rows}
    if not expected_ids.issubset(by_id):
        missing = sorted(expected_ids - set(by_id))
        raise ValueError(f"PCAP {pcap_path.name} missing {len(missing)} request IDs: {missing[:3]}")

    by_packet = {p["packet_id"]: j for j, p in enumerate(packets)}
    tcp_tag = int(hashlib.sha256(b"TCP").hexdigest(), 16) % 10**8
    indices, exosphere, lucid, traffic_bytes, cutoffs = [], [], [], [], []

    for index, row in request_rows:
        w = by_id[row["request_id"]]
        cutoff = max(w["packet_ids"])
        current = by_packet[cutoff]
        visible = packets[max(0, current - 499) : current + 1]
        if any(p["packet_id"] > cutoff for p in visible):
            raise ValueError("Future packet leaked into request prefix")

        exo = np.zeros(1000, dtype=np.float32)
        previous = visible[0]["unix_s"]
        for j, p in enumerate(visible):
            iat = max(0.0, p["unix_s"] - previous)
            exo[2 * j] = -min(100.0, np.floor(iat * 1e6)) / 100.0
            exo[2 * j + 1] = min(p["packet_len"], 1500) / 1500.0
            previous = p["unix_s"]

        flow = [p for p in packets[: current + 1] if p["connection_id"] == w["connection_id"]]
        luc = np.zeros((10, 11), dtype=np.float32)
        first = flow[0]["unix_s"]
        for j, p in enumerate(flow[:10]):
            luc[j] = [
                p["unix_s"] - first,
                p["ip_len"],
                tcp_tag,
                p["ip_flags"],
                1,
                len(p["data"]),
                p["ack"],
                p["flags"],
                p["window"],
                0,
                0,
            ]

        byte_view = np.zeros((10, 64), dtype=np.uint8)
        for j, p in enumerate(flow[:10]):
            raw = p["masked_bytes"]
            byte_view[j, : len(raw)] = np.frombuffer(raw, np.uint8)

        indices.append(index)
        exosphere.append(exo)
        lucid.append(luc)
        traffic_bytes.append(byte_view)
        cutoffs.append(cutoff)

    return dict(
        indices=np.asarray(indices, dtype=np.int64),
        exosphere=np.asarray(exosphere, dtype=np.float32),
        lucid=np.asarray(lucid, dtype=np.float32),
        traffic_bytes=np.asarray(traffic_bytes, dtype=np.uint8),
        cutoffs=np.asarray(cutoffs, dtype=np.int64),
        packets=packets,
        wire_by_id=by_id,
    )


def extract_nfstream_from_prefix(prefix_pcap: Path, index_rows: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    """Extract 19 src2dst NFStreamer features from a remapped request-prefix PCAP."""
    from nfstream import NFStreamer

    raw_bytes = _read_pcap_bytes(prefix_pcap)
    with tempfile.NamedTemporaryFile(suffix=".pcap") as tmp:
        tmp.write(raw_bytes)
        tmp.flush()
        streamer = NFStreamer(
            source=tmp.name,
            n_meters=1,
            n_dissections=0,
            statistical_analysis=True,
            splt_analysis=0,
            accounting_mode=1,
            idle_timeout=86400,
            active_timeout=86400,
            snapshot_length=262144,
        )
        flows = {int(flow.src_port): flow for flow in streamer}

    indices, values = [], []
    for row_idx, sport in index_rows:
        if sport not in flows:
            raise ValueError(f"Missing src_port={sport} in NFStreamer output for {prefix_pcap.name}")
        flow = flows[sport]
        if flow.dst2src_packets:
            raise ValueError("Unexpected response packets in request-prefix PCAP")
        indices.append(row_idx)
        values.append([float(getattr(flow, f)) for f in NF_FIELDS])
    return np.asarray(indices, dtype=np.int64), np.asarray(values, dtype=np.float32)


def tokenize_trafficformer(traffic_bytes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert (N, 10, 64) uint8 masked packet bytes into TrafficFormer (tokens, segments)."""
    from .backbones import REPO, settings

    if not (REPO / "uer").is_dir():
        raise FileNotFoundError(
            f"TrafficFormer repo not found at {REPO}; set DOSCOPE_ASSETS to enable tokenization."
        )
    sys.path.insert(0, str(REPO))
    from uer.utils.tokenizers import BertTokenizer

    tokenizer = BertTokenizer(settings())
    encoded = np.zeros((len(traffic_bytes), 320), dtype=np.int32)
    segments = np.zeros((len(traffic_bytes), 320), dtype=np.int32)
    for i, pkts in enumerate(traffic_bytes):
        words = []
        for pkt in pkts:
            if not pkt.any():
                continue
            hexstr = bytes(pkt).hex()
            words.extend(hexstr[j : j + 4] for j in range(0, len(hexstr) - 2, 2))
        ids = tokenizer.convert_tokens_to_ids(["[CLS]", *tokenizer.tokenize(" ".join(words))[:318], "[SEP]"])
        encoded[i, : len(ids)] = ids
        segments[i, : len(ids)] = 1
    return encoded, segments


def _resolve_pcap_dir(explicit: Path | None, kind: str) -> Path:
    if explicit is not None:
        return Path(explicit).expanduser().resolve()
    for rel in (f"pcaps/{kind}", f"local-only/{kind}"):
        p = ROOT / rel
        if p.is_dir():
            return p
    return ROOT / f"pcaps/{kind}"


def extract_wire(
    *,
    pcap_dir: Path | None = None,
    prefix_dir: Path | None = None,
    episode: str | None = None,
    out_path: Path | None = None,
    verify: bool = False,
    with_nfstream: bool = False,
    with_trafficformer: bool = False,
) -> dict:
    """Run causal PCAP extraction on one episode or all 316 episodes, optionally verifying inputs.npz."""
    obs, _ = dataset()
    by_episode: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for i, row in enumerate(obs):
        by_episode[row["episode_id"]].append((i, row))

    selected_episodes = [episode] if episode is not None else sorted(by_episode)
    for ep in selected_episodes:
        if ep not in by_episode:
            raise ValueError(f"Unknown episode_id: {ep}")

    raw_root = _resolve_pcap_dir(pcap_dir, "raw")
    n_selected = sum(len(by_episode[ep]) for ep in selected_episodes)
    all_idx, all_exo, all_luc, all_tb = [], [], [], []
    for ep in selected_episodes:
        candidate = raw_root / f"{ep}.pcap.zst"
        if not candidate.is_file():
            candidate = raw_root / f"{ep}.pcap"
        if not candidate.is_file():
            raise FileNotFoundError(
                f"Raw PCAP not found for {ep} under {raw_root}. "
                "Unpack DoScope-Bench-pcaps-raw-v1.0.0.tar.gz from Zenodo or pass --pcap-dir."
            )
        res = extract_wire_episode(candidate, by_episode[ep])
        all_idx.append(res["indices"])
        all_exo.append(res["exosphere"])
        all_luc.append(res["lucid"])
        all_tb.append(res["traffic_bytes"])

    idx = np.concatenate(all_idx)
    exosphere = np.concatenate(all_exo)
    lucid = np.concatenate(all_luc)
    traffic_bytes = np.concatenate(all_tb)
    outputs = dict(indices=idx, exosphere=exosphere, lucid=lucid, traffic_bytes=traffic_bytes)

    if with_nfstream:
        pref_root = _resolve_pcap_dir(prefix_dir, "prefix")
        idx_file = pref_root.parent / "prefix-index.parquet"
        if not idx_file.is_file():
            raise FileNotFoundError(f"prefix-index.parquet not found next to {pref_root}")
        pref_table = pq.read_table(idx_file).to_pylist()
        rid_to_row = {row["request_id"]: i for i, row in enumerate(obs)}
        by_ep_port: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for r in pref_table:
            if r["episode_id"] in selected_episodes:
                by_ep_port[r["episode_id"]].append((rid_to_row[r["request_id"]], int(r["src_port"])))
        nf_idx_list, nf_val_list = [], []
        for ep in selected_episodes:
            cand = pref_root / f"{ep}.pcap.zst"
            if not cand.is_file():
                cand = pref_root / f"{ep}.pcap"
            ni, nv = extract_nfstream_from_prefix(cand, by_ep_port[ep])
            nf_idx_list.append(ni)
            nf_val_list.append(nv)
        nf_map = dict(zip(np.concatenate(nf_idx_list).tolist(), np.concatenate(nf_val_list)))
        outputs["nfstream"] = np.asarray([nf_map[int(i)] for i in idx], dtype=np.float32)

    if with_trafficformer:
        tok, seg = tokenize_trafficformer(traffic_bytes)
        outputs["tokens"] = tok
        outputs["segments"] = seg

    if verify:
        with np.load(DATA / "features/inputs.npz", allow_pickle=False) as ref:
            np.testing.assert_allclose(exosphere, ref["exosphere"][idx], rtol=0, atol=1e-6)
            np.testing.assert_allclose(lucid, ref["lucid"][idx], rtol=0, atol=1e-6)
            np.testing.assert_array_equal(traffic_bytes, ref["traffic_bytes"][idx])
            if "nfstream" in outputs:
                np.testing.assert_allclose(outputs["nfstream"], ref["nfstream"][idx], rtol=1e-6, atol=1e-6)
            if "tokens" in outputs:
                np.testing.assert_array_equal(outputs["tokens"], ref["tokens"][idx])
                np.testing.assert_array_equal(outputs["segments"], ref["segments"][idx])

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_path, **outputs)

    return dict(
        episodes=len(selected_episodes),
        requests=n_selected,
        verified=verify,
        keys=sorted(outputs),
    )
