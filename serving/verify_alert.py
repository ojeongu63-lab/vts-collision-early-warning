"""경보 토픽 확인 — 판정 서비스가 낸 경보 토픽(ais.alert)을 판정 표(parquet)와 대조합니다.

판정 표는 같은 창의 전체 판정(6nm 안 모든 쌍·틱)이고, 경보 메시지는 틱마다 그중 등급 1 이상인 쌍의 목록이어야 합니다.
판정 서비스 자신의 --table 과 대조하면 '경보 메시지를 제대로 만들었나'를, 다른 실행(끊김 없이 돈 실행, run_file)의 표와 대조하면
'같은 판정을 냈나'를 봅니다 — 재시작 시험은 죽었다 다시 켠 경보 토픽을 끊김 없이 돈 표와 대조합니다.

검사
    1. 틱      창의 틱마다 정확히 한 건, 시각 순 (빠진 틱·두 번 나간 틱·순서 뒤바뀜 없음)
    2. 시각    메시지 timestamp = 틱 시각
    3. 경보    목록 = 표에서 등급(두 방향 중 높은 쪽) 1 이상인 쌍 — 배·등급·점수·거리·DCPA·TCPA·육지 (float32 로 비교)
    4. 개수    쌍 수·판정 수 = 표
    5. 정렬    등급 높은 순, 같으면 가까운 순

사용 (저장소 루트에서):
    python verify_alert.py --topic ais.alert.t0108 --table out/judge/stream_t0108_1h.parquet \\
        --start "2026-01-08 00:00" --end "2026-01-08 01:00"
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from confluent_kafka import Consumer, TopicPartition

from vts_realtime.ais import KST_SEC

F = ("r0", "r1", "rng_nm", "dcpa_nm", "tcpa_min")      # float32 열


def entry(a, b, grade, g0, g1, land, *fs):
    return (str(a), str(b), int(grade), int(g0), int(g1), int(land)) + tuple(np.float32(np.nan if v is None else v) for v in fs)


def same(x: tuple, y: tuple) -> bool:
    return len(x) == len(y) and all(u == v or (isinstance(u, np.floating) and np.isnan(u) and np.isnan(v)) for u, v in zip(x, y))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topic", required=True, help="경보 토픽")
    ap.add_argument("--table", required=True, nargs="+", help="판정 표 parquet (여러 개면 이어 붙임 — 재시작 전후로 나뉜 표)")
    ap.add_argument("--start", required=True, help="창 시작 = 첫 틱 (원본 시각 = KST)")
    ap.add_argument("--end", required=True, help="창 끝 (이 시각 전까지 틱)")
    ap.add_argument("--tick", type=int, default=3)
    ap.add_argument("--bootstrap", default="localhost:9092")
    a = ap.parse_args()
    t0, t1 = int(pd.Timestamp(a.start).timestamp()), int(pd.Timestamp(a.end).timestamp())
    want = list(range(t0, t1, a.tick))

    c = Consumer({"bootstrap.servers": a.bootstrap, "group.id": "verify-alert", "enable.auto.commit": False})
    lo, hi = c.get_watermark_offsets(TopicPartition(a.topic, 0), timeout=10)
    c.assign([TopicPartition(a.topic, 0, lo)])
    msgs = []
    while len(msgs) < hi - lo:
        got = c.consume(500, 5.0)
        if not got:
            raise SystemExit(f"[error] {a.topic} 를 끝(오프셋 {hi})까지 읽지 못했습니다 — {lo + len(msgs)} 에서 멈춤")
        msgs += [m for m in got if not m.error()]
    c.close()
    V = [json.loads(m.value()) for m in msgs]
    T = pd.concat([pd.read_parquet(f) for f in a.table], ignore_index=True)
    print(f"경보 토픽 {a.topic}: {len(msgs):,}건 · 판정 표 {len(a.table)}개 {len(T):,}행 · 창 틱 {len(want):,}")
    bad = 0

    # 1. 틱
    ticks = [v["t"] for v in V]
    dup = len(ticks) - len(set(ticks))
    miss = sorted(set(want) - set(ticks)); extra = sorted(set(ticks) - set(want))
    order = sum(1 for x, y in zip(ticks, ticks[1:]) if y <= x)
    ok1 = ticks == want; bad += not ok1
    print(f"  {'통과' if ok1 else '실패'}  1. 틱: 빠짐 {len(miss):,} · 두 번 {dup:,} · 창 밖 {len(extra):,} · 순서 뒤바뀜 {order:,}"
          + (f"  (첫 빠짐 {pd.Timestamp(miss[0], unit='s')})" if miss else "")
          + (f"  (첫 창 밖 {pd.Timestamp(extra[0], unit='s')})" if extra else ""))

    # 2. 시각
    nts = sum(m.timestamp()[1] != (v["t"] - KST_SEC) * 1000 for m, v in zip(msgs, V)); bad += nts
    print(f"  {'통과' if not nts else '실패'}  2. timestamp 가 틱 시각과 다른 메시지 {nts:,}")

    # 3·4·5. 경보·개수·정렬
    g = np.maximum(T.g0.to_numpy(), T.g1.to_numpy())
    A = T[g >= 1].assign(grade=g[g >= 1])
    exp = {int(t): sorted(entry(r.ship_a, r.ship_b, r.grade, r.g0, r.g1, r.land, *(getattr(r, k) for k in F))
                          for r in d.itertuples(index=False)) for t, d in A.groupby("ep")}
    cnt = T.assign(j=T.g0 >= 0).groupby("ep").agg(pairs=("ep", "size"), judged=("j", "sum"))
    cnt = {int(t): (int(p), int(j)) for t, p, j in zip(cnt.index, cnt.pairs, cnt.judged)}
    n_al = n_cnt = n_ord = 0; first = None
    for v in V:
        t = v["t"]
        got = sorted(entry(x["a"], x["b"], x["grade"], x["g0"], x["g1"], x["land"], *(x[k] for k in F)) for x in v["alerts"])
        ref = exp.get(t, [])
        if len(got) != len(ref) or not all(same(x, y) for x, y in zip(got, ref)):
            n_al += 1; first = first or t
        n_cnt += (v["pairs"], v["judged"]) != cnt.get(t, (0, 0))
        keys = [(-x["grade"], x["rng_nm"]) for x in v["alerts"]]
        n_ord += keys != sorted(keys)
    bad += n_al + n_cnt + n_ord
    print(f"  {'통과' if not n_al else '실패'}  3. 경보 목록이 표와 다른 틱 {n_al:,}"
          + (f"  (첫 틱 {pd.Timestamp(first, unit='s')})" if first else ""))
    print(f"  {'통과' if not n_cnt else '실패'}  4. 쌍 수·판정 수가 표와 다른 틱 {n_cnt:,}")
    print(f"  {'통과' if not n_ord else '실패'}  5. 정렬이 다른 틱 {n_ord:,}")

    sz = np.array([len(m.value()) for m in msgs])
    na = np.array([len(v["alerts"]) for v in V])
    print(f"\n경보 있는 틱 {int((na > 0).sum()):,} ({100 * (na > 0).mean():.0f}%) · 틱당 경보 쌍 평균 {na.mean():.1f} 최대 {na.max()} · "
          f"메시지 크기 평균 {sz.mean():.0f}B 최대 {sz.max():,}B")
    print("결과: " + ("통과" if bad == 0 else "실패 — 위 실패 항목부터 확인"))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
