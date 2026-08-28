"""VTS 스트리밍 판정 — 원본 트랙 스트림을 수신 시각 순으로 밀어 넣고 틱마다 판정.

배치 파이프라인(normalize → pairing → sessionize → label → dataset → tcn)을 온라인 형태로
다시 쓴 것입니다. 정의(격자 10초, 8nm 페어링, 6nm 감시, 10분×60스텝 시퀀스, 학습셋의
min_fill, 관제대상 범위, 제원 필수, 무릎 임계)를 그대로 따르되, t 시점에는 t 까지 받은 것만 씁니다.

    ① 수신 (비동기)   메시지마다 선박 상태 갱신 — 좌표 검증, SOG 상한, COG 센티널, 위치 점프 거부
    ② 판정 틱 (3초)   마지막 수신값을 틱 시각까지 등속 외삽 → 이동 중인 배(sog>1kt, 또는 최근 MOV_HOLD초 안에
                      이동 중이었던 배 — 정지 유예) 사이 8nm 쌍 탐색(pair_slice) →
                      쌍별 10초 슬롯 이력(링버퍼, 격자 시각에 가장 가까운 틱) → 6nm 안 · 제원 있는 ·
                      관제대상 포함 · 이력이 min_fill 이상인 쌍을 모델로 추론 → 운용 임계로 등급
    ③ 출력            판정 표(parquet) + 틱별 프레임(콘솔용) + --compare 로 배치 예측과 대조

라벨의 마스크(중복·동행·육지·접현)는 판정에서 억제하지 않습니다 — 공식 해안선 교차(land)와
관제대상 여부(scope)를 플래그로 실어 보내고, 억제는 콘솔의 표시 규칙에 둡니다(2026-08-27 결정).
관제대상이 아닌 쌍은 모델이 학습한 적이 없으므로 점수를 내지 않습니다(scope=0, 등급 없음).

배치와 다른 점(의도된 것): 보간 대신 외삽, gap 은 수신 경과시간으로 근사, 세션 경계·라벨 지평
조건 없음(6nm 안이면 판정), 정지 유예(배치는 매 격자 sog>1kt 인 배만 페어링 → 저속 표적의 sog 가 1kt
근처에서 흔들리면 쌍이 3초마다 깜빡임. 실시간 판정은 들어올 땐 즉시, 나갈 땐 MOV_HOLD초 뒤 — 2026-08-28 결정).
이 차이가 얼마나 되는지가 --compare 의 결과입니다.

사용:
    python -m vts.stream --session session_4 --start "2024-02-09 05:00" --hours 7 --tick 3   # 7시간 창 + 콘솔 프레임
    python -m vts.stream --session session_4 --tick 3 --no-console --tag _full              # 세션 전체 (판정 표만)
    python -m vts.stream --compare --session session_4 --tick 3 --tag _full                 # 배치 예측과 대조
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import gzip
import json
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from vts.dataset import GRID_SEC, LB_SCALE, LOA_LOG_SCALE, SEQ_FEATS, STATIC_FEATS
from vts.geo import CENTER_LAT, CENTER_LON, MX, MY, Coast
from vts.label import is_target, load_specs
from vts.normalize import INTERP_MAX, KT
from vts.pairing import NM, SOG_MOVING, pair_slice
from vts.tcn import FEAT_SETS, TCN, select_cols

ROOT = Path(__file__).resolve().parents[2]
R_PAIR_M = 8.0 * NM      # 페어링 반경 (완충지대 포함)
R_SESSION_NM = 6.0       # 감시·판정 반경
VPOS_MAX = 40.0          # kt. preprocess 의 위치 점프 상한
SOG_MAX = 40.0
MOV_HOLD = 180           # 초. 정지 유예 — 마지막으로 sog>SOG_MOVING 였던 수신 후 이만큼은 계속 페어링 대상 (라벨 RUN_GAP 과 같은 값)
COG_SENTINEL = 3600      # dCOG 0.1도 단위, 3600 = 측정불가
COAST_MAX = INTERP_MAX   # 초. 마지막 수신 후 이만큼 지나면 화면·판정에서 제외
ECM = ["NA", "SF", "OT", "CR", "HO", "AM"]
# 쌍 이력 링버퍼 열 (무방향 원값)
PC = ["rng", "dcpa", "tcpa_raw", "range_rate", "rel_speed", "brg_ab", "hdg_ab", "brg_ba", "hdg_ba",
      "sog_a", "sog_b", "cog_a", "cog_b", "interp_a", "interp_b", "gap_max", "tcpa_valid"]
PI = {k: i for i, k in enumerate(PC)}
ROW_SCHEMA = pa.schema([
    ("ep", pa.int64()), ("ship_a", pa.string()), ("ship_b", pa.string()), ("sid", pa.string()), ("y", pa.int16()),
    ("r0", pa.float32()), ("r1", pa.float32()), ("g0", pa.int8()), ("g1", pa.int8()),
    ("dcpa_nm", pa.float32()), ("tcpa_min", pa.float32()), ("rng_nm", pa.float32()),
    ("land", pa.int8()), ("scope", pa.int8()), ("fill", pa.float32()), ("range_rate_kt", pa.float32()), ("rel_speed_kt", pa.float32()),
])
ROW_COLS = ROW_SCHEMA.names
SHIP_SCHEMA = pa.schema([   # 틱별 선박 위치 (--ships): 실시간 시스템이 본 그대로 — 외삽 위치와 마지막 수신 후 경과초
    ("ep", pa.int64()), ("code", pa.string()), ("lat", pa.float32()), ("lon", pa.float32()),
    ("cog", pa.float32()), ("sog", pa.float32()), ("age", pa.int16()),
])
FLUSH_TICKS = 3000       # 판정 표를 이만큼의 틱마다 parquet 에 이어 씀 (세션 전체를 돌려도 메모리 일정)


class Model:
    """학습 체크포인트 + 운용 임계. 정규화 통계는 체크포인트의 것을 그대로 씁니다."""

    def __init__(self, ck_dir: Path, spec: dict, dev: str, amp: bool):
        ck = torch.load(ck_dir / "best.pt", map_location="cpu", weights_only=False)
        self.name, self.args = ck_dir.name, ck["args"]
        self.qcols, self.scols = select_cols(spec, FEAT_SETS[self.args["feat_set"]])
        assert list(self.scols) == list(ck["scols"]), f"{self.name}: 정적 열이 학습셋 spec 과 다릅니다"
        self.model = TCN(len(self.qcols), len(self.scols), 1, self.args["channels"], p=self.args["dropout"], n_out=1).to(dev)
        self.model.load_state_dict(ck["model"]); self.model.eval()
        self.mu = torch.tensor(ck["mu"], device=dev); self.sd = torch.tensor(ck["sd"], device=dev)
        thf = ck_dir / "thresholds_op.json"
        if not thf.exists():
            raise SystemExit(f"[error] {thf} 없음 — threshold --knee --save-preds 로 운용 임계를 먼저 만드세요")
        self.th = np.asarray(json.load(open(thf))["thresholds"], float)
        self.dev, self.amp = dev, amp

    @torch.no_grad()
    def score(self, X, S):
        x = torch.from_numpy(X[:, :, self.qcols].astype(np.float16).astype(np.float32)).to(self.dev)  # 학습셋은 float16 저장
        x = ((x - self.mu) / self.sd).transpose(1, 2)
        s = torch.from_numpy(S[:, self.scols].astype(np.float32)).to(self.dev)
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if (self.amp and self.dev == "cuda") else contextlib.nullcontext()
        with ctx:
            o = self.model(x, s)
        return o.float().cpu().numpy().ravel()


class Pair:
    __slots__ = ("ring", "slot", "dist", "idx", "land", "land_k")

    def __init__(self, idx: int, ring_n: int):
        self.ring = np.zeros((ring_n, len(PC)), np.float32)
        self.slot = np.full(ring_n, -1, np.int64)
        self.dist = np.full(ring_n, 99, np.int64)
        self.idx = idx
        self.land = False; self.land_k = -999      # 육지 가로지름 플래그와 마지막 판정 틱


def seq_of(h: np.ndarray, present: np.ndarray, own_a: bool) -> np.ndarray:
    """링버퍼 이력(T, len(PC)) -> 방향별 시퀀스 (T, len(SEQ_FEATS)). dataset.build_seq 와 같은 열 정의."""
    g = lambda k: h[:, PI[k]]   # noqa: E731
    brg = g("brg_ab") if own_a else g("brg_ba"); hdg = g("hdg_ab") if own_a else g("hdg_ba")
    so = g("sog_a") if own_a else g("sog_b"); st = g("sog_b") if own_a else g("sog_a")
    co = g("cog_a") if own_a else g("cog_b")
    io = g("interp_a") if own_a else g("interp_b"); it = g("interp_b") if own_a else g("interp_a")
    br, hr, cr = np.radians(brg), np.radians(hdg), np.radians(co)
    cols = {
        "rng_nm": g("rng"), "dcpa_nm": g("dcpa"), "tcpa_min": g("tcpa_raw"),
        "range_rate": g("range_rate"), "rel_speed": g("rel_speed"),
        "brg_sin": np.sin(br), "brg_cos": np.cos(br), "hdg_sin": np.sin(hr), "hdg_cos": np.cos(hr),
        "sog_own": so, "sog_tgt": st, "cog_own_sin": np.sin(cr), "cog_own_cos": np.cos(cr),
        "interp_own": io, "interp_tgt": it, "gap_max": g("gap_max"), "tcpa_valid": g("tcpa_valid"),
        "present": present.astype(np.float32),
    }
    seq = np.column_stack([cols[k] for k in SEQ_FEATS]).astype(np.float32)
    seq[~present] = 0.0                                   # 결측 슬롯은 전부 0 (present=0)
    return seq


def static_of(ecm: int, bs: float, hs: float, lo: float, lt: float, bo: float, bt: float) -> np.ndarray:
    """dataset.process_sid 의 정적 피처와 같은 정의."""
    st = np.zeros(len(STATIC_FEATS), np.float32)
    st[ECM.index(ECM[ecm])] = 1.0
    st[STATIC_FEATS.index("bsec")] = bs / 8.0
    st[STATIC_FEATS.index("hsec")] = hs / 7.0
    st[STATIC_FEATS.index("loa_own")] = np.nan_to_num(np.log1p(lo) / LOA_LOG_SCALE)
    st[STATIC_FEATS.index("loa_tgt")] = np.nan_to_num(np.log1p(lt) / LOA_LOG_SCALE)
    with np.errstate(divide="ignore", invalid="ignore"):
        st[STATIC_FEATS.index("lb_own")] = np.nan_to_num(lo / bo / LB_SCALE, posinf=0.0)
        st[STATIC_FEATS.index("lb_tgt")] = np.nan_to_num(lt / bt / LB_SCALE, posinf=0.0)
    return st


def run(a) -> int:
    ds = Path(a.dataset); ck_dir = ROOT / "models" / a.model
    spec = json.loads((ds / "spec.json").read_text())
    if spec.get("label_mode") != "actual":
        raise SystemExit(f"[error] {ds}: 실제 근접 사건 학습셋이 아닙니다")
    T = int(spec["T"]); ring_n = T + 1; min_fill = float(spec["min_fill"])
    grid = GRID_SEC
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    coast = Coast()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = Model(ck_dir, spec, dev, not a.no_amp)
    specs = load_specs(ROOT / "data/static/ship_specs.parquet")
    sp = pd.read_parquet(ROOT / "data/static/ship_specs.parquet", columns=["ship_code", "loa", "beam", "ship_type"])
    LOA = dict(zip(sp.ship_code, sp.loa.astype(float))); BEAM = dict(zip(sp.ship_code, sp.beam.astype(float))); STYPE = dict(zip(sp.ship_code, sp.ship_type))
    print(f"모델 {model.name} (피처셋 {model.args['feat_set']}, 시퀀스 {len(model.qcols)} · 정적 {len(model.scols)})  임계 {model.th.tolist()}  "
          f"이력 하한 {min_fill:.0%}  정지 유예 {a.mov_hold:.0f}초  해안선 선분 {coast.n:,}  device {dev}", flush=True)
    t0 = time.time()

    con = duckdb.connect(); con.execute("SET memory_limit='24GB'")
    if a.start:
        ep0 = int(pd.Timestamp(a.start).timestamp()); ep1 = ep0 + int(a.hours * 3600)
    else:   # 세션 전체
        lo, hi = con.execute(f"SELECT epoch(min(szMsgSendDT))::BIGINT, epoch(max(szMsgSendDT))::BIGINT FROM read_parquet('{ROOT}/data/{a.session}/*.parquet')").fetchone()
        ep0 = int(lo) // GRID_SEC * GRID_SEC; ep1 = int(hi) + 1
        a.start = str(pd.Timestamp(ep0, unit="s")); a.hours = round((ep1 - ep0) / 3600, 2)
    lead = ep0 - a.lead_min * 60
    console = not a.no_console
    raw = con.execute(f"""
        SELECT SHIP_CODE code, epoch(szMsgSendDT)::BIGINT ep, dLat::DOUBLE lat, dLon::DOUBLE lon,
               dSOG::DOUBLE sog, dCOG::INTEGER cog
        FROM read_parquet('{ROOT}/data/{a.session}/*.parquet')
        WHERE epoch(szMsgSendDT) >= {lead} AND epoch(szMsgSendDT) < {ep1}
          AND dLat IS NOT NULL AND dLon IS NOT NULL AND NOT isnan(dLat) AND NOT isnan(dLon)
          AND dLat BETWEEN 31 AND 40 AND dLon BETWEEN 120 AND 136
        ORDER BY ep, code""").df()
    print(f"원본 {len(raw):,}행 ({a.session}, {a.start} −{a.lead_min}분 ~ +{a.hours}h)", flush=True)
    LABEL = {}
    if console:   # 라벨은 콘솔 표시용(사후 정답 띠)에만 — 대조(--compare)는 배치 표본의 라벨을 씁니다
        lab = con.execute(f"""
            SELECT ship_a, ship_b, epoch(t)::BIGINT ep, y_tau::INT y, sid
            FROM read_parquet('{ROOT}/data/labels_actual/{a.session}/*.parquet')
            WHERE epoch(t) >= {ep0 - 10} AND epoch(t) < {ep1 + 10}""").df()
        LABEL = {(r.ship_a, r.ship_b, int(r.ep)): (int(r.y), r.sid) for r in lab.itertuples(index=False)}
    pf = out_dir / f"stream_{a.session}_{a.tick}s{a.tag}.parquet"
    writer = pq.ParquetWriter(pf, ROW_SCHEMA, compression="zstd")
    ships_w = pq.ParquetWriter(out_dir / f"ships_{a.session}_{a.tick}s{a.tag}.parquet", SHIP_SCHEMA, compression="zstd") if a.ships else None
    ship_rows = []
    n_rows = n_judged = n_noscope = n_land = n_short = 0

    def flush(rows):
        nonlocal n_rows, n_judged, n_noscope, n_land, n_short
        if ship_rows and ships_w is not None:
            ships_w.write_table(pa.Table.from_pandas(pd.DataFrame(ship_rows, columns=SHIP_SCHEMA.names), schema=SHIP_SCHEMA, preserve_index=False))
            ship_rows.clear()
        if not rows:
            return
        df = pd.DataFrame(rows, columns=ROW_COLS)
        writer.write_table(pa.Table.from_pandas(df, schema=ROW_SCHEMA, preserve_index=False))
        n_rows += len(df); n_judged += int((df.g0 >= 0).sum()); n_noscope += int((df.scope == 0).sum())
        n_land += int(df.land.sum()); n_short += int(((df.scope == 1) & (df.fill < min_fill)).sum())
        rows.clear()

    # ① 수신 상태
    ship = {}     # code -> dict(ep, lat, lon, sog, cog, mov)   mov = 마지막으로 이동 중(sog>1kt · COG 유효)이었던 수신 시각
    rej = {"jump": 0, "sog": 0, "cog": 0, "late": 0}
    hold = float(a.mov_hold)
    ep_arr = raw.ep.to_numpy(); code_arr = raw.code.to_numpy(); lat_arr = raw.lat.to_numpy(); lon_arr = raw.lon.to_numpy()
    sog_arr = raw.sog.to_numpy(); cog_arr = raw.cog.to_numpy()
    ptr = 0

    def ingest(upto):
        nonlocal ptr
        while ptr < len(ep_arr) and ep_arr[ptr] <= upto:
            c, ep, la, lo, sg, cg = code_arr[ptr], int(ep_arr[ptr]), lat_arr[ptr], lon_arr[ptr], sog_arr[ptr], int(cog_arr[ptr]); ptr += 1
            s = ship.get(c)
            if s is not None:
                if ep < s["ep"]:
                    rej["late"] += 1; continue          # 늦게 온(순서 뒤바뀐) 메시지 — 현재 상태보다 오래되면 무시
                if ep > s["ep"]:
                    dt = ep - s["ep"]
                    step = np.hypot((lo - s["lon"]) * MX, (la - s["lat"]) * MY)
                    if dt < 300 and step / dt / KT > VPOS_MAX:
                        rej["jump"] += 1; continue      # 위치 점프 — preprocess 의 frame_valid=false 에 해당
            if sg > SOG_MAX:
                rej["sog"] += 1; sg = np.nan
            cogv = np.nan if cg == COG_SENTINEL else cg / 10.0
            if np.isnan(cogv):
                rej["cog"] += 1
            mov = s["mov"] if s is not None else -np.inf
            if sg > SOG_MOVING and not np.isnan(cogv):
                mov = ep                                # 이동 중 — 정지 유예 시계 재시작
            ship[c] = {"ep": ep, "lat": la, "lon": lo, "sog": sg, "cog": cogv, "mov": mov}

    # ② 판정
    pairs = {}                 # (a,b) -> Pair
    pair_keys = []             # idx -> "a|b"
    codes_seen = {}            # code -> idx (콘솔용)
    scope_cache = {}           # (a,b) -> bool
    frames, rows = [], []
    ticks = list(range(ep0, ep1, a.tick))
    # 리드 구간에도 틱을 돌려 쌍 이력을 미리 쌓습니다(기록은 창 안에서만). 위상은 창 시작에 맞춤.
    all_ticks = list(range(ep0 - ((ep0 - lead) // a.tick) * a.tick, ep1, a.tick))
    n_pred_ticks = n_scored = 0
    for k, t in enumerate(all_ticks):
        record = t >= ep0; n_cand = 0
        ingest(t)
        act = [(c, s) for c, s in ship.items() if t - s["ep"] <= COAST_MAX]     # 활성 선박: 최근 수신, 외삽
        if not act:
            if record and console: frames.append({"t": t, "ships": [], "pairs": []})
            continue
        cds = np.array([c for c, _ in act]); order = np.argsort(cds); cds = cds[order]; act = [act[i] for i in order]
        age = np.array([t - s["ep"] for _, s in act], float)
        sog = np.array([s["sog"] for _, s in act], float); cog = np.array([s["cog"] for _, s in act], float)
        lat = np.array([s["lat"] for _, s in act], float); lon = np.array([s["lon"] for _, s in act], float)
        vx = np.where(np.isnan(sog) | np.isnan(cog), 0.0, sog * KT * np.sin(np.radians(cog)))
        vy = np.where(np.isnan(sog) | np.isnan(cog), 0.0, sog * KT * np.cos(np.radians(cog)))
        x = (lon - CENTER_LON) * MX + vx * age; y = (lat - CENTER_LAT) * MY + vy * age      # 등속 외삽 (normalize 와 같은 투영)
        lat_dr = CENTER_LAT + y / MY; lon_dr = CENTER_LON + x / MX
        for c in cds:
            if c not in codes_seen: codes_seen[c] = len(codes_seen)
        ships_out = ([[codes_seen[c], round(float(la), 5), round(float(lo), 5), (None if np.isnan(cg) else round(float(cg), 1)),
                       (None if np.isnan(sg) else round(float(sg), 1)), int(ag > 0)]
                      for c, la, lo, cg, sg, ag in zip(cds, lat_dr, lon_dr, cog, sog, age)] if console else [])
        if record and ships_w is not None:
            ship_rows.extend(zip([t] * len(cds), cds.tolist(), lat_dr.astype(np.float32), lon_dr.astype(np.float32),
                                 cog.astype(np.float32), sog.astype(np.float32), age.astype(np.int16)))
        # 페어링 대상: 이동 중(sog>1kt) 이거나 최근 hold초 안에 이동 중이었던 배 & COG 유효.
        # 배치(pairing.run_session)는 매 격자 sog>1kt 만 — 저속 표적의 sog 가 1kt 근처에서 흔들리면 쌍이 틱마다 깜빡이므로
        # 실시간 판정은 정지 유예를 둠(들어올 땐 즉시, 나갈 땐 hold초 뒤). --mov-hold 0 이면 배치와 같은 규칙.
        mov = np.array([s["mov"] for _, s in act], float)
        m = ((sog > SOG_MOVING) | (t - mov <= hold)) & ~np.isnan(cog) & ~np.isnan(sog)
        pairs_out = []
        if m.sum() >= 2:
            idx_m = np.flatnonzero(m)
            r = pair_slice(x[idx_m], y[idx_m], vx[idx_m], vy[idx_m], cog[idx_m], R_PAIR_M)
            if r is not None:
                i, j = idx_m[r["i"]], idx_m[r["j"]]
                n = len(i)
                interp = (age > 0).astype(float)
                gap = np.where(age <= 3, np.maximum(age, 3 - age), age)        # 앞뒤 실측 간격 근사
                slot = int(round(t / grid)); dist = abs(t - slot * grid); ri = slot % ring_n
                rowv = np.column_stack([r["rng_nm"], r["dcpa_nm"], r["tcpa_raw"], r["range_rate"], r["rel_speed"],
                                        r["brg_rel_ab"], r["hdg_rel_ab"], r["brg_rel_ba"], r["hdg_rel_ba"],
                                        sog[i], sog[j], cog[i], cog[j], interp[i], interp[j], np.maximum(gap[i], gap[j]),
                                        r["tcpa_valid"].astype(float)]).astype(np.float32)
                cand = []
                for q in range(n):
                    key = (cds[i[q]], cds[j[q]])
                    p = pairs.get(key)
                    if p is None:
                        p = pairs[key] = Pair(len(pair_keys), ring_n); pair_keys.append(f"{key[0]}|{key[1]}")
                        scope_cache[key] = is_target(key[0], specs) or is_target(key[1], specs)
                    if p.slot[ri] != slot or dist < p.dist[ri]:
                        p.ring[ri] = rowv[q]; p.slot[ri] = slot; p.dist[ri] = dist
                    if record and r["rng_nm"][q] < R_SESSION_NM and k - p.land_k >= a.land_every:
                        p.land = coast.cross(x[i[q]], y[i[q]], x[j[q]], y[j[q]]); p.land_k = k
                    cand.append((q, p, key))
                n_cand = len(cand)
                # 판정 후보: 6nm 안 + 양쪽 제원 + 관제대상 포함 + 이력 min_fill 이상 (리드 구간은 이력만 쌓음)
                want = np.arange(slot - T + 1, slot + 1)
                seqs, stats, meta, fills = [], [], [], {}
                for q, p, key in (cand if record else []):
                    if r["rng_nm"][q] >= R_SESSION_NM: continue
                    la_, lb_ = LOA.get(key[0], np.nan), LOA.get(key[1], np.nan)
                    if np.isnan(la_) or np.isnan(lb_) or not scope_cache[key]: continue
                    rid = want % ring_n
                    present = (p.slot[rid] == want)
                    fills[q] = float(present.mean())
                    if fills[q] < min_fill: continue
                    h = np.where(present[:, None], p.ring[rid], 0.0)            # (T, len(PC))
                    for d in (0, 1):
                        own_a = (d == 0)
                        ecm = int(r["ecm_ab"][q] if own_a else r["ecm_ba"][q]); bs = float(r["bsec_ab"][q] if own_a else r["bsec_ba"][q]); hs = float(r["hsec_ab"][q] if own_a else r["hsec_ba"][q])
                        lo_, lt_ = (la_, lb_) if own_a else (lb_, la_)
                        bo_, bt_ = (BEAM.get(key[0], np.nan), BEAM.get(key[1], np.nan)) if own_a else (BEAM.get(key[1], np.nan), BEAM.get(key[0], np.nan))
                        seqs.append(seq_of(h, present, own_a)); stats.append(static_of(ecm, bs, hs, lo_, lt_, bo_, bt_)); meta.append((q, d))
                pred = {}
                if seqs:
                    X = np.stack(seqs); S = np.stack(stats); n_pred_ticks += 1; n_scored += len(seqs)
                    sc = model.score(X, S)
                    for n_, (q, d) in enumerate(meta):
                        pred[(q, d)] = (float(sc[n_]), int(np.searchsorted(model.th, sc[n_])))
                # 출력 행 (6nm 안의 모든 쌍 — 판정 안 한 쌍은 r/g 가 NaN/-1)
                for q, p, key in (cand if record else []):
                    if r["rng_nm"][q] >= R_SESSION_NM: continue
                    g = int(round(t / grid)) * grid
                    yv, sid = LABEL.get((key[0], key[1], g), (-9, None))
                    p0 = pred.get((q, 0), (np.nan, -1)); p1 = pred.get((q, 1), (np.nan, -1))
                    sc_ = int(scope_cache[key])
                    if console:
                        pairs_out.append([codes_seen[key[0]], codes_seen[key[1]], max(yv, 0), p0[1], p1[1],
                                          round(float(r["dcpa_nm"][q]), 2), round(float(r["tcpa_min"][q]), 1), round(float(r["rng_nm"][q]), 2),
                                          ECM[int(r["ecm_ab"][q])], ECM[int(r["ecm_ba"][q])], p.idx, int(p.land), sc_])
                    rows.append((t, key[0], key[1], sid, yv, p0[0], p1[0], p0[1], p1[1],
                                 float(r["dcpa_nm"][q]), float(r["tcpa_raw"][q]), float(r["rng_nm"][q]), int(p.land), sc_,
                                 fills.get(q, np.nan), float(r["range_rate"][q]) / KT, float(r["rel_speed"][q]) / KT))   # 출력 표는 해사 단위(kt)
        if record and console:
            frames.append({"t": t, "ships": ships_out, "pairs": pairs_out})
        if k % FLUSH_TICKS == 0:
            flush(rows)
        if k % 1200 == 0:
            print(f"  틱 {k}/{len(all_ticks)}  {pd.Timestamp(t, unit='s')}  선박 {len(act)}  쌍(8nm) {n_cand}  경과 {time.time()-t0:.0f}s", flush=True)

    flush(rows); writer.close()
    if ships_w is not None:
        ships_w.close()
    el = time.time() - t0
    print(f"완료: 틱 {len(ticks)} (리드 포함 {len(all_ticks)})  판정 틱 {n_pred_ticks}  추론 {n_scored:,}  거부 {rej}  {el:.0f}s (틱당 {1000*el/len(all_ticks):.0f}ms)", flush=True)
    nz = max(n_rows, 1)
    print(f"6nm 안 쌍·틱 {n_rows:,}  판정 {n_judged:,} ({100*n_judged/nz:.1f}%)  범위 밖(관제대상 없음) {100*n_noscope/nz:.1f}%  "
          f"육지 교차 {100*n_land/nz:.1f}%  이력 부족 {100*n_short/nz:.1f}%")
    print(f"판정 표 저장 {pf}")
    if not console:
        return 0

    # ③ 콘솔 데이터 (틱별 프레임)
    zones = json.load(open(ROOT / "data/static/busan_vts_zones.json"))["zones"]
    pts = np.array([p for z in zones.values() for p in z["points"]])
    codes = [None] * len(codes_seen)
    for c, i in codes_seen.items(): codes[i] = c
    blob = {
        "session": a.session, "t0": ticks[0], "t1": ticks[-1], "tick_sec": a.tick, "n_ticks": len(ticks),
        "mode": f"스트리밍 · {a.tick}초 틱 · 외삽·이력 온라인 · 이력 {min_fill:.0%} 부터 판정 · 정지 유예 {a.mov_hold:.0f}초",
        "land_rule": f"공식 해안선(다리 제외) 선분 교차, 끝점 {coast.tol:.0f}m 무시, {a.land_every * a.tick}초마다 재판정",
        "pair_row": ["a", "b", "y", "g0", "g1", "dcpa", "tcpa", "rng", "ecm_ab", "ecm_ba", "pair", "land", "scope"],
        "bbox": [pts[:, 0].min() - 0.03, pts[:, 1].min() - 0.03, pts[:, 0].max() + 0.03, pts[:, 1].max() + 0.03],
        "zones": [{"key": k_, "label": v["label"], "points": v["points"]} for k_, v in zones.items()],
        "ships": [{"code": c, "loa": (None if np.isnan(LOA.get(c, np.nan)) else round(LOA[c], 1)), "type": STYPE.get(c),
                   "target": bool(is_target(c, specs))} for c in codes],
        "sids": pair_keys, "model": model.name, "th": model.th.tolist(), "frames": frames,
    }
    rawj = json.dumps(blob, ensure_ascii=False, separators=(",", ":"),
                      default=lambda o: None if (isinstance(o, float) and np.isnan(o)) else (int(o) if isinstance(o, np.integer) else float(o) if isinstance(o, np.floating) else str(o))).encode()
    (out_dir / f"console_blob_{a.session}{a.tag}.b64").write_text(base64.b64encode(gzip.compress(rawj, 9)).decode())
    (out_dir / f"console_summary_{a.session}{a.tag}.json").write_text(json.dumps({k_: v for k_, v in blob.items() if k_ not in ("frames", "ships", "sids")}, ensure_ascii=False))
    print(f"콘솔 blob {len(rawj)/1e6:.1f}MB (JSON) 저장 {out_dir}")
    return 0


def compare(a) -> int:
    """스트리밍 출력 vs 배치 예측 — 같은 쌍·같은 시각(배치 기준시각)에서 대조.

    배치 기준시각(10초 격자, 60초 stride)마다 스트리밍의 가장 가까운 틱(|Δ|≤2초)을 찾아 원출력 r 과
    등급을 비교합니다. 배치 행이 기준이므로 스트리밍이 판정하지 않은 쌍(이력 부족·제원 없음)은 미판정.
    """
    from vts.evaluate import alarm_rate, high_seen, miss_rate
    ds = Path(a.dataset); s = a.session
    pf = Path(a.out_dir) / f"stream_{s}_{a.tick}s{a.tag}.parquet"
    M = pd.read_parquet(ds / s / "meta.parquet"); M["session"] = s
    y = np.load(ds / s / "YTAU.npy")[:, 0]
    r = np.load(ROOT / "preds" / a.model / f"{s}_raw.npy").ravel()
    g = np.load(ROOT / "preds" / f"{a.model}_op" / f"{s}.npy").ravel()
    bt = M.assign(y=y, r=r, g=g)
    if a.start:
        ep0 = int(pd.Timestamp(a.start).timestamp()); ep1 = ep0 + int(a.hours * 3600)
        bt = bt[(bt.ep >= ep0) & (bt.ep < ep1)].copy(); win = f"창 {a.start} +{a.hours}h"
    else:
        win = "세션 전체"
    bt["ship_a"] = np.where(bt.dir == 0, bt.ship_own, bt.ship_tgt); bt["ship_b"] = np.where(bt.dir == 0, bt.ship_tgt, bt.ship_own)
    bt = bt.sort_values("ep")
    # 스트리밍 표는 세션 전체면 수천만 행 — 배치 표본에 있는 쌍만 DuckDB 로 걸러 읽습니다
    con = duckdb.connect(); con.execute("SET memory_limit='24GB'")
    con.register("_bp", bt[["ship_a", "ship_b"]].drop_duplicates())
    sim = con.execute(f"""SELECT s.ep, s.ship_a, s.ship_b, s.r0, s.r1, s.g0, s.g1, s.dcpa_nm, s.fill
                          FROM read_parquet('{pf}') s JOIN _bp b ON b.ship_a = s.ship_a AND b.ship_b = s.ship_b
                          ORDER BY s.ep""").df()
    m = pd.merge_asof(bt, sim.rename(columns={"ep": "ep_sim"}), left_on="ep", right_on="ep_sim",
                      by=["ship_a", "ship_b"], direction="nearest", tolerance=2, suffixes=("", "_s"))
    have = m.ep_sim.notna()
    print(f"배치 기준시각 행 {len(m):,} ({win})   스트리밍 매칭 {int(have.sum()):,} ({100*have.mean():.1f}%)")
    print(f"  매칭 안 됨 {int((~have).sum()):,}: 쌍이 스트리밍에서 6nm 안이 아니었거나 그 틱에 없음")
    mm = m[have].copy()
    r_s = np.where(mm.dir == 0, mm.r0, mm.r1).astype(float); g_s = np.where(mm.dir == 0, mm.g0, mm.g1).astype(float)
    r_b = mm.r.to_numpy(); g_b = mm.g.to_numpy().astype(int)
    judged = ~np.isnan(r_s)
    print(f"\n스트리밍 판정 있음 {int(judged.sum()):,}/{len(mm):,} ({100*judged.mean():.1f}%)  — 없음은 이력 부족·제원 결측·범위 밖")
    d = np.abs(r_b[judged] - r_s[judged])
    print(f"  |r_batch − r_stream|  중앙값 {np.median(d):.3f}  p90 {np.quantile(d, .9):.3f}  p99 {np.quantile(d, .99):.3f}  평균 {d.mean():.3f}")
    gj = g_s[judged].astype(int); gb = g_b[judged]
    print(f"  등급 일치 {100*(gb == gj).mean():.1f}%   (배치 경보(≥W) 중 스트리밍도 경보 {100*((gj > 0)[gb > 0]).mean():.1f}%,  "
          f"배치 평시 중 스트리밍 경보 {100*((gj > 0)[gb == 0]).mean():.1f}%)")
    print(pd.crosstab(pd.Series(gb, name="배치"), pd.Series(gj, name="스트리밍")).to_string())
    yy = mm.y.to_numpy(); meta = mm[["session", "sid", "dir", "ep"]].reset_index(drop=True)
    g_full = np.where(np.isnan(g_s), 0, g_s).astype(np.int8)
    print("\n같은 행에서 운용 지표 (스트리밍 미판정은 평시 취급)")
    for nm, gg in (("배치", g_b.astype(np.int8)), ("스트리밍", g_full)):
        a1 = alarm_rate(meta, yy, gg, 1); a2 = alarm_rate(meta, yy, gg, 2)
        print(f"  {nm:<5} 누락 {100*miss_rate(yy, gg):.1f}%  A잡음 {100*high_seen(yy, gg):.1f}%  W오경보 {a1['false_h']:.2f}/h  A오경보 {a2['false_h']:.2f}/h")
    big = mm[judged][np.abs(r_b[judged] - r_s[judged]) > 0.5]
    print(f"\n|Δr|>0.5 인 행 {len(big):,} ({100*len(big)/max(judged.sum(), 1):.2f}%)  — 현재 DCPA 중앙값 {big.dcpa_nm.median():.2f}nm, "
          f"라벨 분포 {big.y.value_counts(normalize=True).round(2).to_dict()}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="session_4")
    ap.add_argument("--start", default=None, help="창 시작(예: '2024-02-09 05:00', 원본 시각 = KST). 생략하면 세션 전체")
    ap.add_argument("--hours", type=float, default=7.0, help="창 길이(시간). --start 를 줄 때만")
    ap.add_argument("--tick", type=int, default=3)
    ap.add_argument("--lead-min", type=int, default=15, help="창 시작 전에 미리 밀어 넣을 분(이력 확보)")
    ap.add_argument("--model", default="tcn_B_actual", help="models/<이름> (best.pt + thresholds_op.json)")
    ap.add_argument("--dataset", default=str(ROOT / "data/dataset_actual"), help="학습셋 spec(피처·T·min_fill)과 --compare 의 배치 기준")
    ap.add_argument("--out-dir", default=str(ROOT / "reports/stream"))
    ap.add_argument("--tag", default="", help="출력 파일 이름 접미사")
    ap.add_argument("--land-every", type=int, default=5, help="육지 가로지름 재판정 간격(틱). 3초 틱이면 5 = 15초")
    ap.add_argument("--mov-hold", type=float, default=MOV_HOLD, help="정지 유예(초): 마지막으로 sog>1kt 였던 수신 후 이만큼은 계속 페어링 대상. 0 = 배치와 같은 규칙(매 틱 sog>1kt)")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--no-console", action="store_true", help="틱별 콘솔 프레임을 만들지 않음 (세션 전체를 돌릴 때 — 하루 300MB)")
    ap.add_argument("--ships", action="store_true", help="틱별 선박 위치(외삽 포함)를 ships_<세션>_<tick>s.parquet 에 저장 (평가 콘솔용)")
    ap.add_argument("--compare", action="store_true", help="이미 만든 판정 표를 배치 예측과 대조만")
    a = ap.parse_args()
    return compare(a) if a.compare else run(a)


if __name__ == "__main__":
    raise SystemExit(main())
