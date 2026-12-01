"""Unified cross-tactic experiments: phantom circuit reversals, 5-piece defended tactics,
cross-release FullThreats ablations, and shallow-search resolution horizons.
"""

import argparse
import csv
import gzip
import json
import random
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import batched
from multiprocessing import get_context
from pathlib import Path

import chess
import chess.engine
import numpy as np
import validate as v
from atlas.panels import raw
from cohorts import kings, orbit
from effects import batches, ci, delta
from expansion import bootstrap, child_fens, counts
from network import Network, credit
from study import check_native
from summarize import write
from tactical import FORK, drop_h2, load

KNIGHT_ATTACKS = np.array([int(x) for x in chess.BB_KNIGHT_ATTACKS], dtype="uint64")
PAWN_ATTACKS_WHITE = np.array(
    [int(x) for x in chess.BB_PAWN_ATTACKS[chess.WHITE]], dtype="uint64"
)
DEFENDERS = (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)


def init_all(root):
    v.init(root)
    v.tb.add_directory(root / "tb5")
    v.tb.add_directory(root / "manuscript/expansion/tables")


def held_orbit_set():
    groups = sorted({orbit(w, k) for w in range(64) for k in range(64)})
    return set(np.random.default_rng(96164).permutation(groups)[::2].tolist())


def fork_channels(root, out, net):
    with (out / "tactical-inputs.csv").open() as f:
        ids = [int(r["ft"]) for r in csv.DictReader(f) if int(r["black"]) == 2]
    disc = load(root, "discovery", 4, 2)
    act = np.zeros(2048)
    for r in batches(disc):
        raw_ft, _, _ = net.encode(r, 4, 2)
        act += np.abs(delta(raw_ft.clip(0, 127))).sum(0)
    used = set(ids)
    act_ctrl = []
    for u in ids:
        pool = np.array(
            [q for q in range(2048) if q // 1024 == u // 1024 and q not in used]
        )
        q = int(pool[np.argmin(np.abs(act[pool] - act[u]))])
        act_ctrl.append(q)
        used.add(q)
    return ids, act_ctrl


def eval_fork_interventions(net, rows, a, ids, act_ctrl, cohort_name):
    ks = kings(rows)
    out_rows = []
    for label, target in [("top8", ids), ("activity8", act_ctrl)]:
        for route, indices in [
            ("all", list(range(8))),
            ("fork014", FORK),
            ("complement", [2, 3, 5, 6, 7]),
        ]:
            nat_list, pat_list, shift_list = [], [], []
            for r in batches(rows):
                raw_ft, ps, _ = net.encode(r, a, 2)
                x = raw_ft.clip(0, 127)
                t = net.forward(raw_ft, ps)
                check_native(a, 2, r, t)
                dz = delta(x)[:, target] @ net.w1[:, target].T
                change = np.zeros_like(dz)
                change[:, indices] = dz[:, indices]
                alt = net.upper(t["z"] + np.stack([-change, change], axis=1), ps)
                left = alt["score"][:, 0] - t["score"][:, 1]
                right = t["score"][:, 0] - alt["score"][:, 1]
                nat_list.append(credit(delta(t["score"])))
                pat_list.append((credit(left) + credit(right)) / 2)
                shift_list.append((left + right) / 2 - delta(t["score"]))
            nat = np.concatenate(nat_list)
            pat = np.concatenate(pat_list)
            shift = np.concatenate(shift_list)
            loss = nat - pat
            lo, hi = ci(ks, loss)
            out_rows.append(
                {
                    "cohort": cohort_name,
                    "tactic": "knight_fork",
                    "white": a,
                    "black": 2,
                    "n": len(rows),
                    "king_orbits": len(set(ks)),
                    "feature_set": label,
                    "route": route,
                    "native": float(nat.mean()),
                    "patched": float(pat.mean()),
                    "loss": float(loss.mean()),
                    "gain": float(-loss.mean()),
                    "loss_lower": float(lo),
                    "loss_upper": float(hi),
                    "mean_score_shift": float(shift.mean()),
                    "h2_2_both_floor": "",
                }
            )
    return out_rows


def collect_phantom_forks(held_orbits):
    """Collect held-out KRvKN pinned-knight and king-blocked phantom forks, plus KQvKN real-vs-pinned forks."""
    v.state(4, 2, 0, 0, 0, 0)
    st42 = v.maps[4, 2]
    pin_seen = {}
    kblock_seen = {}
    for wk in range(64):
        if wk % 8 >= 4:
            continue
        for bk in range(64):
            if orbit(wk, bk) not in held_orbits:
                continue
            sub = st42[wk, bk]
            ys, xs = np.where((sub["v"] > 0) & (sub["w"] < 0))
            for y, x in zip(ys.tolist(), xs.tolist()):
                common_f = int(KNIGHT_ATTACKS[wk] & KNIGHT_ATTACKS[x] & KNIGHT_ATTACKS[y])
                if not common_f:
                    continue
                b = v.board(4, 2, wk, bk, y, x)
                is_pin = b.is_pinned(False, y)
                is_kblock = (not is_pin) and (common_f == (1 << bk))
                if not (is_pin or is_kblock):
                    continue
                for s in range(64):
                    if s in (wk, bk, y, x):
                        continue
                    p = chess.Board.empty()
                    for sq, pc, sd in ((wk, 6, True), (bk, 6, False), (y, 2, False), (s, 4, True)):
                        p.set_piece_at(sq, chess.Piece(pc, sd))
                    p.turn = True
                    if not p.is_valid() or p.is_check():
                        continue
                    m_pin = chess.Move(s, x)
                    if m_pin not in p.legal_moves or p.is_capture(m_pin) or p.gives_check(m_pin):
                        continue
                    for m2 in p.generate_legal_moves(from_mask=chess.BB_SQUARES[s]):
                        if p.is_capture(m2) or p.gives_check(m2):
                            continue
                        x2 = m2.to_square
                        if x2 in (y, x) or sub[y, x2]["v"] == 0:
                            continue
                        if (
                            sub[y, x2]["f"] == sub[y, x]["f"]
                            and sub[y, x2]["w"] == 0
                            and int(KNIGHT_ATTACKS[wk] & KNIGHT_ATTACKS[x2] & KNIGHT_ATTACKS[y]) == 0
                        ):
                            key = (wk, bk, y, x2, x)
                            target = pin_seen if is_pin else kblock_seen
                            if key not in target:
                                target[key] = [wk, bk, y, x2, x, s]

    pin_rows = np.array([pin_seen[k] for k in sorted(pin_seen)], dtype=int)
    kblock_rows = np.array([kblock_seen[k] for k in sorted(kblock_seen)], dtype=int)

    # One-per-parent deduplication: sample one deterministic drawing sibling x2 per (wk, bk, y, x_pinned)
    by_target = defaultdict(list)
    for row in pin_rows.tolist():
        by_target[tuple(row[:3]) + (row[4],)].append(row)
    rng = random.Random(20261201)
    pin_one_per_l = np.array(
        [rng.choice(by_target[k]) for k in sorted(by_target)], dtype=int
    )

    # KQvKN (a=5, b=2): both h and l have a geometric fork square; h allows real drawing fork (w==0), l pins knight (w<0)
    v.state(5, 2, 0, 0, 0, 0)
    st52 = v.maps[5, 2]
    q_seen = {}
    for wk in range(64):
        if wk % 8 >= 4:
            continue
        for bk in range(64):
            if orbit(wk, bk) not in held_orbits:
                continue
            sub = st52[wk, bk]
            ys = np.where((sub["v"] > 0).any(1))[0]
            for y in ys.tolist():
                xs = np.where(sub[y]["v"] > 0)[0]
                geom_xs = [
                    x
                    for x in xs.tolist()
                    if int(KNIGHT_ATTACKS[wk] & KNIGHT_ATTACKS[x] & KNIGHT_ATTACKS[y]) != 0
                ]
                if len(geom_xs) < 2:
                    continue
                real_draw = [x for x in geom_xs if sub[y, x]["w"] == 0]
                fake_win = [
                    x
                    for x in geom_xs
                    if sub[y, x]["w"] < 0 and v.board(5, 2, wk, bk, y, x).is_pinned(False, y)
                ]
                if not (real_draw and fake_win):
                    continue
                # Find a common legal Queen parent s for (x_h, x_l)
                for x_l in fake_win:
                    for s in range(64):
                        if s in (wk, bk, y, x_l):
                            continue
                        p = chess.Board.empty()
                        for sq, pc, sd in ((wk, 6, True), (bk, 6, False), (y, 2, False), (s, 5, True)):
                            p.set_piece_at(sq, chess.Piece(pc, sd))
                        p.turn = True
                        if not p.is_valid() or p.is_check():
                            continue
                        m_pin = chess.Move(s, x_l)
                        if m_pin not in p.legal_moves or p.is_capture(m_pin) or p.gives_check(m_pin):
                            continue
                        legal_dests = {
                            m.to_square
                            for m in p.generate_legal_moves(from_mask=chess.BB_SQUARES[s])
                            if not p.is_capture(m) and not p.gives_check(m)
                        }
                        for x_h in real_draw:
                            if x_h in legal_dests and x_h != x_l:
                                key = (wk, bk, y, x_h, x_l)
                                if key not in q_seen:
                                    q_seen[key] = [wk, bk, y, x_h, x_l, s]
    q_rows = np.array([q_seen[k] for k in sorted(q_seen)], dtype=int)
    return pin_rows, pin_one_per_l, kblock_rows, q_rows


def collect_phantom_skewers(held_orbits):
    """Collect held-out KBvKR pairs where White Bishop pins Black Rook (w<=0) despite a geometric skewer alignment, vs higher-WDL alternative."""
    v.state(3, 4, 0, 0, 0, 0)
    st34 = v.maps[3, 4]
    pin_seen = {}
    for wk in range(64):
        if wk % 8 >= 4:
            continue
        for bk in range(64):
            if orbit(wk, bk) not in held_orbits:
                continue
            sub = st34[wk, bk]
            ys, xs = np.where((sub["v"] > 0) & (sub["w"] <= 0))
            for y, x in zip(ys.tolist(), xs.tolist()):
                if not (wk // 8 == x // 8 or wk % 8 == x % 8):
                    continue
                if chess.between(wk, x) & ((1 << bk) | (1 << y)):
                    continue
                if not (chess.between(bk, x) & (1 << y)):
                    continue
                b = v.board(3, 4, wk, bk, y, x)
                if not b.is_pinned(False, y):
                    continue
                # Require a geometric rook-skewer check square c along ray x -> wk -> c reachable on rank/file from y
                df = (wk % 8 > x % 8) - (wk % 8 < x % 8)
                dr = (wk // 8 > x // 8) - (wk // 8 < x // 8)
                cf, cr = wk % 8 + df, wk // 8 + dr
                has_geom_skewer = False
                while 0 <= cf < 8 and 0 <= cr < 8:
                    c = cr * 8 + cf
                    if c == bk:
                        break
                    if (y // 8 == c // 8 or y % 8 == c % 8) and not (
                        chess.between(y, c) & ((1 << wk) | (1 << bk) | (1 << x))
                    ):
                        has_geom_skewer = True
                        break
                    if c == y:
                        break
                    cf += df
                    cr += dr
                if not has_geom_skewer:
                    continue
                for s in range(64):
                    if s in (wk, bk, y, x):
                        continue
                    p = chess.Board.empty()
                    for sq, pc, sd in ((wk, 6, True), (bk, 6, False), (y, 4, False), (s, 3, True)):
                        p.set_piece_at(sq, chess.Piece(pc, sd))
                    p.turn = True
                    if not p.is_valid() or p.is_check():
                        continue
                    m_pin = chess.Move(s, x)
                    if m_pin not in p.legal_moves or p.is_capture(m_pin) or p.gives_check(m_pin):
                        continue
                    for m2 in p.generate_legal_moves(from_mask=chess.BB_SQUARES[s]):
                        if p.is_capture(m2) or p.gives_check(m2):
                            continue
                        x2 = m2.to_square
                        if x2 in (y, x) or sub[y, x2]["v"] == 0:
                            continue
                        if sub[y, x2]["f"] == sub[y, x]["f"] and sub[y, x2]["w"] > sub[y, x]["w"]:
                            key = (wk, bk, y, x2, x)
                            if key not in pin_seen:
                                pin_seen[key] = [wk, bk, y, x2, x, s]
    return np.array([pin_seen[k] for k in sorted(pin_seen)], dtype=int)


def eval_skewer_cohort(net, rows, a, cohort_name):
    ks = kings(rows)
    nat_list, pat_list, h2_term_list, floor_list = [], [], [], []
    for r in batches(rows):
        raw_ft, ps, _ = net.encode(r, a, 4)
        t = net.forward(raw_ft, ps)
        check_native(a, 4, r, t)
        nat_list.append(credit(delta(t["score"])))
        pat_list.append(drop_h2(net, t, 2))
        h2_term_list.append(delta(t["h2"])[:, 2] * net.out[2] / 16)
        floor_list.append((t["h2"][:, :, 2] == 0).all(1))
    nat = np.concatenate(nat_list)
    pat = np.concatenate(pat_list)
    h2_term = np.concatenate(h2_term_list)
    floor = np.concatenate(floor_list)
    loss = nat - pat
    lo, hi = ci(ks, loss)
    return {
        "cohort": cohort_name,
        "tactic": "rook_skewer",
        "white": a,
        "black": 4,
        "n": len(rows),
        "king_orbits": len(set(ks)),
        "feature_set": "H2_unit_2",
        "route": "drop_h2_2",
        "native": float(nat.mean()),
        "patched": float(pat.mean()),
        "loss": float(loss.mean()),
        "gain": float(-loss.mean()),
        "loss_lower": float(lo),
        "loss_upper": float(hi),
        "mean_score_shift": float(-h2_term.mean()),
        "h2_2_both_floor": float(floor.mean()),
    }


def score_all_releases(root, fens, workers=10):
    """Score a flat list of child FENs across SF12, SF14.1, SF18 (release, big_scaled, big_raw, no_threats_raw)."""
    batches_fens = list(batched(fens, 1024))
    with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as pool:
        results = list(pool.map(_score_batch_worker, [(root, b) for b in batches_fens]))
    return np.concatenate(results, axis=0)


def _score_batch_worker(job):
    root, fens = job
    s12 = raw(root / "sf12/src/stockfish", fens, "scores")[:, 1]
    s14 = raw(root / "manuscript/expansion/classical/src/stockfish", fens, "scores")[:, 1]
    g18 = raw(root / "manuscript/expansion/modern/src/stockfish", fens, "gate18")
    r18_on = raw(root / "sf18/src/stockfish", fens, "raw18")
    r18_off = raw(root / "sf18/src/stockfish", fens, "raw18", knockout=True)
    # Columns: [sf12, sf141, sf18_release, sf18_big_scaled, used_small, sf18_big_raw, sf18_nothreats_raw, n_threats]
    return np.column_stack(
        [
            s12,
            s14,
            g18[:, 0],
            g18[:, 1],
            g18[:, 2],
            r18_on[:, :2].sum(axis=1),
            r18_off[:, :2].sum(axis=1),
            r18_on[:, 2],
        ]
    )


def has_pawn_defended_fork(board, wk, wp, x, y):
    common = int(KNIGHT_ATTACKS[wk] & KNIGHT_ATTACKS[x] & KNIGHT_ATTACKS[y])
    if not common:
        return False
    pdef = int(PAWN_ATTACKS_WHITE[wp])
    cand = common & pdef
    if not cand:
        return False
    for f in chess.SquareSet(cand):
        if board.piece_at(f) is not None:
            continue
        if chess.Move(y, f) in board.legal_moves:
            return True
    return False


def has_pawn_defended_skewer(board, wk, wp, x, y):
    if not (PAWN_ATTACKS_WHITE[wp] & (1 << x)):
        return False
    if not (wk // 8 == x // 8 or wk % 8 == x % 8):
        return False
    if chess.between(wk, x) & board.occupied:
        return False
    df = (wk % 8 > x % 8) - (wk % 8 < x % 8)
    dr = (wk // 8 > x // 8) - (wk // 8 < x // 8)
    cf, cr = wk % 8 + df, wk // 8 + dr
    while 0 <= cf < 8 and 0 <= cr < 8:
        c = cr * 8 + cf
        if board.piece_at(c) is not None:
            break
        m = chess.Move(y, c)
        if m in board.legal_moves and not (PAWN_ATTACKS_WHITE[wp] & (1 << c)):
            # Exclude immediate unguarded king capture Kx_check
            if chess.square_distance(c, wk) > 1 or chess.square_distance(c, board.king(chess.BLACK)) == 1:
                return True
        cf += df
        cr += dr
    return False


def _gen_5p_worker(job):
    kind, a, shard, valid_wk_wp, target_strict, max_attempts = job
    rng = random.Random(f"unified-5p-clean-{kind}-{a}-{shard}")
    records = []
    seen = set()
    attempts = 0
    cand_map = (
        {
            (wk, bk, wp): int(PAWN_ATTACKS_WHITE[wp]) & int(KNIGHT_ATTACKS[wk])
            for wk, bk, wp in valid_wk_wp
        }
        if kind == "fork"
        else None
    )
    enemy_pt = chess.KNIGHT if kind == "fork" else chess.ROOK
    while len(records) < target_strict and attempts < max_attempts:
        attempts += 1
        wk, bk, wp = rng.choice(valid_wk_wp)
        if kind == "fork":
            cand_f = cand_map[(wk, bk, wp)]
            y = rng.randrange(64)
            if y in (wk, bk, wp) or not (int(KNIGHT_ATTACKS[y]) & cand_f):
                continue
            s = rng.randrange(64)
            if s in (wk, bk, wp, y):
                continue
        else:
            y, s = rng.sample(range(64), 2)
            if y in (wk, bk, wp) or s in (wk, bk, wp):
                continue
        parent = chess.Board.empty()
        parent.set_piece_at(wk, chess.Piece(chess.KING, chess.WHITE))
        parent.set_piece_at(bk, chess.Piece(chess.KING, chess.BLACK))
        parent.set_piece_at(wp, chess.Piece(chess.PAWN, chess.WHITE))
        parent.set_piece_at(y, chess.Piece(enemy_pt, chess.BLACK))
        parent.set_piece_at(s, chess.Piece(a, chess.WHITE))
        parent.turn = chess.WHITE
        if not parent.is_valid() or parent.is_check():
            continue
        def_choices = []
        alt_choices = []
        for m in parent.generate_legal_moves(from_mask=chess.BB_SQUARES[s]):
            if parent.is_capture(m) or m.promotion:
                continue
            c = parent.copy(stack=False)
            c.push(m)
            if (
                c.is_check()
                or c.has_legal_en_passant()
                or not any(c.legal_moves)
                or any(c.generate_legal_captures())
            ):
                continue
            hit = (
                has_pawn_defended_fork(c, wk, wp, m.to_square, y)
                if kind == "fork"
                else has_pawn_defended_skewer(c, wk, wp, m.to_square, y)
            )
            if hit:
                def_choices.append((m.uci(), c))
            else:
                alt_choices.append((m.uci(), c))
        if not (def_choices and alt_choices):
            continue
        m1, c1 = rng.choice(def_choices)
        m2, c2 = rng.choice(alt_choices)
        key = (parent.board_fen(), tuple(sorted((m1, m2))))
        if key in seen:
            continue
        seen.add(key)
        # Child turn is BLACK: probe_wdl is already from Black's perspective!
        w1 = v.sign(v.tb.probe_wdl(c1))
        w2 = v.sign(v.tb.probe_wdl(c2))
        if w1 == w2:
            continue
        if w1 > w2:
            moves, wdl = [m1, m2], [w1, w2]
        else:
            moves, wdl = [m2, m1], [w2, w1]
        records.append(
            (key, (kind, a, orbit(wk, bk), parent.fen(), moves, wdl, int(w1 < w2)))
        )
    return records


def generate_5p_defended_cohorts(root, held_orbits):
    """Generate held-out capture-free 5-piece pawn-defended fork and skewer pairs BEFORE checking WDL."""
    held_wk_bk = [
        (wk, bk)
        for wk in range(64)
        if wk % 8 < 4
        for bk in range(64)
        if chess.square_distance(wk, bk) >= 2 and orbit(wk, bk) in held_orbits
    ]
    valid_fork = [
        (wk, bk, wp)
        for wk, bk in held_wk_bk
        for wp in range(8, 48)
        if wp not in (wk, bk) and (int(PAWN_ATTACKS_WHITE[wp]) & int(KNIGHT_ATTACKS[wk]))
    ]
    valid_skewer = []
    for wk, bk in held_wk_bk:
        for wp in range(8, 48):
            if wp in (wk, bk):
                continue
            if any(
                x not in (wk, bk) and (x // 8 == wk // 8 or x % 8 == wk % 8)
                for x in chess.SquareSet(int(PAWN_ATTACKS_WHITE[wp]))
            ):
                valid_skewer.append((wk, bk, wp))

    jobs = []
    for a in (chess.ROOK, chess.QUEEN):
        for shard in range(8):
            jobs.append(("fork", a, shard, valid_fork, 160, 260000))
    for a in (chess.BISHOP, chess.ROOK):
        for shard in range(8):
            jobs.append(("skewer", a, shard, valid_skewer, 160, 320000))

    with ProcessPoolExecutor(
        8, mp_context=get_context("fork"), initializer=init_all, initargs=(root,)
    ) as pool:
        chunks = list(pool.map(_gen_5p_worker, jobs))

    fork_records, skewer_records = [], []
    seen_fork, seen_skewer = set(), set()
    for chunk in chunks:
        for key, rec in chunk:
            if rec[0] == "fork":
                if key not in seen_fork:
                    seen_fork.add(key)
                    fork_records.append(rec)
            else:
                if key not in seen_skewer:
                    seen_skewer.add(key)
                    skewer_records.append(rec)
    return fork_records, skewer_records


def rows_4p_to_pairs(rows, a, b):
    pairs = []
    for wk, bk, y, h, l, s in rows.tolist():
        p = v.board(a, b, wk, bk, y, s)
        p.turn = True
        m1, m2 = chess.Move(s, h), chess.Move(s, l)
        assert m1 in p.legal_moves and m2 in p.legal_moves, (a, b, p.fen(), m1, m2)
        pairs.append((orbit(wk, bk), p.fen(), [m1.uci(), m2.uci()]))
    return pairs


def build_witnesses(root, out, pin_rows, fork_5p, skewer_5p):
    """Verify concrete FEN witnesses across all three tactical failure regimes."""
    witnesses = []

    def add_witness(tag, parent_fen, move_h, move_l, note):
        p = chess.Board(parent_fen)
        assert p.turn == chess.WHITE
        fens = []
        wdls = []
        for mv in (move_h, move_l):
            c = p.copy(stack=False)
            c.push_uci(mv)
            fens.append(c.fen())
            wdls.append(v.sign(v.tb.probe_wdl(c)))
        assert wdls[0] > wdls[1], (tag, wdls)
        sc = score_all_releases(root, fens, workers=1)
        # Columns: [sf12, sf141, sf18_release, sf18_big_scaled, used_small, sf18_big_raw, sf18_nothreats_raw, n_threats]
        witnesses.append(
            {
                "regime": tag,
                "parent_fen": parent_fen,
                "move_better_black": move_h,
                "move_worse_black": move_l,
                "black_wdl_h": wdls[0],
                "black_wdl_l": wdls[1],
                "sf12_h": int(sc[0, 0]),
                "sf12_l": int(sc[1, 0]),
                "sf141_h": int(sc[0, 1]),
                "sf141_l": int(sc[1, 1]),
                "sf18_rel_h": int(sc[0, 2]),
                "sf18_rel_l": int(sc[1, 2]),
                "sf18_big_raw_h": int(sc[0, 5]),
                "sf18_big_raw_l": int(sc[1, 5]),
                "sf18_nothreats_h": int(sc[0, 6]),
                "sf18_nothreats_l": int(sc[1, 6]),
                "threats_h": int(sc[0, 7]),
                "threats_l": int(sc[1, 7]),
                "note": note,
            }
        )

    # 1) Capture-promotion trap: Ka1, Qe1 vs Kb3, Pg2 -> Qf1 (...gxf1=Q#) vs Qe4 (draw)
    # Note: Black wins after Qf1 (black_wdl=+1), draws after Qe4 (black_wdl=0); NNUE favors Qf1 (gives Black -2403 vs +77)!
    add_witness(
        "capture_promotion_4p",
        "8/8/8/8/8/1k6/6p1/K3Q3 w - - 0 1",
        "e1f1",
        "e1e4",
        "Qf1 guards g1 but allows ...gxf1=Q# (Black wins); Qe4 draws",
    )
    # 2) Pinned-knight phantom fork: Ka1, Ra2 vs Kh3, Ne3 -> Ra6 (draw, black_wdl=0) vs Ra3 (wins by pinning Ne3, black_wdl=-1)
    p_pin = chess.Board("8/8/8/8/8/4n2k/R7/K7 w - - 0 1")
    add_witness(
        "pinned_phantom_fork_4p",
        p_pin.fen(),
        "a2a6",
        "a2a3",
        "Ra3 creates geometric fork square c2 with Ka1/Ne3 yet pins Ne3 to Kh3 and wins",
    )
    # 3) 5p counter-promotion race: Kg7, Nf2, Pe7 vs Ka5, Pg2 -> Nf2d3 (Black wins, black_wdl=+1) vs Nf2h1 (...gxh1=Q met by e8=Q draw, black_wdl=0)
    add_witness(
        "counter_promotion_5p",
        "8/4P1K1/8/k7/8/8/5Np1/8 w - - 0 1",
        "f2d3",
        "f2h1",
        "Nh1 permits ...gxh1=Q, refuted by e8=Q draw; Nd3 loses",
    )
    # 4) Find concrete 5p pawn-defended fork & skewer witnesses where SF18 FullThreats agrees/diverges
    if fork_5p:
        f_fens = [f for r in fork_5p[:200] for f in child_fens([None, None, None, None, r[3], r[4]])]
        f_sc = score_all_releases(root, f_fens, workers=4).reshape(-1, 2, 8)
        for r, sc in zip(fork_5p[:200], f_sc):
            if r[6] == 1 and (sc[0, 1] - sc[1, 1]) < 0 and abs((sc[0, 5] - sc[1, 5]) - (sc[0, 6] - sc[1, 6])) < 20:
                add_witness(
                    "pawn_defended_fork_5p",
                    r[3],
                    r[4][0],
                    r[4][1],
                    "White pawn defends empty fork square; invisible to FullThreats (& occupied)",
                )
                break
    if skewer_5p:
        s_fens = [f for r in skewer_5p[:200] for f in child_fens([None, None, None, None, r[3], r[4]])]
        s_sc = score_all_releases(root, s_fens, workers=4).reshape(-1, 2, 8)
        for r, sc in zip(skewer_5p[:200], s_sc):
            m_on = sc[0, 5] - sc[1, 5]
            m_off = sc[0, 6] - sc[1, 6]
            if r[6] == 1 and m_on > 0 and m_off <= 0:
                add_witness(
                    "pawn_defended_skewer_5p",
                    r[3],
                    r[4][0],
                    r[4][1],
                    "White pawn defends occupied skewered piece; FullThreats detects defense",
                )
                break

    write(out / "unified-phantom-witnesses.csv", witnesses)


def stage_circuits(root, out):
    net = Network(root)
    held_orbits = held_orbit_set()
    fork_ids, act_ctrl = fork_channels(root, out, net)
    pin_rows, pin_one_per_l, kblock_rows, q_rows = collect_phantom_forks(held_orbits)
    skewer_pin_rows = collect_phantom_skewers(held_orbits)

    true_fork = np.load(root / "manuscript/transfer-4-2.npz")
    true_fork_rows = true_fork["rows"][true_fork["mask"]]
    true_skewer = np.load(root / "manuscript/transfer-3-4.npz")
    true_skewer_rows = true_skewer["rows"][true_skewer["mask"]]

    results = []
    for cname, rows, a in [
        ("true_rook_fork_4p", true_fork_rows, 4),
        ("pinned_phantom_fork_4p", pin_rows, 4),
        ("pinned_phantom_fork_4p_1per_l", pin_one_per_l, 4),
        ("king_blocked_fork_4p", kblock_rows, 4),
        ("queen_real_vs_pinned_fork_4p", q_rows, 5),
    ]:
        if len(rows):
            results.extend(eval_fork_interventions(net, rows, a, fork_ids, act_ctrl, cname))

    for cname, rows, a in [
        ("true_bishop_skewer_4p", true_skewer_rows, 3),
        ("pinned_rook_4p", skewer_pin_rows, 3),
    ]:
        if len(rows):
            results.append(eval_skewer_cohort(net, rows, a, cname))

    write(out / "unified-phantom-circuits.csv", results)

    # Save deterministic cache for releases & search stages
    fork_5p, skewer_5p = generate_5p_defended_cohorts(root, held_orbits)
    cache = {
        "pin_one_per_l": pin_one_per_l.tolist(),
        "skewer_pin": skewer_pin_rows.tolist(),
        "fork_5p": fork_5p,
        "skewer_5p": skewer_5p,
    }
    cache_path = root / "manuscript/unified_cache.json.gz"
    with gzip.open(cache_path, "wt") as f:
        json.dump(cache, f)

    build_witnesses(root, out, pin_one_per_l, fork_5p, skewer_5p)
    print(
        f"circuits done: pin_all={len(pin_rows)}, pin_1per_l={len(pin_one_per_l)}, "
        f"kblock={len(kblock_rows)}, q_real_vs_pin={len(q_rows)}, "
        f"skewer_pin={len(skewer_pin_rows)}, fork_5p={len(fork_5p)}, skewer_5p={len(skewer_5p)}",
        flush=True,
    )


def _direct_capture_worker(job):
    a, rr = job
    wk, bk, y, h, l = map(int, rr[:5])
    for x, want_dc in ((h, False), (l, True)):
        b = v.board(a, 4, wk, bk, y, x)
        values = []
        for m in list(b.legal_moves):
            direct = m.to_square == x
            skewer = (
                m.from_square == y
                and bool(chess.between(m.to_square, x) & chess.BB_SQUARES[wk])
                and b.gives_check(m)
            )
            b.push(m)
            values.append((-v.sign(v.tb.probe_wdl(b)), direct, skewer))
            b.pop()
        ordinary = max(z[0] for z in values)
        dc_rest = max((z[0] for z in values if not z[1]), default=ordinary)
        sk_rest = max((z[0] for z in values if not z[2]), default=ordinary)
        if x == h:
            h_ord, h_dc, h_sk = ordinary, dc_rest, sk_rest
        else:
            l_ord, l_dc, l_sk = ordinary, dc_rest, sk_rest
    assert h_ord > l_ord
    # Pure direct-capture decisive without skewer interference
    if (h_dc <= l_dc) and (h_sk > l_sk):
        return list(rr[:6])
    return None


def collect_1ply_direct_captures(root, held_orbits):
    rows = []
    with ProcessPoolExecutor(
        8, mp_context=get_context("fork"), initializer=init_all, initargs=(root,)
    ) as pool:
        for a in (2, 3, 4):
            raw_rows = np.loadtxt(root / f"manuscript/rewriting/open-{a}.txt", dtype="i8")
            avail = raw_rows[np.isin(kings(raw_rows), list(held_orbits))]
            rng = np.random.default_rng(202612 + a)
            pick = avail[rng.choice(len(avail), min(4000, len(avail)), replace=False)]
            res = list(pool.map(_direct_capture_worker, [(a, r) for r in pick.tolist()], chunksize=80))
            kept = [r for r in res if r is not None][:1500]
            rows.extend(rows_4p_to_pairs(np.array(kept, dtype=int), a, 4))
    return rows


def collect_2ply_straight_promo(root):
    from promotion_errors import labels as promo_labels

    pairs = []
    with ProcessPoolExecutor(
        8, mp_context=get_context("fork"), initializer=init_all, initargs=(root,)
    ) as pool:
        for a in (2, 3, 4, 5):
            d = np.load(root / f"manuscript/validation-{a}-1.npz")
            sel = d["rows"][d["mask"]]
            vals = np.array(
                list(pool.map(promo_labels, [(a, r) for r in sel.tolist()], chunksize=80)),
                bool,
            )
            straight_only = sel[vals[:, 1] & ~vals[:, 0]]
            pairs.extend(rows_4p_to_pairs(straight_only, a, 1))
    # Deterministic subsample to keep evaluation crisp if > 4000? Wait: 11k is ~10s, let's keep ALL!
    return pairs


def stage_releases(root, out):
    held_orbits = held_orbit_set()
    cache_path = root / "manuscript/unified_cache.json.gz"
    with gzip.open(cache_path, "rt") as f:
        cache = json.load(f)

    cohorts = {}
    cohorts["1ply_direct_capture_4p"] = ("1-ply occupied", collect_1ply_direct_captures(root, held_orbits))

    # Load expansion pairs for 4p capture promo, 5p/6p adverse counter promo
    exp_work = root / "manuscript/expansion"
    with gzip.open(exp_work / "pairs.jsonl.gz", "rt") as f:
        exp_records = list(map(json.loads, f))
    exp_scores = np.load(exp_work / "scores.npz")["scores"]
    # Note: let's re-score 4p_enriched/5p_adverse/6p_adverse or verify alignment!
    # Actually let's extract pairs oriented (high_black, low_black) directly!
    def extract_exp(panel_name, sign_want):
        out_pairs = []
        for row in exp_records:
            panel, cell, a, grp, fen, moves, wdl, flags = row
            if panel != panel_name:
                continue
            s0, s1 = v.sign(wdl[0]), v.sign(wdl[1])
            if s0 == s1:
                continue
            if s0 < s1:
                moves = moves[::-1]
                flags = flags[::-1]
            # Now moves[0] is higher Black WDL. flags[i][1] is surviving_capture_promo!
            opt_diff = flags[0][1] - flags[1][1]
            if (sign_want > 0 and opt_diff > 0) or (sign_want < 0 and opt_diff < 0):
                out_pairs.append((grp, fen, moves))
        return out_pairs

    cohorts["1ply_capture_promo_4p"] = ("1-ply occupied", extract_exp("4p_enriched", +1))
    cohorts["1ply_pinned_phantom_fork_4p"] = (
        "1-ply occupied",
        rows_4p_to_pairs(np.array(cache["pin_one_per_l"], dtype=int), 4, 2),
    )
    cohorts["2ply_pawn_defended_skewer_5p"] = (
        "2-ply empty",
        [(r[2], r[3], r[4]) for r in cache["skewer_5p"] if r[6] == 1],
    )
    cohorts["2ply_pawn_defended_skewer_5p_all"] = (
        "2-ply empty",
        [(r[2], r[3], r[4]) for r in cache["skewer_5p"]],
    )
    cohorts["2ply_straight_promo_4p"] = ("2-ply empty", collect_2ply_straight_promo(root))

    d34 = np.load(root / "manuscript/transfer-3-4.npz")
    cohorts["2ply_bishop_skewer_4p"] = (
        "2-ply empty",
        rows_4p_to_pairs(d34["rows"][d34["mask"]], 3, 4),
    )
    d54 = np.load(root / "manuscript/transfer-5-4.npz")
    cohorts["2ply_queen_skewer_4p"] = (
        "2-ply empty",
        rows_4p_to_pairs(d54["rows"][d54["mask"]], 5, 4),
    )
    d42 = np.load(root / "manuscript/transfer-4-2.npz")
    cohorts["2ply_rook_fork_4p"] = (
        "2-ply empty",
        rows_4p_to_pairs(d42["rows"][d42["mask"]], 4, 2),
    )
    cohorts["2ply_pawn_defended_fork_5p"] = (
        "2-ply empty",
        [(r[2], r[3], r[4]) for r in cache["fork_5p"] if r[6] == 1],
    )
    cohorts["2ply_pawn_defended_fork_5p_all"] = (
        "2-ply empty",
        [(r[2], r[3], r[4]) for r in cache["fork_5p"]],
    )
    cohorts["2ply_counter_promo_5p"] = ("Multi-ply race", extract_exp("5p_enriched", -1))
    cohorts["2ply_counter_promo_6p"] = ("Multi-ply race", extract_exp("6p_enriched", -1))

    # Flatten all child FENs for batched scoring across all 5 evaluators
    all_fens = []
    slices = {}
    for cname, (_, pairs) in cohorts.items():
        start = len(all_fens) // 2
        for _, fen, moves in pairs:
            all_fens.extend(child_fens([None, None, None, None, fen, moves]))
        slices[cname] = (start, len(all_fens) // 2)

    print(f"Scoring {len(all_fens)//2} pairs ({len(all_fens)} FENs) across all evaluators...", flush=True)
    sc = score_all_releases(root, all_fens, workers=10).reshape(-1, 2, 8)

    # Sanity check: compare raw18_on vs sf18_big_scaled ordering agreement!
    raw_c = credit(sc[:, 0, 5] - sc[:, 1, 5])
    scl_c = credit(sc[:, 0, 3] - sc[:, 1, 3])
    disagree = float((raw_c != scl_c).mean())
    print(f"Sanity check: SF18_Big_Raw vs SF18_Big_Scaled ordering disagreement = {disagree:.4%}", flush=True)

    rows = []
    # Also save deterministic search subset indices
    search_samples = {}
    rng = np.random.default_rng(20261201)

    for cname, (regime, pairs) in cohorts.items():
        s, e = slices[cname]
        sub = sc[s:e]
        groups = np.array([p[0] for p in pairs])
        # Margins: h - l (child 0 is better for Black!)
        m12 = sub[:, 0, 0] - sub[:, 1, 0]
        m14 = sub[:, 0, 1] - sub[:, 1, 1]
        m18_rel = sub[:, 0, 2] - sub[:, 1, 2]
        m18_big_scl = sub[:, 0, 3] - sub[:, 1, 3]
        m18_big_raw = sub[:, 0, 5] - sub[:, 1, 5]
        m18_nothr = sub[:, 0, 6] - sub[:, 1, 6]

        c12 = credit(m12)
        c14 = credit(m14)
        c18_rel = credit(m18_rel)
        c18_big_scl = credit(m18_big_scl)
        c18_big_raw = credit(m18_big_raw)
        c18_nothr = credit(m18_nothr)

        t_lo, t_hi = bootstrap(groups, c18_big_raw - c18_nothr)
        s_lo, s_hi = bootstrap(groups, c18_big_scl - c18_rel)
        cg_lo, cg_hi = bootstrap(groups, c18_big_raw - c14)
        rows.append(
            {
                "cohort": cname,
                "regime": regime,
                "n": len(pairs),
                "king_orbits": len(np.unique(groups)),
                "sf12": float(c12.mean()),
                "sf141": float(c14.mean()),
                "sf18_release": float(c18_rel.mean()),
                "sf18_big_scaled": float(c18_big_scl.mean()),
                "sf18_big_raw": float(c18_big_raw.mean()),
                "sf18_nothreats_raw": float(c18_nothr.mean()),
                "cross_gen_gain": float((c18_big_raw - c14).mean()),
                "cross_gen_lower": float(cg_lo),
                "cross_gen_upper": float(cg_hi),
                "threats_gain": float((c18_big_raw - c18_nothr).mean()),
                "threats_lower": float(t_lo),
                "threats_upper": float(t_hi),
                "selector_gain": float((c18_big_scl - c18_rel).mean()),
                "selector_lower": float(s_lo),
                "selector_upper": float(s_hi),
                "used_small_frac": float(sub[:, :, 4].any(axis=1).mean()),
                "mean_threats_count": float(sub[:, :, 7].mean()),
            }
        )
        if cname in (
            "2ply_bishop_skewer_4p",
            "2ply_rook_fork_4p",
            "1ply_pinned_phantom_fork_4p",
            "2ply_pawn_defended_fork_5p",
            "2ply_pawn_defended_skewer_5p",
        ):
            ix = rng.permutation(len(pairs))[:384]
            search_samples[cname] = [
                {
                    "group": int(pairs[i][0]),
                    "fen": pairs[i][1],
                    "moves": pairs[i][2],
                    "static_sf12": float(c12[i]),
                    "static_sf141": float(c14[i]),
                    "static_sf18": float(c18_rel[i]),
                }
                for i in ix
            ]

    write(out / "unified-cross-release.csv", rows)
    with gzip.open(root / "manuscript/unified_search_samples.json.gz", "wt") as f:
        json.dump(search_samples, f)
    print("releases done.", flush=True)


def _search_worker(job):
    root, release, items = job
    depths = (1, 2, 4, 8)
    exe = root / release / "src/stockfish"
    out = []
    with chess.engine.SimpleEngine.popen_uci(exe) as engine:
        engine.configure({"Threads": 1, "Hash": 8, "SyzygyProbeLimit": 0})
        for idx, item in items:
            board = chess.Board(item["fen"])
            board.halfmove_clock = 0
            first, second = [chess.Move.from_uci(m) for m in item["moves"]]
            assert board.is_legal(first) and board.is_legal(second)
            scores = []
            for depth in depths:
                res = engine.analyse(
                    board,
                    chess.engine.Limit(depth=depth),
                    multipv=2,
                    game=object(),
                    root_moves=[first, second],
                )
                ms = {r["pv"][0]: r["score"].white().score(mate_score=100_000) for r in res}
                assert set(ms) == {first, second}
                assert all(r.get("tbhits", 0) == 0 for r in res)
                assert all(r["depth"] == depth for r in res)
                # Black's ordering: second - first (since child 0 has higher Black WDL, White wants second > first -> wait: let's check!)
                # Child 0 is first (higher Black WDL), child 1 is second (lower Black WDL).
                # Wait: White score is -Black score. Higher Black WDL means LOWER White score for first, HIGHER White score for second!
                # So move_scores[second] - move_scores[first] > 0 iff engine assigns higher Black preference to first!
                scores.append(ms[second] - ms[first])
            out.append((idx, scores))
    return out


def stage_search(root, out):
    with gzip.open(root / "manuscript/unified_search_samples.json.gz", "rt") as f:
        search_samples = json.load(f)

    flat = []
    for cname, items in search_samples.items():
        for k, it in enumerate(items):
            flat.append((cname, k, it))

    binaries = [("SF12", "clean-sf12"), ("SF14.1", "clean-sf141"), ("SF18", "clean-sf18")]
    depths = (1, 2, 4, 8)
    jobs = [
        (root, bin_name, batch)
        for _, bin_name in binaries
        for batch in batched(((i, x[2]) for i, x in enumerate(flat)), 96)
    ]
    print(f"Running UCI shallow search on {len(flat)} pairs across 3 engines...", flush=True)
    with ProcessPoolExecutor(12, mp_context=get_context("fork")) as pool:
        res_all = list(pool.map(_search_worker, jobs))

    scores = {rel: np.zeros((len(flat), 4), dtype=int) for rel, _ in binaries}
    rel_map = {b: r for r, b in binaries}
    for (_, bname, _), chunk in zip(jobs, res_all):
        rel = rel_map[bname]
        for idx, vals in chunk:
            scores[rel][idx] = vals

    rows = []
    offset = 0
    for cname, items in search_samples.items():
        n = len(items)
        groups = np.array([it["group"] for it in items])
        for rel, _ in binaries:
            key = {"SF12": "static_sf12", "SF14.1": "static_sf141", "SF18": "static_sf18"}[rel]
            x = np.array([it[key] for it in items])
            for j, depth in enumerate(depths):
                y = credit(scores[rel][offset : offset + n, j])
                stat = counts(groups, x, y, np.ones(n, bool))
                rows.append(
                    {
                        "cohort": cname,
                        "release": rel,
                        "depth": depth,
                        "n": stat["n"],
                        "clusters": stat["clusters"],
                        "static_credit": stat["credit"],
                        "search_credit": stat["adjusted"],
                        "gain": stat["gain"],
                        "lower": stat["lower"],
                        "upper": stat["upper"],
                        "rescued": stat["rescued"],
                        "harmed": stat["harmed"],
                    }
                )
        offset += n

    # Merge the already-computed expansion-search rows for 4p capture promo and 5p/6p adverse counter promo
    exp_map = {
        ("4p_enriched", "favorable"): "1ply_capture_promo_4p",
        ("5p_enriched", "adverse"): "2ply_counter_promo_5p",
        ("6p_enriched", "adverse"): "2ply_counter_promo_6p",
    }
    with (out / "expansion-search.csv").open() as f:
        for r in csv.DictReader(f):
            key = (r["panel"], r["stratum"])
            if key in exp_map:
                rows.append(
                    {
                        "cohort": exp_map[key],
                        "release": r["release"],
                        "depth": int(r["depth"]),
                        "n": int(r["n"]),
                        "clusters": int(r["clusters"]),
                        "static_credit": float(r["credit"]),
                        "search_credit": float(r["adjusted"]),
                        "gain": float(r["gain"]),
                        "lower": float(r["lower"]),
                        "upper": float(r["upper"]),
                        "rescued": int(r["rescued"]),
                        "harmed": int(r["harmed"]),
                    }
                )

    write(out / "unified-search-horizons.csv", rows)
    print("search done.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("step", choices=["circuits", "releases", "search"])
    args = parser.parse_args()
    root = args.root.resolve()
    init_all(root)
    if args.step == "circuits":
        stage_circuits(root, args.results)
    elif args.step == "releases":
        stage_releases(root, args.results)
    elif args.step == "search":
        stage_search(root, args.results)


if __name__ == "__main__":
    main()
