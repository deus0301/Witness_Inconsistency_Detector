"""Does comparing claims across cluster boundaries recover contradictions clustering loses?

    python -m evaluation.recall_eval      # needs outputs/results/pair_predictions_*.csv.gz
                                          # (python -m evaluation.validity writes them)

Uses the saved NLI scores of the labelled PHEME RTE pairs, so no NLI model is run. For each
event the rumour source tweets are embedded and clustered as in the pipeline view; a labelled
pair counts as *compared* if both tweets share a cluster, or if the pair is among the extra
cross-cluster candidates (pipeline/disagreement.py: each claim with its k most similar claims
in other clusters, cosine >= s). A pair is *found* if it is compared and its NLI score reaches
the operating threshold.

Reports, for a grid of (k, s):
* contradiction precision / recall / F1 of the pipeline, for the zero-shot model (min rule,
  0.9) and the fine-tuned fold models (each at its validation-chosen operating point);
* the cost: extra pairs scored, as a share of the in-cluster pairs.

The default setting is chosen without looking at the test event: leave-one-event-out over the
four events, picking on the other three the setting with the best zero-shot F1 whose extra cost
is at most ``max_extra_cost`` of the in-cluster pairs. The pooled held-out result of that
procedure is reported, with story-group bootstrap intervals against no extra pairs.
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from typing import Any, Sequence

import numpy as np

from clustering.cluster import cluster_from_config
from clustering.embed import build_embedder
from data.pheme import load_event_from_config
from evaluation.checks_eval import read_predictions
from evaluation.experiments import results_dir, write_json
from evaluation.validity import _prf, group_bootstrap
from nli_scoring.scorer import C, aggregate_directions
from pipeline.config import fix_console_encoding, load_config
from pipeline.disagreement import cross_cluster_pairs

RESULTS_FILE = "recall_results.json"
GRID_K = (0, 5, 20, 40)
GRID_SIM = (0.3, 0.5, 0.7, 0.8)


def event_candidates(cfg: dict, event: str, embedder) -> dict[str, Any]:
    """Cluster an event's rumour tweets; return tweet index, labels and per-(k, s) extra pairs."""
    nodedup = dict(cfg, data=dict(cfg["data"], dedup=False, max_claims_per_event=None))
    claims = load_event_from_config(nodedup, event, rumours_only=True)
    index = {c.claim_id.split(":", 1)[1]: i for i, c in enumerate(claims)}
    emb = embedder.encode([c.text for c in claims])
    labels = cluster_from_config(emb, cfg, cfg["clustering"]["algorithm"])
    sizes = [int((labels == c).sum()) for c in set(labels.tolist()) if c >= 0]
    in_cluster = sum(n * (n - 1) // 2 for n in sizes)
    extra = {}
    for k in GRID_K:
        for s in GRID_SIM:
            if k == 0 and s != GRID_SIM[0]:
                continue
            extra[(k, s)] = set(cross_cluster_pairs(emb, labels, claims, k, s))
    return {"index": index, "labels": labels, "in_cluster_pairs": in_cluster, "extra": extra}


def compared_mask(rows: Sequence[dict[str, str]], cand: dict[str, dict], key: tuple[int, float]) -> np.ndarray:
    out = np.zeros(len(rows), dtype=bool)
    for n, r in enumerate(rows):
        c = cand.get(r["event"])
        if c is None:
            continue
        i, j = c["index"].get(r["tweet_a"]), c["index"].get(r["tweet_b"])
        if i is None or j is None:
            continue
        same = c["labels"][i] >= 0 and c["labels"][i] == c["labels"][j]
        out[n] = same or (min(i, j), max(i, j)) in c["extra"][key]
    return out


def run(cfg: dict, max_extra_cost: float = 0.5, n_boot: int = 1000) -> dict[str, Any]:
    res = results_dir(cfg)
    rows, fwd, back = read_predictions(res / "pair_predictions_zero_shot.csv.gz", "zero_shot")
    zs_flag = aggregate_directions(fwd, back, cfg["nli"]["aggregation"])[:, C] >= cfg["disagreement"]["contradiction_threshold"]
    y = np.array([r["label"] == "contradiction" for r in rows])
    events = sorted({r["event"] for r in rows})
    embedder = build_embedder(cfg)
    cand = {e: event_candidates(cfg, e, embedder) for e in events}
    keys = sorted(cand[events[0]]["extra"])

    # fine-tuned: every pair scored by its own fold model at the fold's operating point
    ft = json.loads((res / "finetune_results.json").read_text(encoding="utf-8"))
    ft_rows, ft_flag = [], []
    for held_out, fold in ft["folds"].items():
        frows, ffwd, fback = read_predictions(res / f"pair_predictions_fold_{held_out}.csv.gz", "finetuned")
        s = fold["settings"]["finetuned_best_f1"]
        ft_rows += frows
        ft_flag.append(aggregate_directions(ffwd, fback, s["aggregation"])[:, C] >= s["threshold"])
    ft_flag = np.concatenate(ft_flag)
    ft_y = np.array([r["label"] == "contradiction" for r in ft_rows])

    grid = []
    for key in keys:
        m = compared_mask(rows, cand, key)
        fm = compared_mask(ft_rows, cand, key)
        extra = sum(len(cand[e]["extra"][key]) for e in events)
        base = sum(cand[e]["in_cluster_pairs"] for e in events)
        per_event = {}
        for e in events:
            sel = np.array([r["event"] == e for r in rows])
            p, r_, f = _prf(y[sel], (zs_flag & m)[sel])
            per_event[e] = {"f1": f, "extra_cost": len(cand[e]["extra"][key]) / max(1, cand[e]["in_cluster_pairs"])}
        zp, zr, zf = _prf(y, zs_flag & m)
        fp, fr, ff = _prf(ft_y, ft_flag & fm)
        grid.append({"k": key[0], "min_similarity": key[1], "extra_pairs": extra, "in_cluster_pairs": base,
                     "extra_cost": extra / base, "contradictions_compared": float(m[y].mean()),
                     "zero_shot": {"precision": zp, "recall": zr, "f1": zf},
                     "finetuned": {"precision": fp, "recall": fr, "f1": ff},
                     "per_event": per_event})
        print(f"[recall] k={key[0]:>2} s={key[1]:.1f}: extra pairs {extra:>6} (+{extra / base:5.1%}), "
              f"contradictions compared {m[y].mean():.3f} | zero-shot P {zp:.3f} R {zr:.3f} F1 {zf:.3f} | "
              f"fine-tuned P {fp:.3f} R {fr:.3f} F1 {ff:.3f}", flush=True)

    # leave-one-event-out choice of (k, s), scored on the held-out event
    chosen = {}
    zs_sel = np.zeros(len(rows), dtype=bool)
    ft_sel = np.zeros(len(ft_rows), dtype=bool)
    for held_out in events:
        others = [e for e in events if e != held_out]

        def score(g):
            sel = np.array([r["event"] in others for r in rows])
            m = compared_mask(rows, cand, (g["k"], g["min_similarity"]))
            cost = sum(len(cand[e]["extra"][(g["k"], g["min_similarity"])]) for e in others) / \
                max(1, sum(cand[e]["in_cluster_pairs"] for e in others))
            f = _prf(y[sel], (zs_flag & m)[sel])[2]
            return (f if cost <= max_extra_cost else -1.0, -cost)

        best = max(grid, key=score)
        key = (best["k"], best["min_similarity"])
        chosen[held_out] = {"k": key[0], "min_similarity": key[1]}
        ev = np.array([r["event"] == held_out for r in rows])
        zs_sel |= ev & compared_mask(rows, cand, key)
        fev = np.array([r["event"] == held_out for r in ft_rows])
        ft_sel |= fev & compared_mask(ft_rows, cand, key)
    zs_base = compared_mask(rows, cand, (0, GRID_SIM[0]))
    ft_base = compared_mask(ft_rows, cand, (0, GRID_SIM[0]))
    groups = [r["story_group"] for r in rows]
    boot_zs = group_bootstrap(y, groups, [r["event"] for r in rows],
                              {"clusters_only": (zs_flag & zs_base, None), "with_cross_cluster": (zs_flag & zs_sel, None)},
                              [("with_cross_cluster", "clusters_only")], n_boot, cfg["seed"])
    boot_ft = group_bootstrap(ft_y, [r["story_group"] for r in ft_rows], [r["event"] for r in ft_rows],
                              {"clusters_only": (ft_flag & ft_base, None), "with_cross_cluster": (ft_flag & ft_sel, None)},
                              [("with_cross_cluster", "clusters_only")], n_boot, cfg["seed"])
    out = {"algorithm": cfg["clustering"]["algorithm"], "max_extra_cost": max_extra_cost, "grid": grid,
           "loeo_choice": chosen, "loeo_zero_shot": boot_zs, "loeo_finetuned": boot_ft,
           "nli_only_reference": {"zero_shot": dict(zip(("precision", "recall", "f1"), _prf(y, zs_flag))),
                                  "finetuned": dict(zip(("precision", "recall", "f1"), _prf(ft_y, ft_flag)))}}
    write_json(out, res / RESULTS_FILE)
    return out


def main(argv: Sequence[str] | None = None) -> None:
    fix_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--max-extra-cost", type=float, default=0.5,
                        help="largest share of extra pairs (vs in-cluster pairs) the choice may use")
    args = parser.parse_args(argv)
    cfg = load_config()
    out = run(cfg, args.max_extra_cost)
    print("\nleave-one-event-out choice:", out["loeo_choice"])
    for name in ("loeo_zero_shot", "loeo_finetuned"):
        b = out[name]
        print(f"\n{name}:")
        for k in ("precision", "recall", "f1"):
            a, w, d = b["systems"]["clusters_only"][k], b["systems"]["with_cross_cluster"][k], \
                b["deltas"]["with_cross_cluster - clusters_only"][k]
            print(f"  {k:9s} clusters only {a['value']:.3f} -> with cross-cluster {w['value']:.3f}  "
                  f"delta {d['value']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]")
    print("  NLI on every pair (reference):", {m: {k: round(v, 3) for k, v in r.items()}
                                              for m, r in out["nli_only_reference"].items()})


if __name__ == "__main__":
    main()
