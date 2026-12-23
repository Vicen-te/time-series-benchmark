"""Does the LSTM's advantage over persistence survive a change of seed?

Trains the same LSTM once per seed, scores every run on the same test window
and writes one row per seed next to the tables of that horizon.

Usage
-----
    python scripts/seed_sweep.py                       # 24 h, seeds 42 0 1 2 3 4
    python scripts/seed_sweep.py --horizon 96 --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config import CONFIG, TABLES_DIR
from src.models import LSTMForecaster, PersistenceForecaster
from src.significance import pairwise_significance
from src.train import load_default_splits, train_and_evaluate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 0, 1, 2, 3, 4])
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    splits = load_default_splits()
    device = None if args.device == "auto" else args.device

    def run(model):
        # Figures and predictions of a sweep are throwaway: the committed ones
        # belong to run_benchmark.py and must not be overwritten.
        with tempfile.TemporaryDirectory() as tmp:
            return train_and_evaluate(
                model, splits, log_to_mlflow=False,
                artifacts_dir=Path(tmp), tables_dir=Path(tmp),
            )

    persistence = run(PersistenceForecaster(horizon=args.horizon))
    rows = []
    for seed in args.seeds:
        config = replace(CONFIG.lstm, random_state=seed)
        result = run(LSTMForecaster(config=config, horizon=args.horizon, device=device))
        pair = pairwise_significance(
            persistence.y_test_true,
            {"lstm": result.y_test_pred, "persistence": persistence.y_test_pred},
            horizon=args.horizon,
        ).iloc[0]
        rows.append(
            {
                "seed": seed,
                "rmse_lstm": pair["rmse_a"],
                "rmse_persistence": pair["rmse_b"],
                "improvement_pct": 100 * (1 - pair["rmse_a"] / pair["rmse_b"]),
                "p_value": pair["p_value"],
                "n": pair["n"],
            }
        )
        print(f"seed {seed}: RMSE {pair['rmse_a']:.4f}, p = {pair['p_value']:.4f}", flush=True)

    table = pd.DataFrame(rows)
    out_dir = TABLES_DIR if args.horizon == 1 else TABLES_DIR / f"h{args.horizon}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "lstm_seeds.csv"
    table.to_csv(out, index=False, float_format="%.6f")
    print(table.round(4).to_string(index=False))
    print(f"\nSaved: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
