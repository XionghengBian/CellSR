from __future__ import annotations

import argparse
from pathlib import Path

from cellsr.adapters import BouncingBallAdapter


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate demo bouncing-ball trajectory data")
    parser.add_argument("--output", default="bounce_demo.csv")
    parser.add_argument("--g", type=float, default=9.8)
    parser.add_argument("--e", type=float, default=0.8)
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    adapter = BouncingBallAdapter(g=args.g, restitution=args.e, noise=args.noise)
    data = adapter.generate_demo(seed=args.seed)
    output = Path(args.output)
    data.to_csv(output, index=False)
    print(f"wrote {len(data)} rows to {output}")


if __name__ == "__main__":
    main()
