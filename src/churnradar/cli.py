import argparse
from pathlib import Path

import pandas as pd

from . import model as model_lib
from .data import DEFAULT_PATH, load_customers, split_xy
from .triage import triage

MODEL_PATH = Path("models/churn_model.joblib")


def cmd_train(args):
    df = load_customers(args.data)
    X, y = split_xy(df)
    pipe, X_te, y_te = model_lib.train(X, y)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    model_lib.save(pipe, MODEL_PATH)
    for name, value in model_lib.evaluate(pipe, X_te, y_te).items():
        print(f"{name}: {value}")


def cmd_triage(args):
    pipe = model_lib.load(MODEL_PATH)
    df = load_customers(args.data)
    pd.set_option("display.max_colwidth", 80, "display.width", 200)
    print(triage(pipe, df, k=args.top).to_string(index=False))


def build_parser():
    parser = argparse.ArgumentParser(prog="churnradar")
    parser.add_argument("--data", default=DEFAULT_PATH)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("train").set_defaults(func=cmd_train)
    t = sub.add_parser("triage")
    t.add_argument("--top", type=int, default=10)
    t.set_defaults(func=cmd_triage)
    return parser


def main():
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
