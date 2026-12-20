"""Command-line interface: ``python -m metdeecine <command> --config <file>``."""
from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path

from .bootstrap import Bootstrap
from .config import Config
from .pipeline import MetDeeCINE

COMMANDS = {
    "train": "cross-validate, train the final model on all sample pairs and infer its CCC matrix",
    "bootstrap": "repeat training on resampled samples and summarise the CCC matrices",
    "infer": "infer the CCC matrix from a saved model (written to ccc_inferred.csv)",
    "tune": "optimise the hyperparameters with Optuna",
}


def _replicates(text: str) -> range:
    try:
        first, stop = (int(value) for value in text.split(":"))
    except ValueError:
        raise argparse.ArgumentTypeError("expected FIRST:STOP, for example 0:50") from None
    return range(first, stop)


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="metdeecine", description="MetDeeCINE: train models and infer CCCs.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in COMMANDS.items():
        command = commands.add_parser(name, help=text, description=text)
        command.add_argument("--config", required=True, help="YAML configuration file")
        if name == "bootstrap":
            command.add_argument("--replicates", metavar="FIRST:STOP", type=_replicates,
                                 help="run only replicates FIRST to STOP-1 (default: all); the summary is "
                                      "written once every replicate is present in the output directory")
        if name == "infer":
            command.add_argument("--weights", required=True, help="file written by 'train' (model.pt)")
    return parser.parse_args(argv)


def train(workflow: MetDeeCINE, output_dir: Path) -> None:
    trained = workflow.train()
    trained.save(output_dir / "model.pt")
    trained.ccc.to_csv(output_dir / "ccc.csv")
    trained.folds.to_csv(output_dir / "cross_validation.csv", index=False)
    if trained.holdout is not None and len(trained.holdout):
        trained.holdout.to_csv(output_dir / "holdout_predictions.csv", index=False)
    summary = {"seed": trained.seed, "final_epochs": trained.final_epochs,
               "threads": workflow.config.runtime.threads, "enzymes": trained.enzymes,
               "metabolites": trained.metabolites, "ghost_metabolites": workflow.nodes.ghosts}
    with open(output_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=1)


def main(argv: list[str] | None = None) -> None:
    args = _parse(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = Config.from_yaml(args.config)
    workflow = MetDeeCINE(config)
    output_dir = config.output_dir
    # Everything that can fail before the computation is checked before the output directory is written to.
    if args.command == "bootstrap":
        bootstrap = Bootstrap(workflow)
        bootstrap.check_store(output_dir)
    elif args.command == "infer":
        trained = workflow.load(args.weights)
    elif args.command == "tune":
        from .tuning import Tuner
        tuner = Tuner(workflow)
    output_dir.mkdir(parents=True, exist_ok=True)
    copy = output_dir / "config.yaml"
    if not (copy.exists() and copy.samefile(args.config)):
        shutil.copyfile(args.config, copy)
    if args.command == "train":
        train(workflow, output_dir)
    elif args.command == "bootstrap":
        bootstrap.run(output_dir, args.replicates)
    elif args.command == "infer":
        workflow.infer(trained).to_csv(output_dir / "ccc_inferred.csv")
    else:
        tuner.run(output_dir)
