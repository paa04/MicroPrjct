"""Reproduce the paper's tables and figures from the committed input snapshot."""
import argparse
import csv
import json
from pathlib import Path
from shutil import copy2, copytree
import subprocess
import sys
import tempfile
from zipfile import ZipFile

PAPER = Path(__file__).resolve().parent
REPO = PAPER.parent
INPUT_FILES = (
    "cache/boundary.geojson",
    "cache/address_buildings.geojson",
    "cache/buildings.geojson",
    "cache/walk_3000.0.graphml",
)
REPO_INPUT_FILES = ("data/economy/housing.csv", "data/clubs_reviewed.csv")
STEPS = (
    ("build_data.py",),
    ("load_graph.py", "inputs/marino_project/cache/walk_3000.0.graphml", "graph.pkl"),
    ("distances.py",),
    ("malls.py",),
    ("mall_test.py",),
    ("entry.py",),
    ("run_all.py",),
    ("entrytime.py",),
    ("figs.py",),
)


def prepare_inputs(work: Path) -> None:
    with ZipFile(REPO / "marino_project.zip") as archive:
        for name in INPUT_FILES:
            archive.extract(f"marino_project/{name}", work / "inputs")
    for name in REPO_INPUT_FILES:
        destination = work / "inputs" / "repo" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        copy2(REPO / name, destination)


def write_break_even_table(tables: Path) -> None:
    with (tables / "summary.json").open() as source:
        game = json.load(source)["base"]["game"]
    scenarios = (
        ("Новомарьинская, 20, без ответа Spirit", game["alone"]["ddx_pp"]),
        ("Марьинский бульвар, 7, с ответом Spirit", game["stackelberg"]["ddx_pp"]),
        ("Новомарьинская, 20, с ответом Spirit", game["alone"]["ddx_after_reply"]),
    )
    population = 273_463
    monthly_margin = 900
    monthly_cost = 1650 * 1300 + 300_000
    with (tables / "break_even.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(("scenario", "ddx_gain_pp", "break_even_conversion_pct"))
        for scenario, gain_pp in scenarios:
            net_potential_customers = population * gain_pp / 100
            conversion_pct = 100 * monthly_cost / (monthly_margin * net_potential_customers)
            writer.writerow((scenario, gain_pp, conversion_pct))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PAPER / "generated")
    output = parser.parse_args().output.resolve()

    with tempfile.TemporaryDirectory(prefix="marino-paper-") as directory:
        work = Path(directory)
        prepare_inputs(work)
        for script in (PAPER / "code").glob("*.py"):
            copy2(script, work)
        for step in STEPS:
            print(f"Running {step[0]}", flush=True)
            subprocess.run([sys.executable, *step], cwd=work, check=True)
        write_break_even_table(work / "out")
        copytree(work / "out", output / "tables", dirs_exist_ok=True)
        copytree(work / "fig", output / "figures", dirs_exist_ok=True)
    print(f"Results saved to {output}")


if __name__ == "__main__":
    main()
