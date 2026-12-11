"""Воспроизводимый запуск лабораторной из корня: python -m scripts.run_all."""
import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from animations.render import draw_map, save_dynamic, save_search
from grid_search import (
    astar, dijkstra, generate_map, h_chebyshev, h_euclidean, h_manhattan,
    simulate_dynamic,
)

STATIC_MAPS = (
    dict(width=40, height=30, wall_density=0.22, weight_noise=5, seed=42),
    dict(width=40, height=30, wall_density=0.10, weight_noise=3, seed=13),
    dict(width=50, height=40, wall_density=0.30, weight_noise=8, seed=1),
)
DYNAMIC_MAP = dict(width=35, height=25, wall_density=0.18, weight_noise=4, seed=7)
HEURISTICS = {"Manhattan": h_manhattan, "Euclidean": h_euclidean, "Chebyshev": h_chebyshev}


def compare_algos(gmap, runs):
    rows = []
    results = {}
    for connectivity in (4, 8):
        eight = connectivity == 8
        baseline = dijkstra(gmap, eight)
        for name in ("Dijkstra", *HEURISTICS):
            samples = [
                dijkstra(gmap, eight) if name == "Dijkstra" else astar(gmap, HEURISTICS[name], eight)
                for _ in range(runs)
            ]
            result = samples[0]
            milliseconds = [sample.elapsed * 1000 for sample in samples]
            rows.append(dict(
                connectivity=connectivity, algorithm=name, found=result.found,
                expanded_unique=result.n_visited, expansions=len(result.explored),
                time_ms=median(milliseconds), time_samples_ms=json.dumps(milliseconds),
                length_cells=result.length if result.found else "",
                cost=result.cost if result.found else "",
                excess_cost=max(0.0, result.cost - baseline.cost) if result.found else "",
            ))
            results[connectivity, name] = result
    return rows, results


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
                    encoding="utf-8")


def save_map(filename, gmap):
    np.savez_compressed(filename, weights=gmap.weights, start=gmap.start, goal=gmap.goal)


def plot_comparison(filename, gmap, results):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    fig.set_layout_engine("constrained", rect=(0, 0.075, 1, 0.925))
    titles = {"Dijkstra": "Дейкстра", "Manhattan": "A* с Манхэттеном"}
    for ax, name in zip(axes, titles):
        result = results[4, name]
        image = draw_map(ax, gmap)
        if result.explored:
            ax.scatter(*zip(*result.explored), color="darkorange", s=8, label="Раскрытые клетки")
        if result.path:
            ax.plot(*zip(*result.path), color="magenta", lw=2, label="Маршрут")
        ax.set_title(f"{titles[name]}, 4-связность\nРаскрыто {result.n_visited} клеток")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.colorbar(image, ax=list(axes), label="Вес клетки")
    fig.savefig(filename, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Сравнить поиск пути и смоделировать появление стен")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--skip-gif", action="store_true")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs должен быть положительным")
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    for settings in STATIC_MAPS:
        gmap = generate_map(**settings)
        seed = settings["seed"]
        save_map(args.out / f"map_{seed}.npz", gmap)
        map_rows, results = compare_algos(gmap, args.runs)
        rows.extend({"seed": seed, **row} for row in map_rows)
        paths = {f"{connectivity}_{name}": dict(path=result.path, explored=result.explored)
                 for (connectivity, name), result in results.items()}
        write_json(args.out / f"paths_{seed}.json", paths)
        if seed == 42:
            plot_comparison(args.out / "comparison.png", gmap, results)
            if not args.skip_gif:
                for name, file in (("Dijkstra", "dijkstra.gif"), ("Manhattan", "astar.gif")):
                    save_search(gmap, results[4, name], name, args.out / file)

    with (args.out / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    gmap = generate_map(**DYNAMIC_MAP)
    save_map(args.out / "map_dynamic.npz", gmap)
    random_settings = dict(n_obstacles=5, seed=1, delay_frames=8)
    random_frames = simulate_dynamic(gmap, **random_settings)
    write_json(args.out / "dynamic_random.json", [asdict(frame) for frame in random_frames])

    # Ставим стену перед агентом на третьем шаге, чтобы наблюдать перестроение.
    route = astar(gmap, h_manhattan).path
    event_step = 3
    if len(route) < event_step + 3:
        raise RuntimeError("На демонстрационной карте нужен маршрут длиной как минимум пять шагов")
    schedule = {event_step: route[event_step + 1]}
    frames = simulate_dynamic(gmap, obstacle_schedule=schedule)
    write_json(args.out / "dynamic_replan.json", [asdict(frame) for frame in frames])
    if not args.skip_gif:
        save_dynamic(gmap, frames, args.out / "dynamic.gif")

    write_json(args.out / "parameters.json", dict(
        static_maps=STATIC_MAPS, dynamic_map=DYNAMIC_MAP, dynamic_random=random_settings,
        dynamic_schedule=schedule, timing_runs=args.runs, diagonal_corner_cutting=True,
    ))
    print(f"Строк сравнений: {len(rows)}")
    print(f"Динамика: {frames[-1].status}, шагов {frames[-1].steps}, "
          f"перестроений {frames[-1].replans}, стоимость {frames[-1].cost:.3f}")


if __name__ == "__main__":
    main()


