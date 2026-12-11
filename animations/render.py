"""Карты и GIF по сохранённой последовательности состояний."""
import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import Normalize


def draw_map(ax, gmap, weights=None):
    if weights is None:
        weights = gmap.weights
    cmap = plt.get_cmap("YlGn").copy()
    cmap.set_bad("#182433")
    norm = Normalize(1, max(2, gmap.weights[np.isfinite(gmap.weights)].max()))
    image = ax.imshow(np.ma.masked_invalid(weights), origin="lower", cmap=cmap, norm=norm)
    ax.plot(*gmap.start, "o", color="royalblue", label="Старт", zorder=5)
    ax.plot(*gmap.goal, "X", color="crimson", label="Цель", zorder=5)
    ax.set(xlabel="x, клетки", ylabel="y, клетки")
    return image


def save_search(gmap, result, title, filename):
    fig, ax = plt.subplots(figsize=(6.4, 4.8), layout="constrained")
    fig.colorbar(draw_map(ax, gmap), ax=ax, label="Вес клетки")
    ax.set_title(title)
    explored = ax.scatter([], [], color="darkorange", s=9, alpha=0.65, label="Раскрытие")
    line, = ax.plot([], [], color="magenta", lw=2, label="Маршрут")
    ax.legend(loc="upper left", fontsize=8)
    total = len(result.explored)
    stride = max(1, math.ceil(total / 40))
    counts = [*range(0, total, stride), total]

    def render(count):
        explored.set_offsets(np.asarray(result.explored[:count]).reshape(-1, 2))
        if count == total and result.found:
            line.set_data(*zip(*result.path))
        else:
            line.set_data([], [])
        return explored, line

    animation = FuncAnimation(fig, render, frames=counts + [total] * 6, repeat=False)
    animation.save(filename, writer=PillowWriter(fps=10), dpi=85)
    plt.close(fig)


def save_dynamic(gmap, frames, filename):
    fig, ax = plt.subplots(figsize=(6.4, 4.8), layout="constrained")
    image = draw_map(ax, gmap)
    fig.colorbar(image, ax=ax, label="Вес клетки")
    line, = ax.plot([], [], color="magenta", lw=2, label="Маршрут")
    agent, = ax.plot([], [], "o", color="darkorange", zorder=6, label="Агент")
    ax.legend(loc="upper left", fontsize=8)
    labels = {"moving": "Движение", "reached": "Цель достигнута", "no_path": "Пути нет"}

    def render(frame):
        weights = gmap.weights.copy()
        for x, y in frame.walls:
            weights[y, x] = np.inf
        image.set_data(np.ma.masked_invalid(weights))
        if frame.path:
            line.set_data(*zip(*frame.path))
        else:
            line.set_data([], [])
        x, y = frame.position
        agent.set_data([x], [y])
        title = f"{labels[frame.status]} | шаг {frame.steps} | перестроений {frame.replans}"
        if frame.added_wall is not None:
            title += f"\nНовая стена {frame.added_wall}"
        ax.set_title(title)
        return image, line, agent

    animation = FuncAnimation(fig, render, frames=frames + [frames[-1]] * 6, repeat=False)
    animation.save(filename, writer=PillowWriter(fps=7), dpi=85)
    plt.close(fig)

