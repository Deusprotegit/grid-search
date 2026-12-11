"""Генерация карт, поиск и моделирование движения."""
import heapq
import math
import random
from dataclasses import dataclass
from time import perf_counter

import numpy as np


# 1. Карта и генератор
@dataclass
class GridMap:
    width: int
    height: int
    weights: np.ndarray          # вес клетки (>= 1), np.inf = стена
    start: tuple
    goal: tuple

    def passable(self, x, y):
        return 0 <= x < self.width and 0 <= y < self.height and np.isfinite(self.weights[y, x])

    def cost(self, x, y):
        return self.weights[y, x]


def generate_map(width=40, height=30, wall_density=0.25, weight_noise=3,
                 seed=None, start=None, goal=None):
    """Случайная карта со стенами и зонами разной проходимости.
    Гарантирует, что start и goal не в стенах."""
    if min(width, height) < 1:
        raise ValueError("Размеры карты должны быть положительными")
    if not 0 <= wall_density <= 1 or not np.isfinite(weight_noise) or weight_noise < 1:
        raise ValueError("Некорректная плотность стен или максимальный вес")
    for point in (start, goal):
        if point is not None and not (0 <= point[0] < width and 0 <= point[1] < height):
            raise ValueError("Старт и цель должны лежать внутри карты")
    rng = random.Random(seed)
    w = np.ones((height, width), dtype=float)

    # зоны разной проходимости (плавный шум — несколько «болот»)
    for _ in range((width * height) // 200):
        cx, cy = rng.randrange(width), rng.randrange(height)
        r = rng.randint(2, 5)
        cost = rng.uniform(min(2, weight_noise), weight_noise)
        for y in range(max(0, cy - r), min(height, cy + r + 1)):
            for x in range(max(0, cx - r), min(width, cx + r + 1)):
                if (x - cx) ** 2 + (y - cy) ** 2 <= r * r:
                    w[y, x] = max(w[y, x], cost)

    # стены
    walls = np.random.default_rng(seed).random((height, width)) < wall_density
    w[walls] = np.inf

    # немного «комнат-лабиринтов» — горизонтальные/вертикальные перегородки
    for _ in range(4 if min(width, height) >= 3 else 0):
        if rng.random() < 0.5:
            y0 = rng.randrange(1, height - 1)
            x0 = rng.randrange(0, width // 2)
            x1 = rng.randrange(width // 2, width)
            w[y0, x0:x1] = np.inf
        else:
            x0 = rng.randrange(1, width - 1)
            y0 = rng.randrange(0, height // 2)
            y1 = rng.randrange(height // 2, height)
            w[y0:y1, x0] = np.inf

    if start is None:
        start = (0, 0) if width * height == 1 else _find_free(w, rng, {goal})
    if goal is None:
        goal = start if width * height == 1 else _find_free(w, rng, {start})
    w[start[1], start[0]] = 1.0
    w[goal[1], goal[0]] = 1.0
    return GridMap(width, height, w, start, goal)


def _find_free(w, rng, exclude=None, tries=1000):
    h, width = w.shape
    exclude = exclude or set()
    for _ in range(tries):
        x, y = rng.randrange(width), rng.randrange(h)
        if np.isfinite(w[y, x]) and (x, y) not in exclude:
            return (x, y)
    # fallback
    for y in range(h):
        for x in range(width):
            if np.isfinite(w[y, x]) and (x, y) not in exclude:
                return (x, y)
    # При высокой плотности освобождаем клетку специально для старта или цели.
    return next((x, y) for y in range(h) for x in range(width)
                if (x, y) not in exclude)


# ============================================================
# 2. ЭВРИСТИКИ
# ============================================================

def h_manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def h_euclidean(a, b):
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5

def h_chebyshev(a, b):
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))



# 3. Поиск пути

NEIGHBORS_4 = ((1, 0), (-1, 0), (0, 1), (0, -1))
NEIGHBORS_8 = NEIGHBORS_4 + ((1, 1), (1, -1), (-1, 1), (-1, -1))


@dataclass
class SearchResult:
    path: list
    explored: list
    cost: float
    elapsed: float

    @property
    def found(self):
        return bool(self.path)

    @property
    def n_visited(self):
        return len(set(self.explored))

    @property
    def length(self):
        if not self.path:
            return math.inf
        return sum(math.dist(a, b) for a, b in zip(self.path, self.path[1:]))


def dijkstra(gmap, eight=False):
    """Поиск Дейкстры через A* с нулевой эвристикой."""
    return astar(gmap, lambda cell, goal: 0.0, eight)


def astar(gmap, heuristic, eight=False):
    """Поиск A*. Цена шага равна длине шага, умноженной на вес клетки входа."""
    started = perf_counter()
    start, goal = gmap.start, gmap.goal
    if not (gmap.passable(*start) and gmap.passable(*goal)):
        return SearchResult([], [], math.inf, perf_counter() - started)

    offsets = NEIGHBORS_8 if eight else NEIGHBORS_4
    costs = {start: 0.0}
    parents = {}
    explored = []
    queue = [(heuristic(start, goal), 0.0, start)]

    while queue:
        _, current_cost, current = heapq.heappop(queue)
        if current_cost != costs[current]:
            continue
        explored.append(current)
        if current == goal:
            path = [goal]
            while path[-1] != start:
                path.append(parents[path[-1]])
            path.reverse()
            # Родитель мог улучшиться после добавления цели в очередь.
            path_cost = sum(math.dist(a, b) * gmap.cost(*b)
                            for a, b in zip(path, path[1:]))
            return SearchResult(path, explored, path_cost, perf_counter() - started)

        for dx, dy in offsets:
            neighbor = current[0] + dx, current[1] + dy
            if not gmap.passable(*neighbor):
                continue
            distance = math.sqrt(2) if dx and dy else 1.0
            new_cost = current_cost + distance * gmap.cost(*neighbor)
            if new_cost < costs.get(neighbor, math.inf):
                costs[neighbor] = new_cost
                parents[neighbor] = current
                priority = new_cost + heuristic(neighbor, goal)
                heapq.heappush(queue, (priority, new_cost, neighbor))

    return SearchResult([], explored, math.inf, perf_counter() - started)


# 4. Динамическая среда

@dataclass(frozen=True)
class DynamicFrame:
    position: tuple
    path: tuple
    walls: tuple
    added_wall: tuple | None
    replans: int
    status: str
    steps: int
    cost: float


def simulate_dynamic(gmap, heuristic=h_manhattan, n_obstacles=4, seed=0,
                     delay_frames=20, *, obstacle_schedule=None):
    """Рассчитать движение. Ключ расписания — число пройденных шагов."""
    if delay_frames < 1 or n_obstacles < 0:
        raise ValueError("Интервал должен быть положительным, число стен неотрицательным")
    rng = random.Random(seed)
    current = GridMap(gmap.width, gmap.height, gmap.weights.copy(), gmap.start, gmap.goal)
    path = astar(current, heuristic).path
    position = current.start
    walls = []
    replans = 0
    steps = 0
    cost = 0.0
    frames = []

    def record(status, added=None):
        frames.append(DynamicFrame(position, tuple(path), tuple(walls),
                                   added, replans, status, steps, cost))

    if not path:
        record("no_path")
        return frames
    record("reached" if position == current.goal else "moving")
    while position != current.goal:
        wall = None
        if len(walls) < n_obstacles:
            if obstacle_schedule is not None:
                wall = obstacle_schedule.get(steps)
            elif steps > 0 and steps % delay_frames == 0:
                candidates = [(x, y) for y in range(current.height)
                              for x in range(current.width)
                              if current.passable(x, y)
                              and (x, y) not in (position, current.goal)]
                if candidates:
                    wall = rng.choice(candidates)

        if wall is not None and wall not in (position, current.goal) and current.passable(*wall):
            current.weights[wall[1], wall[0]] = math.inf
            walls.append(wall)
            if wall in path:
                current.start = position
                replans += 1
                path = astar(current, heuristic).path
            record("moving" if path else "no_path", wall)
            if not path:
                break

        position = path[1]
        path = path[1:]
        steps += 1
        cost += current.cost(*position)
        record("reached" if position == current.goal else "moving")
    return frames


