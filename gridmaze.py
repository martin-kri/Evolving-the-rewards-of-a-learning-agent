"""Grid maze environment for the reward-scheme experiments.

A maze is written as text, one string per row:
    '.' free cell      '#' wall      'T' trap
    'S' start          'G' goal

Actions: 0 = up, 1 = down, 2 = left, 3 = right.
With probability `slip` the agent drifts: the move is replaced by a random one of the 4 directions
(slip 0.1 = 92.5% intended, 2.5% to each side, 2.5% back).
Moving into a wall or off the grid leaves the agent where it is (a "wall bump").
Reaching the goal or stepping into a trap ends the episode.
"""
from collections import deque

ACTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))


class Maze:
    def __init__(self, name, rows, slip=0.1):
        self.name = name
        self.H = len(rows)
        self.W = len(rows[0])
        self.slip = slip

        self.walls, self.traps = set(), set()
        for r, row in enumerate(rows):
            for c, ch in enumerate(row):
                if ch == "#":
                    self.walls.add((r, c))
                elif ch == "T":
                    self.traps.add((r, c))
                elif ch == "S":
                    self.start = self._id(r, c)
                elif ch == "G":
                    self.goal = self._id(r, c)

        self.n_states = self.H * self.W
        self.is_trap = [False] * self.n_states
        for r, c in self.traps:
            self.is_trap[self._id(r, c)] = True

        # next_state[s][a]: where action a leads from state s (stays put on a bump)
        self.next_state = [[s] * 4 for s in range(self.n_states)]
        for r in range(self.H):
            for c in range(self.W):
                s = self._id(r, c)
                for a, (dr, dc) in enumerate(ACTIONS):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < self.H and 0 <= nc < self.W and (nr, nc) not in self.walls:
                        self.next_state[s][a] = self._id(nr, nc)

        # distance to the goal with traps passable, used by the progress reward (see _bfs)
        self.dist = self._bfs(block_traps=False)
        # the safe shortest path from the start (traps blocked)
        self.shortest_path = self._bfs(block_traps=True)[self.start]
        if self.shortest_path is None:
            raise ValueError(f"{name}: no safe path from S to G")
        # cells that cannot reach the goal at all (also the walls) get a large distance
        far = max(d for d in self.dist if d is not None) + 1
        self.dist = [far if d is None else d for d in self.dist]

    def _id(self, r, c):
        return r * self.W + c

    def _bfs(self, block_traps):
        """Number of steps from every cell to the goal (breadth-first search from the goal).

        `dist` uses block_traps=False, so it IGNORES the traps. On the training maze the start is
        14 steps from the goal by `dist`, but 16 steps by the safe path. So the progress reward
        can point into a trap: some moves into a trap count as "one step closer to the goal".
        """
        dist = [None] * self.n_states
        dist[self.goal] = 0
        queue = deque([self.goal])
        while queue:
            s = queue.popleft()
            r, c = divmod(s, self.W)
            for dr, dc in ACTIONS:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < self.H and 0 <= nc < self.W):
                    continue
                if (nr, nc) in self.walls or (block_traps and (nr, nc) in self.traps):
                    continue
                n = self._id(nr, nc)
                if dist[n] is None:
                    dist[n] = dist[s] + 1
                    queue.append(n)
        return dist

    def step(self, s, a, rng):
        """One move. Returns (next_state, bumped, reached_goal, fell_in_trap)."""
        if rng.random() < self.slip:
            a = rng.randrange(4)
        ns = self.next_state[s][a]
        return ns, ns == s, ns == self.goal, self.is_trap[ns]

    def best_success(self):
        """Best possible chance of reaching the goal within the time limit (10 x shortest path), for a perfect
        agent that knows the maze. The agent drifts, so in a narrow maze with traps this can be below 90%.
        Then "90% success" can only be reached by luck, and N90 says little (unseen_9x7 and unseen_11x8 at 1x)."""
        v = [0.0] * self.n_states                         # chance from every state, with 0 steps left
        for _ in range(10 * self.shortest_path):
            after = [1.0 if n == self.goal else 0.0 if self.is_trap[n] else v[n] for n in range(self.n_states)]
            v = [max((1 - self.slip) * after[n] for n in nxt) + self.slip / 4 * sum(after[n] for n in nxt)
                 for nxt in self.next_state]
        return v[self.start]


# ---------------------------------------------------------------- layouts
TRAIN_MAZE = "dyna_9x6_3traps"

LAYOUTS = {
    # The training maze: Dyna Maze of Sutton & Barto (Example 8.1) with 3 traps added by us
    "dyna_9x6_3traps": [
        ".....T.#G",
        "..#....#.",
        "S.#....#.",
        "..#..T...",
        ".....#...",
        "..T......",
    ],
    # unseen_*: random mazes (22% walls), never used for evolution. We kept mazes where a trap lies
    # on a shortest route, so that the traps matter as in the training maze.
    "unseen_7x7": [           # 3 traps, shortest path 14
        "#.##.TG",
        "..T#...",
        "...#...",
        ".#.##.#",
        "....T..",
        "..#....",
        "S#.....",
    ],
    "unseen_6x8": [           # 3 traps, shortest path 16
        "#..T.G",
        "....#.",
        ".##...",
        ".##...",
        "..T..#",
        "#..#..",
        "..#.T.",
        "S.#...",
    ],
    "unseen_9x7": [           # 4 traps, shortest path 16
        "..#.#..#G",
        "#....#.T.",
        "...T.....",
        "..#.#...#",
        "...#.##.#",
        "T...T....",
        "S.#..#...",
    ],
    "unseen_11x8": [          # 5 traps, shortest path 23
        "..##...#..G",
        "...#....#.#",
        ".T.#..T....",
        ".#...#TT..#",
        "..#..#.T...",
        ".#.......#.",
        "..##.....#.",
        "S..#.....#.",
    ],
    "unseen_12x10": [         # 6 traps, shortest path 22
        "#..#.#T....G",
        "..#..T...T..",
        ".##..#..#...",
        "....#.#.#...",
        ".#.#.##..T..",
        ".......#....",
        "...#.#.T...#",
        "......#...##",
        "..T.#.....#.",
        "S....#.#....",
    ],
}


# ---------------------------------------------------------------- bigger copies
def _anchor(r, c, H, W, k):
    """Cell inside the k x k block of (r, c) at the same relative position in the maze.
    A corner cell stays in the corner (the goal at the top-right stays at the top-right)."""
    return k * r + round(r * (k - 1) / (H - 1)), k * c + round(c * (k - 1) / (W - 1))


def scale_layout(rows, k):
    """A k times bigger copy with the same layout: every cell becomes a k x k block.

    Walls and traps fill their whole block. S and G stay a single cell (see _anchor), the rest
    of their block is free. Paths get about k times longer.
    """
    H, W = len(rows), len(rows[0])
    grid = [["."] * (W * k) for _ in range(H * k)]
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            if ch in "#T":
                for i in range(k):
                    for j in range(k):
                        grid[k * r + i][k * c + j] = ch
            elif ch in "SG":
                ar, ac = _anchor(r, c, H, W, k)
                grid[ar][ac] = ch
    return ["".join(row) for row in grid]


def get_maze(name, size=1):
    """The maze `name`, `size` times enlarged."""
    return Maze(f"{name}_{size}x", scale_layout(LAYOUTS[name], size))
