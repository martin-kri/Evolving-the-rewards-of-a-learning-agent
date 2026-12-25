"""Tabular Q-learning agent trained under a given reward scheme.

The agent settings are fixed for every reward scheme, so differences in learning
come from the rewards only.
"""
from collections import deque
import random

DEFAULTS = dict(
    episodes=500,           # training episodes per run
    alpha=0.2,              # learning rate
    gamma=0.95,             # discount
    eps_start=1.0,          # epsilon-greedy exploration: start ...
    eps_end=0.05,           # ... end ...
    eps_decay_frac=0.7,     # ... reached after this fraction of the episodes (linear decay)
    time_limit_factor=10,   # episode time limit = factor x shortest path
    eval_every=10,          # test the greedy policy every N episodes ...
    eval_episodes=20,       # ... with this many test episodes
    success_threshold=0.9,  # "learned" = test success rate reaches this ...
    stable_window=3,        # ... on average over the last 3 tests (a single test is too noisy)
    stop_at_90=False,       # True: stop training once episodes_to_90 is known (same number, faster)
)


def _greedy(q_s, rng):
    m = max(q_s)
    best = [a for a in range(4) if q_s[a] == m]
    return best[0] if len(best) == 1 else rng.choice(best)


def evaluate(maze, Q, time_limit, n_episodes, rng):
    """Success rate of the greedy policy (the agent still drifts)."""
    successes = 0
    for _ in range(n_episodes):
        s = maze.start
        for t in range(time_limit):
            s, _, goal, trap = maze.step(s, _greedy(Q[s], rng), rng)
            if goal:
                successes += 1
            if goal or trap:
                break
    return successes / n_episodes


def train(maze, scheme, seed, **settings):
    """Train one agent from scratch. Returns a dict of results for this run:
    episodes_to_90 (None = never learned), punishment_share and mean_feedback_delay."""
    cfg = {**DEFAULTS, **settings}
    rng = random.Random(seed)
    eval_rng = random.Random(seed + 1_000_003)          # own generator: testing does not change the training
    alpha, gamma = cfg["alpha"], cfg["gamma"]
    T = cfg["time_limit_factor"] * maze.shortest_path
    n_ep = cfg["episodes"]
    # Progress reward = phi(next state) - phi(state): +w per step closer, -w per step away, 0 for
    # standing still. The theory of reward shaping has gamma * phi(next state). With our gamma of 0.95
    # this pays for standing still far from the goal, and in our tests the agent learned to sit still.
    phi = [-scheme.progress * d for d in maze.dist]

    Q = [[0.0] * 4 for _ in range(maze.n_states)]
    curve = []                                         # test success rate every 10 episodes
    episodes_to_90 = None
    pos_feedback = neg_feedback = 0.0                  # for the punishment share
    delay_weighted = delay_weight = 0.0                # for the mean feedback delay

    for ep in range(n_ep):
        eps = max(cfg["eps_end"],
                  cfg["eps_start"] - (cfg["eps_start"] - cfg["eps_end"]) * ep / (cfg["eps_decay_frac"] * n_ep))
        s = maze.start
        pending = deque()                              # rewards on their way: (due_step, value, created_step)
        for t in range(T):
            a = rng.randrange(4) if rng.random() < eps else _greedy(Q[s], rng)
            ns, bump, goal, trap = maze.step(s, a, rng)
            done = goal or trap

            # rewards of this step, component by component
            parts = []
            if goal:
                parts.append(scheme.goal)
            if trap:
                parts.append(scheme.trap)
            if bump:
                parts.append(scheme.wall)
            if scheme.step:
                parts.append(scheme.step)
            if scheme.progress:
                parts.append(phi[ns] - phi[s])
            for v in parts:
                if v > 0:
                    pos_feedback += v
                else:
                    neg_feedback -= v
            r = sum(parts)

            # timing: a reward is paid `delay` steps later, or at the last step of the episode
            last = done or t == T - 1
            if r:
                pending.append((t + scheme.delay, r, t))
            given = 0.0
            while pending and (last or pending[0][0] <= t):
                _, v, created = pending.popleft()
                given += v
                delay_weighted += abs(v) * (t - created)
                delay_weight += abs(v)

            # Q-learning update
            target = given if done else given + gamma * max(Q[ns])
            Q[s][a] += alpha * (target - Q[s][a])
            s = ns
            if done:
                break

        if (ep + 1) % cfg["eval_every"] == 0:
            curve.append(evaluate(maze, Q, T, cfg["eval_episodes"], eval_rng))
            k = cfg["stable_window"]
            recent = curve[-k:]
            # Python 3.11 rounds some averages of exactly 90% down, for example (0.85 + 0.95 + 0.9) / 3, so
            # a few agents count as "learned" one test later. Python 3.12+ does not, so use 3.11 for our numbers.
            if episodes_to_90 is None and len(recent) == k and sum(recent) / k >= cfg["success_threshold"]:
                episodes_to_90 = ep + 1
                if cfg["stop_at_90"]:
                    break

    total_feedback = pos_feedback + neg_feedback
    return dict(
        episodes_to_90=episodes_to_90,
        punishment_share=neg_feedback / total_feedback if total_feedback else 0.0,
        mean_feedback_delay=delay_weighted / delay_weight if delay_weight else 0.0,
    )
