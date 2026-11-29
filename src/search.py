"""Batched PUCT tree search over many games at once, with a risk-seeking utility.

Utility for the root player from a WDL estimate (from that player's view):
    u = P(win) - loss_weight * P(loss) + draw_value * P(draw)
loss_weight < 1 makes the player accept more risk; draw_value < 0 is contempt for draws.
The opponent is modelled as minimising the root player's utility.
"""
import math

import chess
import numpy as np
import torch

from encoding import RECORD_DTYPE, bbs_to_nibbles, bitboards, legal_indices, meta


class Evaluator:
    def __init__(self, model, device):
        self.model, self.device = model.eval(), device

    @torch.no_grad()
    def __call__(self, boards):
        """Returns list of (moves, priors) and an array (N,3) of WDL probabilities from the mover's view."""
        n = len(boards)
        rec = np.zeros(n, dtype=RECORD_DTYPE)
        rec["board"] = bbs_to_nibbles(np.array([bitboards(b) for b in boards], dtype=np.uint64))
        m = np.array([meta(b) for b in boards], dtype=np.int32)
        rec["castle"], rec["ep"], rec["hmc"] = m[:, 0], m[:, 1], m[:, 2]
        t = lambda k: torch.from_numpy(np.ascontiguousarray(rec[k])).to(self.device)
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            logits, v = self.model(t("board"), t("castle"), t("ep"), t("hmc"))
        logits = logits.float().cpu().numpy()
        wdl = torch.softmax(v.float(), dim=1).cpu().numpy()[:, [2, 1, 0]]  # -> (win, draw, loss)
        out = []
        for i, b in enumerate(boards):
            moves, idx = legal_indices(b)
            if not moves:
                out.append(([], np.zeros(0)))
                continue
            lg = logits[i, idx]
            p = np.exp(lg - lg.max())
            out.append((moves, p / p.sum()))
        return out, wdl


class Node:
    __slots__ = ("moves", "priors", "children", "N", "W", "n_total", "terminal", "tv")

    def __init__(self):
        self.moves = None
        self.priors = None
        self.children = None
        self.N = None
        self.W = None
        self.n_total = 0
        self.terminal = False
        self.tv = None  # terminal WDL from the mover's view

    def expand(self, moves, priors):
        self.moves, self.priors = moves, priors
        self.children = [None] * len(moves)
        self.N = np.zeros(len(moves))
        self.W = np.zeros(len(moves))


def terminal_wdl(board):
    """WDL from the mover's view if the game is over, else None."""
    if board.is_checkmate():
        return np.array([0.0, 0.0, 1.0])
    if board.is_stalemate() or board.is_insufficient_material() or board.halfmove_clock >= 100 or board.is_repetition(3):
        return np.array([0.0, 1.0, 0.0])
    return None


class Style:
    def __init__(self, loss_weight=1.0, draw_value=0.0):
        self.loss_weight, self.draw_value = loss_weight, draw_value

    def utility(self, wdl):  # wdl from the root player's view
        return wdl[0] - self.loss_weight * wdl[2] + self.draw_value * wdl[1]


NEUTRAL = Style(1.0, 0.0)
AGGRESSIVE = Style(0.8, -0.15)
BOLD = Style(0.7, -0.25)  # between aggressive and reckless: more draw contempt for the tighter tuned search
RECKLESS = Style(0.6, -0.4)  # strong draw contempt: counter the drawishness of deep search


DRAW = np.array([0.0, 1.0, 0.0])


def _temper(pr, ptemp):
    if ptemp == 1.0 or len(pr) == 0:
        return pr
    p = pr ** (1.0 / ptemp)
    return p / p.sum()


def _history_keys(board):
    """Positions of the game since the last irreversible move (the only ones that can repeat), incl. the current."""
    tmp = board.copy()
    keys = {tmp._transposition_key()}
    for _ in range(min(tmp.halfmove_clock, len(tmp.move_stack))):
        tmp.pop()
        keys.add(tmp._transposition_key())
    return keys


def sim_budgets(roots, sims):
    """Adaptive allocation: more simulations where the policy is unsure (low top prior), fewer for obvious moves.
    The mean over the batch stays `sims`, so total compute is unchanged."""
    f = np.array([1.0 - float(r.priors.max()) + 0.15 if r.moves else 0.0 for r in roots])
    live = f > 0
    if not live.any():
        return np.zeros(len(roots), dtype=int)
    f[live] = np.clip(f[live] / f[live].mean(), 0.25, 3.0)
    f[live] /= f[live].mean()
    return np.round(f * sims).astype(int)


def search(evaluator, boards, sims, style=NEUTRAL, c_puct=1.5, root_noise=0.0, rng=None, fpu=-0.2, roots=None,
           return_roots=False, rep=False, ptemp=1.0, adaptive=False):
    """Run `sims` simulations for each board; returns per board (moves, visit counts, root utility).

    roots: optional per-board subtree kept from the previous move (tree reuse); its visits are kept and `sims`
    new simulations are added. Its statistics are already from the view of the player to move at that root.
    rep: treat any repetition of a position (from the game history or earlier in the same line) as a draw.
    Without it the search sees only threefold repetitions inside its own tree, never the game's history.
    ptemp: policy temperature applied to the priors (>1 flattens, <1 sharpens).
    adaptive: spread the simulations by how sharp each position is (see sim_budgets), same total.
    """
    roots = [r if (r is not None and r.moves is not None and not r.terminal) else None for r in (roots or [None] * len(boards))]
    fresh = [i for i, r in enumerate(roots) if r is None]
    if fresh:
        res, _ = evaluator([boards[i] for i in fresh])
        for i, (mv, pr) in zip(fresh, res):
            pr = _temper(pr, ptemp)
            if root_noise > 0 and len(mv) > 1:
                pr = (1 - root_noise) * pr + root_noise * rng.dirichlet([0.3] * len(mv))
            roots[i] = Node()
            roots[i].expand(mv, pr)
    hist = [_history_keys(b) for b in boards] if rep else None
    budget = sim_budgets(roots, sims) if adaptive else np.full(len(roots), sims)
    for it in range(int(budget.max()) if len(budget) else 0):
        paths, leaf_boards, leaf_nodes = [], [], []
        for gi, (root, b0) in enumerate(zip(roots, boards)):
            if not root.moves or it >= budget[gi]:
                paths.append(None)
                continue
            b = b0.copy(stack=False)
            node, path, depth = root, [], 0
            seen = set(hist[gi]) if rep else None
            repeated = False
            while True:
                # select: root player maximises utility at even depth, opponent minimises it
                sign = 1.0 if depth % 2 == 0 else -1.0
                q = np.where(node.N > 0, sign * node.W / np.maximum(node.N, 1), fpu)  # first-play value for the chooser
                u = q + c_puct * node.priors * math.sqrt(node.n_total + 1) / (1 + node.N)
                k = int(np.argmax(u))
                path.append((node, k))
                b.push(node.moves[k])
                depth += 1
                if rep:
                    if b.halfmove_clock == 0:
                        seen = set()  # irreversible move: nothing before it can repeat
                    key = b._transposition_key()
                    if key in seen:
                        repeated = True
                        break
                    seen.add(key)
                child = node.children[k]
                if child is None:
                    child = Node()
                    node.children[k] = child
                    tv = terminal_wdl(b)
                    if tv is not None:
                        child.terminal, child.tv = True, tv
                    break
                if child.terminal or child.moves is None:
                    break
                node = child
            if repeated:
                paths.append((path, None, depth))
                continue
            paths.append((path, child, depth))
            if not child.terminal and child.moves is None:
                leaf_boards.append(b)
                leaf_nodes.append((gi, child))
        evals = {}
        if leaf_boards:
            res, wdl = evaluator(leaf_boards)
            for (gi, child), (mv, pr), w in zip(leaf_nodes, res, wdl):
                if mv:
                    child.expand(mv, _temper(pr, ptemp))
                evals[id(child)] = w
        for gi, p in enumerate(paths):
            if p is None:
                continue
            path, child, depth = p
            w = DRAW if child is None else child.tv if child.terminal else evals.get(id(child))
            if w is None:  # already expanded (transposition of the same leaf this round)
                continue
            # w is from the view of the player to move at the leaf; convert to the root player's view
            if depth % 2 == 1:
                w = w[::-1]
            val = style.utility(w)
            for node, k in path:
                node.N[k] += 1
                node.W[k] += val
                node.n_total += 1
    out = [(r.moves, r.N.copy() if r.N is not None else np.zeros(0), (r.W.sum() / max(1, r.N.sum())) if r.N is not None else 0.0) for r in roots]
    return (out, roots) if return_roots else out


def subtree(root, k, reply):
    """The node to reuse after the root player played move index k and the opponent answered `reply`."""
    if root is None or root.children is None:
        return None
    child = root.children[k]
    if child is None or child.moves is None:
        return None
    try:
        j = child.moves.index(reply)
    except ValueError:
        return None
    return child.children[j]
