"""Play against the bot in a browser on this machine.

python play/server.py            # then open http://localhost:8765
Checkpoints are looked up in backups/<name>/ckpt_final.pt (or a downloaded gambit-<name>.pt in the repo root).
Search runs on Apple's GPU (MPS) when available, with the tuned match settings (c_puct 1.0, repetitions = draw).
"""
import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import chess
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from match import STYLES, load_model  # noqa: E402
from search import Evaluator, search  # noqa: E402

MODELS = {  # name shown in the page -> description
    "ft-r3b": "r3b + style fine-tune (most aggressive strong model)",
    "r3b": "strongest released model",
    "ft-gambit": "r2 + gambit fine-tune (wildest, weaker)",
    "r2-main": "r2 final",
}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
LOCK = threading.Lock()
_cache = {}


def ckpt_path(name):
    for p in (os.path.join(ROOT, "backups", name, "ckpt_final.pt"), os.path.join(ROOT, f"gambit-{name}.pt")):
        if os.path.exists(p):
            return p
    return None


def evaluator(name):
    if name not in _cache:
        _cache.clear()  # keep one model in memory
        _cache[name] = Evaluator(load_model(ckpt_path(name), DEVICE), DEVICE)
    return _cache[name]


def board_from(moves):
    b = chess.Board()
    for u in moves:
        mv = chess.Move.from_uci(u)
        if mv not in b.legal_moves:
            raise ValueError(f"illegal move {u}")
        b.push(mv)
    return b


def status(b):
    if b.is_checkmate():
        return "checkmate", ("0-1" if b.turn == chess.WHITE else "1-0")
    if b.is_stalemate():
        return "stalemate", "1/2-1/2"
    if b.is_insufficient_material():
        return "insufficient material", "1/2-1/2"
    if b.can_claim_threefold_repetition():
        return "threefold repetition", "1/2-1/2"
    if b.can_claim_fifty_moves():
        return "fifty-move rule", "1/2-1/2"
    return None, None


def state(b):
    reason, result = status(b)
    sans, tmp = [], chess.Board()
    for mv in b.move_stack:
        sans.append(tmp.san(mv))
        tmp.push(mv)
    return {"fen": b.fen(), "moves": [m.uci() for m in b.move_stack], "san": sans,
            "legal": [] if reason else [m.uci() for m in b.legal_moves],
            "check": b.is_check(), "over": reason, "result": result}


def bot_move(b, name, sims, style):
    ev = evaluator(name)
    t0 = time.time()
    if sims <= 1:
        res, wdl = ev([b])
        mv, pr = res[0]
        k = int(np.argmax(pr))
        w = wdl[0]
        info = {"visits": None}
    else:
        out = search(ev, [b], sims, style=STYLES[style], c_puct=1.0, rep=True)
        mv, n, _ = out[0]
        k = int(np.argmax(n))
        _, wdl = ev([b])
        w = wdl[0]
        top = np.argsort(-n)[:3]
        info = {"visits": [[b.san(mv[i]), int(n[i])] for i in top]}
    info.update({"wdl": [round(float(x), 3) for x in w], "seconds": round(time.time() - t0, 2)})
    return mv[k], info


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self.send(200, open(os.path.join(ROOT, "play", "index.html"), "rb").read(), "text/html; charset=utf-8")
        elif self.path in ("/replay", "/replay.html"):
            self.send(200, open(os.path.join(ROOT, "play", "replay.html"), "rb").read(), "text/html; charset=utf-8")
        elif self.path.startswith("/games/") and self.path.endswith(".json"):
            name = os.path.basename(self.path)  # no directories: only files in play/games/
            p = os.path.join(ROOT, "play", "games", name)
            if os.path.exists(p):
                self.send(200, open(p, "rb").read())
            else:
                self.send(404, {"error": "not found"})
        elif self.path == "/api/models":
            self.send(200, [{"name": k, "desc": v} for k, v in MODELS.items() if ckpt_path(k)])
        else:
            self.send(404, {"error": "not found"})

    def do_POST(self):
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            b = board_from(req.get("moves", []))
            if self.path == "/api/state":
                return self.send(200, state(b))
            if self.path == "/api/bot":
                name = req.get("model", "ft-r3b")
                if name not in MODELS or not ckpt_path(name):
                    return self.send(400, {"error": f"model {name} not available"})
                if status(b)[0]:
                    return self.send(200, state(b))
                with LOCK:
                    mv, info = bot_move(b, name, int(req.get("sims", 400)), req.get("style", "aggressive"))
                b.push(mv)
                return self.send(200, {**state(b), "bot": {"move": mv.uci(), **info}})
            self.send(404, {"error": "not found"})
        except ValueError as e:
            self.send(400, {"error": str(e)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    avail = [k for k in MODELS if ckpt_path(k)]
    if not avail:
        sys.exit("no checkpoints found: download one with `gh release download r3b --repo ahdrage/gambit-chess-bot`")
    print(f"device {DEVICE}; models {', '.join(avail)}; loading {avail[0]} ...", flush=True)
    evaluator(avail[0])
    print(f"open http://localhost:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
