"""Stream-filter a decompressed Lichess PGN dump from stdin into a compact TSV.

Usage: zstd -dc month.pgn.zst | python filter_pgn.py out.tsv.zst

Keeps rated games that are blitz or slower (base time >= 180 s) and either
  * both players rated >= MIN_ELO, or
  * a gambit opening and both players rated >= MIN_ELO_GAMBIT.
Output columns: welo belo result base inc termination eco opening gambit moves(SAN, space separated)

Older Elite months (before ~2023-12) have no TimeControl, Termination or Opening headers. For those the speed comes
from the Event name (the Elite database has no bullet), termination is not checked, base/inc are written as 0, and
the gambit flag comes from GAMBIT_LINES, a hand-written list of well-known gambit move orders.
"""
import re
import sys
import time

import zstandard as zstd

MIN_ELO = 2000
MIN_ELO_GAMBIT = 1800

COMMENT = re.compile(r"\{[^}]*\}")
MOVENUM = re.compile(r"\d+\.(\.\.)?")
NAG = re.compile(r"\$\d+")
ANNOT = re.compile(r"[?!]+")
RESULTS = {"1-0", "0-1", "1/2-1/2", "*"}


def is_gambit(opening: str) -> bool:
    if "Gambit" not in opening:
        return False
    # The Queen's Gambit main lines are positional, not risky material offers.
    if opening.startswith("Queen's Gambit") and "Countergambit" not in opening:
        return False
    return True


# Well-known gambits as SAN move prefixes (written from general chess knowledge), used when the PGN has no Opening header.
GAMBIT_LINES = [
    "e4 e5 f4",                          # King's Gambit (and Muzio etc.)
    "e4 e5 Nf3 Nc6 Bc4 Bc5 b4",          # Evans Gambit
    "e4 e5 d4 exd4 c3",                  # Danish Gambit
    "e4 c5 d4 cxd4 c3",                  # Smith-Morra Gambit
    "e4 c5 b4",                          # Sicilian Wing Gambit
    "e4 e5 Nf3 Nc6 d4 exd4 Bc4",         # Scotch Gambit
    "e4 e5 Nf3 Nc6 d4 exd4 c3",          # Göring Gambit
    "e4 e5 Nf3 Nc6 Bc4 Bc5 O-O Nf6 d4",  # Italian / Max Lange gambit lines
    "e4 e5 Nf3 Nc6 Bc4 Nf6 Ng5 Bc5",     # Traxler Counterattack
    "e4 e5 Nf3 Nc6 Nc3 Nf6 Nxe5",        # Halloween Gambit
    "e4 e5 Nf3 Nc6 Nc3 Nf6 d4 exd4 Nd5", # Belgrade Gambit
    "e4 e5 Nf3 Nc6 Bb5 f5",              # Schliemann (Jaenisch) Gambit
    "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7 Re1 b5 Bb3 O-O c3 d5",  # Marshall Attack
    "e4 e5 Nf3 f5",                      # Latvian Gambit
    "e4 e5 Nf3 d5",                      # Elephant Gambit
    "e4 e5 Nf3 Nf6 Nxe5 Nc6",            # Stafford Gambit
    "e4 e5 Nc3 Nf6 f4",                  # Vienna Gambit
    "e4 e5 Nc3 Nc6 f4",                  # Vienna Gambit (Nc6)
    "e4 d5 exd5 Nf6 c4 e6",              # Icelandic Gambit
    "e4 d5 exd5 Nf6 d4 Bg4",             # Portuguese Gambit
    "d4 d5 e4",                          # Blackmar-Diemer Gambit
    "d4 d5 c4 e5",                       # Albin Countergambit
    "d4 Nf6 c4 e5",                      # Budapest Gambit
    "d4 Nf6 c4 c5 d5 b5",                # Benko Gambit
    "d4 e5",                             # Englund Gambit
    "d4 f5 e4",                          # Staunton Gambit
    "f4 e5",                             # From Gambit
]
_GAMBIT_PREFIXES = [tuple(l.split()) for l in GAMBIT_LINES]


def gambit_from_moves(moves: str) -> bool:
    toks = tuple(t.rstrip("+#") for t in moves.split()[:30])
    return any(toks[: len(p)] == p for p in _GAMBIT_PREFIXES)


def clean_moves(text: str) -> str:
    text = COMMENT.sub(" ", text)
    text = NAG.sub(" ", text)
    text = MOVENUM.sub(" ", text)
    toks = [ANNOT.sub("", t) for t in text.split() if t not in RESULTS]
    return " ".join(t for t in toks if t)


def main(out_path: str) -> None:
    cctx = zstd.ZstdCompressor(level=6, threads=2)
    out = cctx.stream_writer(open(out_path, "wb"))
    hdr = {}
    total = kept = gambits = 0
    t0 = time.time()
    def games():
        """Yield (headers, movetext bytes); movetext may span several lines."""
        hdr, body = {}, []
        for raw in sys.stdin.buffer:
            if raw.startswith(b"["):
                if body:
                    yield hdr, b" ".join(body)
                    hdr, body = {}, []
                sp = raw.find(b" ")
                key = raw[1:sp]
                if key in (b"Event", b"WhiteElo", b"BlackElo", b"Result", b"TimeControl", b"Termination", b"ECO", b"Opening", b"EventType"):
                    hdr[key] = raw[sp + 2 : raw.rfind(b'"')].decode("utf-8", "replace")
            elif raw.strip():
                if hdr:
                    body.append(raw.rstrip(b"\r\n"))
            elif body:
                yield hdr, b" ".join(body)
                hdr, body = {}, []
        if body:
            yield hdr, b" ".join(body)

    for h, raw in games():
        total += 1
        try:
            if not h.get(b"Event", "").startswith("Rated"):
                continue
            old_format = b"TimeControl" not in h
            if old_format:  # pre-2023-12 Elite PGN: speed from the event name, no termination or opening headers
                ev = h.get(b"Event", "") + " " + h.get(b"EventType", "")
                if not any(k in ev.lower() for k in ("blitz", "rapid", "classical")):
                    continue
                base, inc, term = 0, 0, "Unknown"
            else:
                tc = h[b"TimeControl"]
                if tc == "-":
                    continue
                base, inc = tc.split("+")
                base, inc = int(base), int(inc)
                if base < 180:
                    continue
                term = h.get(b"Termination", "")
                if term not in ("Normal", "Time forfeit"):
                    continue
            we, be = int(h[b"WhiteElo"]), int(h[b"BlackElo"])
            moves = clean_moves(raw.decode("utf-8", "replace"))
            if moves.count(" ") < 10:
                continue
            opening = h.get(b"Opening", "?")
            g = is_gambit(opening) if b"Opening" in h else gambit_from_moves(moves)
            lo = min(we, be)
            if not (lo >= MIN_ELO or (g and lo >= MIN_ELO_GAMBIT)):
                continue
        except (KeyError, ValueError):
            continue
        kept += 1
        gambits += g
        out.write(
            f"{we}\t{be}\t{h[b'Result']}\t{base}\t{inc}\t{term}\t{h.get(b'ECO','?')}\t{opening}\t{int(g)}\t{moves}\n".encode()
        )
        if total % 1_000_000 == 0:
            el = time.time() - t0
            print(f"[filter] seen={total:,} kept={kept:,} gambit={gambits:,} {total/el:,.0f} games/s", file=sys.stderr, flush=True)
    out.close()
    print(f"[filter] DONE seen={total:,} kept={kept:,} gambit={gambits:,} in {time.time()-t0:,.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1])
