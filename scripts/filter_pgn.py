"""Stream-filter a decompressed Lichess PGN dump from stdin into a compact TSV.

Usage: zstd -dc month.pgn.zst | python filter_pgn.py out.tsv.zst

Keeps rated games that are blitz or slower (base time >= 180 s) and either
  * both players rated >= MIN_ELO, or
  * a gambit opening and both players rated >= MIN_ELO_GAMBIT.
Output columns: welo belo result base inc termination eco opening gambit moves(SAN, space separated)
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
                if key in (b"Event", b"WhiteElo", b"BlackElo", b"Result", b"TimeControl", b"Termination", b"ECO", b"Opening"):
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
            tc = h.get(b"TimeControl", "-")
            if tc == "-":
                continue
            base, inc = tc.split("+")
            base, inc = int(base), int(inc)
            if base < 180:
                continue
            we, be = int(h[b"WhiteElo"]), int(h[b"BlackElo"])
            term = h.get(b"Termination", "")
            if term not in ("Normal", "Time forfeit"):
                continue
            opening = h.get(b"Opening", "?")
            g = is_gambit(opening)
            lo = min(we, be)
            if not (lo >= MIN_ELO or (g and lo >= MIN_ELO_GAMBIT)):
                continue
            moves = clean_moves(raw.decode("utf-8", "replace"))
            if moves.count(" ") < 10:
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
