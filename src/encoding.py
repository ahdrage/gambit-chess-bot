"""Board/move encoding, always from the side-to-move's perspective.

If black is to move the board is mirrored vertically (square ^ 56) and colours are
swapped, so the network always "plays white".

Position record (43 bytes): see RECORD_DTYPE.
board nibbles: 64 squares, value 0 = empty, 1..6 = own P N B R Q K, 7..12 = opponent P..K.

Policy index space (4168):
  0..4095        from*64 + to   (normal moves and queen promotions)
  4096..4167     underpromotions: 4096 + (from_file*3 + dir)*3 + piece, dir 0/1/2 = to_file-from_file+1, piece N/B/R
"""
import chess
import numpy as np

N_POLICY = 4096 + 72
RECORD_DTYPE = np.dtype(
    [
        ("board", np.uint8, (32,)),
        ("move", np.uint16),
        ("castle", np.uint8),   # bit0 own K, bit1 own Q, bit2 opp K, bit3 opp Q
        ("ep", np.uint8),       # file 0..7 of capturable en passant, 8 = none
        ("hmc", np.uint8),      # halfmove clock (capped 255)
        ("result", np.uint8),   # from side to move: 0 loss, 1 draw, 2 win
        ("flags", np.uint8),    # bit0 gambit opening, bit1 game ended in mate, bit2 mover sacrificed material soon
        ("elo", np.uint16),     # mover's rating
        ("ply", np.uint16),
    ]
)
assert RECORD_DTYPE.itemsize == 43

UNDERPROMO = {chess.KNIGHT: 0, chess.BISHOP: 1, chess.ROOK: 2}
UNDERPROMO_INV = {0: chess.KNIGHT, 1: chess.BISHOP, 2: chess.ROOK}
PIECE_VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


def flip_bb(bb: int) -> int:
    return int.from_bytes(bb.to_bytes(8, "little"), "big")


def bitboards(board: chess.Board) -> list:
    """12 bitboards, own pieces first, in side-to-move perspective."""
    us, them = board.turn, not board.turn
    out = []
    for color in (us, them):
        for pt in range(1, 7):
            bb = int(board.pieces_mask(pt, color))
            out.append(bb if us == chess.WHITE else flip_bb(bb))
    return out


def meta(board: chess.Board):
    us, them = board.turn, not board.turn
    c = 0
    c |= board.has_kingside_castling_rights(us) << 0
    c |= board.has_queenside_castling_rights(us) << 1
    c |= board.has_kingside_castling_rights(them) << 2
    c |= board.has_queenside_castling_rights(them) << 3
    ep = chess.square_file(board.ep_square) if (board.ep_square is not None and board.has_legal_en_passant()) else 8
    return c, ep, min(board.halfmove_clock, 255)


def move_index(move: chess.Move, turn: bool) -> int:
    f, t = move.from_square, move.to_square
    if turn == chess.BLACK:
        f ^= 56
        t ^= 56
    if move.promotion and move.promotion != chess.QUEEN:
        ff, tf = chess.square_file(f), chess.square_file(t)
        return 4096 + ((ff * 3 + (tf - ff + 1)) * 3 + UNDERPROMO[move.promotion])
    return f * 64 + t


def index_to_move(idx: int, board: chess.Board) -> chess.Move:
    turn = board.turn
    if idx >= 4096:
        k = idx - 4096
        piece = UNDERPROMO_INV[k % 3]
        k //= 3
        d, ff = k % 3, k // 3
        f = chess.square(ff, 6)
        t = chess.square(ff + d - 1, 7)
        promo = piece
    else:
        f, t = divmod(idx, 64)
        promo = None
    if turn == chess.BLACK:
        f ^= 56
        t ^= 56
    if promo is None and board.piece_type_at(f) == chess.PAWN and chess.square_rank(t) in (0, 7):
        promo = chess.QUEEN
    return chess.Move(f, t, promotion=promo)


def legal_indices(board: chess.Board):
    moves = list(board.legal_moves)
    return moves, [move_index(m, board.turn) for m in moves]


def bbs_to_nibbles(bbs: np.ndarray) -> np.ndarray:
    """(N,12) uint64 bitboards -> (N,32) packed nibble boards."""
    n = bbs.shape[0]
    bits = np.unpackbits(bbs.astype("<u8").view(np.uint8).reshape(n, 12, 8), axis=2, bitorder="little")  # (N,12,64)
    codes = np.arange(1, 13, dtype=np.uint8)[None, :, None]
    sq = (bits * codes).max(axis=1).astype(np.uint8)  # (N,64)
    return (sq[:, 0::2] | (sq[:, 1::2] << 4)).astype(np.uint8)


def board_record(board: chess.Board) -> np.ndarray:
    """Single-position record (move/result fields zero) for inference."""
    rec = np.zeros(1, dtype=RECORD_DTYPE)
    rec["board"][0] = bbs_to_nibbles(np.array([bitboards(board)], dtype=np.uint64))[0]
    c, ep, h = meta(board)
    rec["castle"], rec["ep"], rec["hmc"] = c, ep, h
    return rec


def material(board: chess.Board, color: bool) -> int:
    return sum(PIECE_VALUE[p.piece_type] for p in board.piece_map().values() if p.color == color)
