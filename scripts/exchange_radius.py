"""Price-blind exchange radius in centipawns (requires python-chess)."""
import argparse
from fractions import Fraction
from math import inf

import chess


def certificate(board, first, threshold=0):
    prices = (100, 320, 335, 500, 950)
    if first not in board.legal_moves or not (board.is_capture(first) or first.promotion):
        raise ValueError("expected a legal capture or promotion")
    mover = board.turn
    target = first.to_square

    def visit(move, inventory):
        change = list(inventory)
        sign = 1 if board.turn == mover else -1
        victim = chess.PAWN if board.is_en_passant(move) else board.piece_type_at(move.to_square)
        if victim:
            change[victim-1] += sign
        if move.promotion:
            change[0] -= sign
            change[move.promotion-1] += sign
        margin = sum(count*price for count, price in zip(change, prices)) - threshold
        norm = sum(map(abs, change))
        stop = Fraction(margin, norm) if norm else (inf if margin >= 0 else -inf)
        board.push(move)
        try:
            labels = [stop]
            for reply in list(board.generate_legal_captures(to_mask=chess.BB_SQUARES[target])):
                labels.append(visit(reply, change))
            return (max if board.turn == mover else min)(labels)
        finally:
            board.pop()

    return visit(first, [0]*5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fen")
    parser.add_argument("move")
    parser.add_argument("--threshold", type=int, default=0)
    args = parser.parse_args()
    print(certificate(chess.Board(args.fen), chess.Move.from_uci(args.move), args.threshold))
