"""Independent corner test using board inventories at stopping positions."""
from itertools import product
from math import isfinite
import chess
from exchange_radius import certificate


def counts(board, mover):
    return [len(board.pieces(piece, mover)) - len(board.pieces(piece, not mover))
            for piece in range(chess.PAWN, chess.KING)]


def corner_test(board, move, radius, target):
    mover = board.turn
    start = counts(board, mover)
    prices = [(100, 320, 335, 500, 950)]
    corners = [tuple(value + sign * radius for value, sign in zip(prices[0], signs))
               for signs in product((-1, 1), repeat=5)]

    def visit(reply):
        board.push(reply)
        try:
            difference = [end - initial for end, initial in zip(counts(board, mover), start)]
            stop = all(sum(change * price for change, price in zip(difference, corner)) >= target
                       for corner in corners)
            continuation = [visit(candidate) for candidate in list(board.legal_moves)
                            if candidate.to_square == move.to_square and board.is_capture(candidate)]
            return (any if board.turn == mover else all)([stop, *continuation])
        finally:
            board.pop()

    return visit(move)


if __name__ == '__main__':
    cases = 0
    for fen in ['r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1',
                '7k/8/4p3/3n4/4P3/8/8/K7 w - - 0 1', '7k/8/4p3/3p4/4P3/8/8/K7 w - - 0 1',
                '1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1', '4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2']:
        board = chess.Board(fen)
        for move in list(board.legal_moves):
            if not (board.is_capture(move) or move.promotion):
                continue
            for target in [-100, 0, 200]:
                bound = certificate(board, move, target)
                radii = {0, 1, 100}
                if isfinite(bound) and bound >= 0:
                    radii.update([bound, bound+1])
                for radius in radii:
                    assert (radius <= bound) == corner_test(board, move, radius, target)
                    cases += 1
    print(f'{cases} corner comparisons passed')
