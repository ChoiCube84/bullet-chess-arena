import chess
import random
import time
import numpy as np
from .base import Agent


class RandomAgent(Agent):
    def think(
        self, board: chess.Board, time_limit: float, board_img: np.ndarray = None
    ) -> tuple[str, str]:
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return "No moves", "0000"

        move = random.choice(legal_moves)
        time.sleep(random.uniform(0.01, 0.05))

        return "Random choice", move.uci()
