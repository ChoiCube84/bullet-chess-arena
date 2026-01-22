import abc
import chess
import numpy as np


class Agent(abc.ABC):
    def __init__(self, color: chess.Color, name: str):
        self.color = color
        self.name = name
        # Optional hook for Arena to credit infrastructure latency (e.g., API retries).
        self.last_latency_credit: float = 0.0

    @abc.abstractmethod
    def think(
        self, board: chess.Board, time_limit: float, board_img: np.ndarray | None = None
    ) -> tuple[str, str]:
        """
        Decide on a move.

        Args:
            board (chess.Board): The current board state.
            time_limit (float): Remaining time in seconds.
            board_img (np.ndarray, optional): RGB image of board (for VLM).

        Returns:
            tuple[str, str]: (thought_process, move_uci)
        """
        pass

    def cleanup(self) -> None:
        """Optional hook to release resources (e.g., local model weights)."""
        return
