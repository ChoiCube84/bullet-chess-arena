import numpy as np
import chess
from typing import Optional

from .postech_api_agent import PostechAPIAgent


class TimeAwarePostechAPIAgent(PostechAPIAgent):
    """Baseline agent that switches prompt style under time pressure.

    - Normal time: ReAct-style (short Thought + Action)
    - Low time: Reflex-style (Action only)
    """

    def __init__(
        self,
        color: chess.Color,
        name: str,
        api_key: Optional[str] = None,
        prompt_mode: str = "default",
        model_type: str = "gemini",
        low_time_threshold_s: float = 3.0,
        normal_style: str = "react",
        low_time_style: str = "reflex",
    ):
        super().__init__(
            color=color,
            name=name,
            api_key=api_key,
            prompt_mode=prompt_mode,
            prompt_style=normal_style,
            model_type=model_type,
        )

        self.low_time_threshold_s = float(low_time_threshold_s)
        self.normal_style = normal_style
        self.low_time_style = low_time_style

    def think(
        self,
        board: chess.Board,
        time_limit: float,
        board_img: Optional[np.ndarray] = None,
    ) -> tuple[str, str]:
        if time_limit < self.low_time_threshold_s:
            self.prompt_style = self.low_time_style
        else:
            self.prompt_style = self.normal_style

        return super().think(board=board, time_limit=time_limit, board_img=board_img)
