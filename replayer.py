import sys
import json
import time
import pygame
import chess

# --- Constants ---
WINDOW_WIDTH = 1200
WINDOW_HEIGHT = 800
BOARD_SIZE = 600
SQUARE_SIZE = BOARD_SIZE // 8
PANEL_WIDTH = WINDOW_WIDTH - BOARD_SIZE
FPS = 60

# Colors
COLOR_BG = (30, 30, 30)
COLOR_BOARD_LIGHT = (240, 217, 181)
COLOR_BOARD_DARK = (181, 136, 99)
COLOR_HIGHLIGHT = (186, 202, 68)  # Highlight for last move
COLOR_TEXT = (220, 220, 220)
COLOR_THOUGHT_BOX = (40, 40, 40)
COLOR_WHITE_TIME = (200, 200, 200)
COLOR_BLACK_TIME = (100, 100, 100)
COLOR_PIECE_WHITE = (255, 255, 255)
COLOR_PIECE_BLACK = (0, 0, 0)


class ChessReplayer:
    def __init__(self, transcript_file):
        pygame.init()
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption(f"Bullet Arena Replayer - {transcript_file}")

        # Fonts
        self.font = pygame.font.SysFont("Consolas", 18)
        # Calculate piece font size (~80% of square size)
        self.piece_font_size = int(SQUARE_SIZE * 0.8)
        # Try to use a font with good chess symbols if possible, fallback to generic
        # "Segoe UI Symbol" is good on Windows, "DejaVu Sans" often good on Linux
        possible_fonts = ["dejavusans", "segoeuisymbol", "arialunicode", "consolas"]
        self.large_font = pygame.font.SysFont(possible_fonts[0], self.piece_font_size)
        # Check if the chosen font actually renders slightly bigger or smaller and adjust if needed
        # (Pygame SysFont mapping is inexact, so we just stick with this for now)

        # Load Transcript
        try:
            with open(transcript_file, "r") as f:
                self.transcript = json.load(f)
        except FileNotFoundError:
            print(f"Error: File {transcript_file} not found.")
            sys.exit(1)

        self.board = chess.Board()
        self.current_move_idx = 0
        self.is_playing = False

        # Playback State
        self.thinking_progress = 0.0  # 0.0 to 1.0
        self.current_log = None

        # Text streaming state
        self.displayed_thought = ""

        # Initialize
        if self.transcript:
            self.current_log = self.transcript[0]

    def reset_to_start(self):
        self.board = chess.Board()
        self.current_move_idx = 0
        self.is_playing = False
        self.displayed_thought = ""
        self.thinking_progress = 0
        if self.transcript:
            self.current_log = self.transcript[0]
        else:
            self.current_log = None

    def draw_board(self):
        # Draw squares
        for r in range(8):
            for c in range(8):
                color = COLOR_BOARD_LIGHT if (r + c) % 2 == 0 else COLOR_BOARD_DARK
                rect = pygame.Rect(
                    c * SQUARE_SIZE, r * SQUARE_SIZE, SQUARE_SIZE, SQUARE_SIZE
                )
                pygame.draw.rect(self.screen, color, rect)

        # Highlight last move
        if self.board.move_stack:
            last_move = self.board.peek()
            start_sq = last_move.from_square
            end_sq = last_move.to_square

            def get_rect(sq_idx):
                col = chess.square_file(sq_idx)
                row = 7 - chess.square_rank(sq_idx)
                return pygame.Rect(
                    col * SQUARE_SIZE, row * SQUARE_SIZE, SQUARE_SIZE, SQUARE_SIZE
                )

            s_rect = get_rect(start_sq)
            e_rect = get_rect(end_sq)

            s_surf = pygame.Surface((SQUARE_SIZE, SQUARE_SIZE), pygame.SRCALPHA)
            e_surf = pygame.Surface((SQUARE_SIZE, SQUARE_SIZE), pygame.SRCALPHA)
            s_surf.fill((*COLOR_HIGHLIGHT, 160))
            e_surf.fill((*COLOR_HIGHLIGHT, 200))
            self.screen.blit(s_surf, s_rect)
            self.screen.blit(e_surf, e_rect)

        # Draw Pieces
        piece_map = self.board.piece_map()
        for sq, piece in piece_map.items():
            col = chess.square_file(sq)
            row = 7 - chess.square_rank(sq)

            symbol = piece.unicode_symbol()
            p_color = (
                COLOR_PIECE_BLACK if piece.color == chess.BLACK else COLOR_PIECE_WHITE
            )

            # Use standard font rendering
            txt_surf = self.large_font.render(symbol, True, p_color)

            # Simple Outline for better visibility
            # Draw black outline for white pieces, white halo for black pieces?
            # Actually just simple offsets works well for contrast
            outline_color = (
                (100, 100, 100) if piece.color == chess.WHITE else (200, 200, 200)
            )

            # Center the piece
            # Note: fonts render with padding usually.
            rect = txt_surf.get_rect(
                center=(
                    col * SQUARE_SIZE + SQUARE_SIZE // 2,
                    row * SQUARE_SIZE + SQUARE_SIZE // 2,
                )
            )

            # Draw outline (4-way offset)
            offset = 2
            for dx, dy in [
                (-offset, -offset),
                (-offset, offset),
                (offset, -offset),
                (offset, offset),
            ]:
                out_surf = self.large_font.render(symbol, True, outline_color)
                out_rect = out_surf.get_rect(
                    center=(rect.centerx + dx, rect.centery + dy)
                )
                self.screen.blit(out_surf, out_rect)

            self.screen.blit(txt_surf, rect)

    def draw_ui(self):
        panel_x = BOARD_SIZE

        # Clear panel area
        pygame.draw.rect(
            self.screen, COLOR_BG, (panel_x, 0, PANEL_WIDTH, WINDOW_HEIGHT)
        )

        if self.current_log:
            agent_name = self.current_log["agent"]
            time_left = self.current_log.get(
                "time_remaining_before", self.current_log.get("time_remaining", 0.0)
            )
            duration = self.current_log.get(
                "think_duration", self.current_log.get("duration", 0.0)
            )
            move_num = self.current_log["move_number"]
            color_txt = self.current_log["color"]

            lines = [
                f"Move: {move_num} ({color_txt})",
                f"Agent: {agent_name}",
                f"Time Left: {time_left:.2f}s",
                f"Think Time: {duration:.3f}s",
                f"Status: {'THINKING...' if self.is_playing else 'DONE'}",
            ]

            y_off = 20
            for line in lines:
                surf = self.font.render(line, True, COLOR_TEXT)
                self.screen.blit(surf, (panel_x + 20, y_off))
                y_off += 30

            # Progress Bar for Thinking
            if self.is_playing:
                bar_width = PANEL_WIDTH - 40
                bar_height = 10
                pygame.draw.rect(
                    self.screen,
                    (50, 50, 50),
                    (panel_x + 20, y_off, bar_width, bar_height),
                )
                pygame.draw.rect(
                    self.screen,
                    (0, 200, 100),
                    (
                        panel_x + 20,
                        y_off,
                        bar_width * self.thinking_progress,
                        bar_height,
                    ),
                )
                y_off += 30

            # Thought Process Box
            box_rect = pygame.Rect(
                panel_x + 20, y_off, PANEL_WIDTH - 40, WINDOW_HEIGHT - y_off - 50
            )
            pygame.draw.rect(self.screen, COLOR_THOUGHT_BOX, box_rect)

            # Wrap text manually
            words = self.displayed_thought.split(" ")
            space_w, font_h = self.font.size(" ")

            tx, ty = box_rect.x + 10, box_rect.y + 10
            max_w = box_rect.width - 20

            for word in words:
                # Handle newlines if present in thought
                split_lines = word.split("\n")
                for i, subword in enumerate(split_lines):
                    if i > 0:  # Newline triggered
                        tx = box_rect.x + 10
                        ty += font_h

                    w_surf = self.font.render(subword, True, COLOR_TEXT)
                    ww, wh = w_surf.get_size()

                    if tx + ww > box_rect.x + 10 + max_w:
                        tx = box_rect.x + 10
                        ty += font_h

                    # Clip if text goes out of box bottom
                    if ty + font_h > box_rect.bottom:
                        break

                    self.screen.blit(w_surf, (tx, ty))
                    tx += ww + space_w

        # Controls Hint
        hint = self.font.render("[SPACE] Play/Pause  [R] Reset", True, (150, 150, 150))
        self.screen.blit(hint, (panel_x + 20, WINDOW_HEIGHT - 30))

    def run(self):
        clock = pygame.time.Clock()
        running = True

        state_start_ticks = pygame.time.get_ticks()

        while running:
            dt = clock.tick(FPS) / 1000.0

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_SPACE:
                        # Toggle logic
                        if not self.is_playing:
                            # Start Playing
                            if self.current_move_idx >= len(self.transcript):
                                # If at end, reset first
                                self.reset_to_start()

                            self.is_playing = True
                            # Calculate start_ticks relative to current progress (so we can resume)
                            # duration * progress * 1000 = ms already elapsed
                            if self.current_log:
                                elapsed_ms = (
                                    self.thinking_progress
                                    * self.current_log["think_duration"]
                                    * 1000
                                )
                                state_start_ticks = pygame.time.get_ticks() - elapsed_ms
                            else:
                                # Safe fallback if log is empty
                                self.is_playing = False

                        else:
                            # Pause
                            self.is_playing = False

                    elif event.key == pygame.K_r:
                        self.reset_to_start()
                        if self.transcript:
                            state_start_ticks = pygame.time.get_ticks()

            # Logic
            if self.is_playing and self.current_move_idx < len(self.transcript):
                self.current_log = self.transcript[self.current_move_idx]

                # Calculate elapsed
                now = pygame.time.get_ticks()
                elapsed_ms = now - state_start_ticks
                elapsed_sec = elapsed_ms / 1000.0

                total_duration = max(0.01, self.current_log["think_duration"])

                # Update progress
                self.thinking_progress = min(1.0, elapsed_sec / total_duration)

                # Stream Text
                full_text = self.current_log.get("thought_process")
                if not full_text:
                    full_text = self.current_log.get("thought", "")
                chars_to_show = int(len(full_text) * self.thinking_progress)
                self.displayed_thought = full_text[:chars_to_show]

                # Finish move?
                if elapsed_sec >= total_duration:
                    # Apply move
                    move_uci = self.current_log.get(
                        "move", self.current_log.get("action", "0000")
                    )
                    try:
                        self.board.push_uci(move_uci)
                    except:
                        pass

                    self.current_move_idx += 1

                    if self.current_move_idx < len(self.transcript):
                        # Setup next
                        self.current_log = self.transcript[self.current_move_idx]
                        state_start_ticks = pygame.time.get_ticks()
                        self.thinking_progress = 0
                        self.displayed_thought = ""
                    else:
                        # End of game
                        self.is_playing = False
                        if self.transcript:
                            self.displayed_thought = self.transcript[-1][
                                "thought_process"
                            ]

            self.screen.fill(COLOR_BG)
            self.draw_board()
            self.draw_ui()
            pygame.display.flip()

        pygame.quit()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        target = "match_transcript.json"
        print(f"Loading default: {target}")
    else:
        target = sys.argv[1]

    replayer = ChessReplayer(target)
    replayer.run()
