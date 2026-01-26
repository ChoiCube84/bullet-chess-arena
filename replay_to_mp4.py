import sys
import json
import os
import chess
import cv2
import numpy as np
import re

try:
    import gym_bullet_chess
except ImportError:
    gym_bullet_chess = None

# Set headless mode before importing pygame
if os.environ.get("SDL_VIDEODRIVER") is None:
    os.environ["SDL_VIDEODRIVER"] = "dummy"

import pygame

# --- Constants ---
OUTPUT_WIDTH = 1200
OUTPUT_HEIGHT = 800

# Render at higher resolution and downsample for cleaner lines/text.
RENDER_SCALE = 2

WINDOW_WIDTH = OUTPUT_WIDTH * RENDER_SCALE
WINDOW_HEIGHT = OUTPUT_HEIGHT * RENDER_SCALE

MARGIN = 20 * RENDER_SCALE
BOARD_SIZE = 600 * RENDER_SCALE
SQUARE_SIZE = BOARD_SIZE // 8
PIECE_SCALE = 0.88

PANEL_X = MARGIN + BOARD_SIZE + MARGIN
PANEL_WIDTH = WINDOW_WIDTH - PANEL_X - MARGIN
FPS = 30  # Video FPS

# Colors
COLOR_BG = (30, 30, 30)
COLOR_BOARD_LIGHT = (240, 217, 181)
COLOR_BOARD_DARK = (181, 136, 99)
COLOR_HIGHLIGHT = (186, 202, 68)
COLOR_TEXT = (220, 220, 220)
COLOR_THOUGHT_BOX = (40, 40, 40)


class VideoRenderer:
    def __init__(self, transcript_file, output_file="replay.mp4"):
        pygame.init()
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))

        # Try to find a Unicode-compatible font (e.g. for Korean)
        font_names = pygame.font.get_fonts()
        unicode_font = "arial"  # Default fallback

        # Priority list for fonts that support CJK/Unicode well
        preferences = [
            "notosanscjk",
            "malgungothic",
            "applegothic",
            "nanumgothic",
            "arialunicode",
            "dejavusans",
        ]

        for pref in preferences:
            for f in font_names:
                if pref in f.lower():
                    unicode_font = f
                    break
            if unicode_font != "arial":
                break

        print(f"Using font: {unicode_font}")
        self.font = pygame.font.SysFont(unicode_font, 18 * RENDER_SCALE)
        # Large font for pieces remains standard or symbol specific if needed
        self.large_font = pygame.font.SysFont(unicode_font, 28 * RENDER_SCALE)
        self.small_font = pygame.font.SysFont(unicode_font, 14 * RENDER_SCALE)

        self.piece_images = {}
        self.load_assets()

        try:
            with open(transcript_file, "r") as f:
                self.transcript = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            print(f"Error loading transcript {transcript_file}: {e}")
            sys.exit(1)

        self.output_file = output_file
        self.board = chess.Board()
        self.current_move_idx = 0
        self.current_log = None
        self.thinking_progress = 0.0
        self.displayed_thought = ""

        if self.transcript:
            self.current_log = self.transcript[0]

    def load_assets(self):
        # Case-sensitive mapping for Linux compatibility
        pieces = {
            "P": "wP",
            "N": "wN",
            "B": "wB",
            "R": "wR",
            "Q": "wQ",
            "K": "wK",
            "p": "bP",
            "n": "bN",
            "b": "bB",
            "r": "bR",
            "q": "bQ",
            "k": "bK",
        }
        asset_dir = None
        if gym_bullet_chess is not None:
            asset_dir = os.path.join(
                os.path.dirname(gym_bullet_chess.__file__), "assets"
            )

        # Fallback to repo assets folder (may not be cburnett).
        if not asset_dir or not os.path.isdir(asset_dir):
            asset_dir = os.path.join("assets", "pieces")

        for symbol, filename in pieces.items():
            path = os.path.join(asset_dir, f"{filename}.png")

            if os.path.exists(path):
                img = pygame.image.load(path)
                img = img.convert_alpha()
                piece_size = int(SQUARE_SIZE * PIECE_SCALE)
                img = pygame.transform.smoothscale(img, (piece_size, piece_size))
                self.piece_images[symbol] = img
            else:
                # Silent failure -> Text Fallback
                pass

    def _sanitize_thought(self, text: str) -> str:
        if not text:
            return ""

        # Strip HTML comments (e.g. <!-- tools: none -->)
        text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)

        # Remove markdown headings and rules
        lines: list[str] = []
        for line in text.splitlines():
            raw = line.strip()
            if raw in {"---", "***", "___"}:
                continue
            raw = re.sub(r"^#{1,6}\s+", "", raw)
            lines.append(raw)
        text = "\n".join(lines)

        # Remove common markdown emphasis markers
        text = text.replace("**", "").replace("__", "").replace("`", "")

        # Collapse excessive whitespace
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        return text

    def draw_board(self):
        board_x = MARGIN
        board_y = MARGIN

        for r in range(8):
            for c in range(8):
                color = COLOR_BOARD_LIGHT if (r + c) % 2 == 0 else COLOR_BOARD_DARK
                rect = pygame.Rect(
                    board_x + c * SQUARE_SIZE,
                    board_y + r * SQUARE_SIZE,
                    SQUARE_SIZE,
                    SQUARE_SIZE,
                )
                pygame.draw.rect(self.screen, color, rect)

        # Coordinates (a-h, 1-8)
        for c in range(8):
            file_ch = chr(ord("a") + c)
            surf = self.small_font.render(file_ch, True, (70, 70, 70))
            x = board_x + c * SQUARE_SIZE + int(SQUARE_SIZE * 0.08)
            y = board_y + 7 * SQUARE_SIZE + int(SQUARE_SIZE * 0.78)
            self.screen.blit(surf, (x, y))
        for r in range(8):
            rank_ch = str(8 - r)
            surf = self.small_font.render(rank_ch, True, (70, 70, 70))
            x = board_x + int(SQUARE_SIZE * 0.08)
            y = board_y + r * SQUARE_SIZE + int(SQUARE_SIZE * 0.05)
            self.screen.blit(surf, (x, y))

        if self.board.move_stack:
            last_move = self.board.peek()
            start_sq = last_move.from_square
            end_sq = last_move.to_square

            s_col, s_row = chess.square_file(start_sq), 7 - chess.square_rank(start_sq)
            e_col, e_row = chess.square_file(end_sq), 7 - chess.square_rank(end_sq)

            s_surf = pygame.Surface((SQUARE_SIZE, SQUARE_SIZE), pygame.SRCALPHA)
            e_surf = pygame.Surface((SQUARE_SIZE, SQUARE_SIZE), pygame.SRCALPHA)
            s_surf.fill((*COLOR_HIGHLIGHT, 160))
            e_surf.fill((*COLOR_HIGHLIGHT, 200))
            self.screen.blit(
                s_surf, (board_x + s_col * SQUARE_SIZE, board_y + s_row * SQUARE_SIZE)
            )
            self.screen.blit(
                e_surf, (board_x + e_col * SQUARE_SIZE, board_y + e_row * SQUARE_SIZE)
            )

        piece_map = self.board.piece_map()
        for sq, piece in piece_map.items():
            col = chess.square_file(sq)
            row = 7 - chess.square_rank(sq)
            rect = pygame.Rect(
                board_x + col * SQUARE_SIZE,
                board_y + row * SQUARE_SIZE,
                SQUARE_SIZE,
                SQUARE_SIZE,
            )

            if piece.symbol() in self.piece_images:
                img = self.piece_images[piece.symbol()]
                img_rect = img.get_rect(center=rect.center)
                self.screen.blit(img, img_rect)
            else:
                p_color = (0, 0, 0) if piece.color == chess.BLACK else (255, 255, 255)
                txt = self.large_font.render(piece.unicode_symbol(), True, p_color)
                txt_rect = txt.get_rect(center=rect.center)
                self.screen.blit(txt, txt_rect)

    def draw_ui(self):
        panel_x = PANEL_X
        pygame.draw.rect(
            self.screen, COLOR_BG, (panel_x, 0, PANEL_WIDTH, WINDOW_HEIGHT)
        )

        if self.current_log:
            agent_name = self.current_log.get("agent", "Unknown")
            time_left = self.current_log.get("time_remaining", 0.0)
            duration = self.current_log.get("duration", 0.0)
            move_num = self.current_log.get("move_number", 0)
            color_txt = self.current_log.get("color", "?")

            lines = [
                f"Move: {move_num} ({color_txt})",
                f"Agent: {agent_name}",
                f"Time Left: {time_left:.2f}s",
                f"Think Time: {duration:.3f}s",
            ]

            y_off = 20
            for line in lines:
                surf = self.font.render(line, True, COLOR_TEXT)
                self.screen.blit(surf, (panel_x + 20, y_off))
                y_off += 30 * RENDER_SCALE

            # Progress Bar
            bar_width = PANEL_WIDTH - 40
            bar_height = 10 * RENDER_SCALE
            pygame.draw.rect(
                self.screen, (50, 50, 50), (panel_x + 20, y_off, bar_width, bar_height)
            )
            pygame.draw.rect(
                self.screen,
                (72, 149, 239),
                (panel_x + 20, y_off, bar_width * self.thinking_progress, bar_height),
            )
            y_off += 30 * RENDER_SCALE

            # Thought Box
            box_rect = pygame.Rect(
                panel_x + 20,
                y_off,
                PANEL_WIDTH - 40,
                WINDOW_HEIGHT - y_off - 50 * RENDER_SCALE,
            )
            pygame.draw.rect(self.screen, COLOR_THOUGHT_BOX, box_rect)

            words = self.displayed_thought.split(" ")
            space_w, font_h = self.font.size(" ")
            tx, ty = box_rect.x + 10, box_rect.y + 10
            max_w = box_rect.width - 20

            for word in words:
                word_clean = word.replace("\n", " ")
                w_surf = self.font.render(word_clean, True, COLOR_TEXT)
                ww, wh = w_surf.get_size()

                if tx + ww > box_rect.x + 10 + max_w:
                    tx = box_rect.x + 10
                    ty += font_h

                if ty + font_h > box_rect.bottom:
                    break

                self.screen.blit(w_surf, (tx, ty))
                tx += ww + space_w

    def render(self):
        print(f"Rendering video to {self.output_file}...")

        # Try multiple codecs
        codecs = ["mp4v", "avc1", "XVID"]
        out = None

        fourcc_fn = getattr(cv2, "VideoWriter_fourcc", None)
        if fourcc_fn is None:
            fourcc_fn = cv2.VideoWriter.fourcc

        for codec in codecs:
            fourcc = fourcc_fn(*codec)
            temp_out = cv2.VideoWriter(
                self.output_file, fourcc, FPS, (OUTPUT_WIDTH, OUTPUT_HEIGHT)
            )
            if temp_out.isOpened():
                out = temp_out
                print(f"Using codec: {codec}")
                break

        if not out:
            print("Error: Could not initialize VideoWriter with any common codec.")
            return

        try:
            running = True
            virtual_time = 0.0

            while running:
                if self.current_move_idx < len(self.transcript):
                    self.current_log = self.transcript[self.current_move_idx]
                    total_duration = max(0.1, self.current_log.get("duration", 0.1))

                    virtual_time += 1.0 / FPS
                    self.thinking_progress = min(1.0, virtual_time / total_duration)

                    full_text = self._sanitize_thought(
                        self.current_log.get("thought", "")
                    )
                    chars_to_show = int(len(full_text) * self.thinking_progress)
                    self.displayed_thought = full_text[:chars_to_show]

                    if virtual_time >= total_duration:
                        move_uci = self.current_log.get("action", "0000")
                        try:
                            self.board.push_uci(move_uci)
                        except:
                            pass

                        self.current_move_idx += 1
                        virtual_time = 0.0
                        self.thinking_progress = 0.0
                        self.displayed_thought = ""
                else:
                    if virtual_time < 3.0:
                        virtual_time += 1.0 / FPS
                    else:
                        running = False

                self.screen.fill(COLOR_BG)
                self.draw_board()
                self.draw_ui()

                view = pygame.surfarray.array3d(self.screen)
                view = view.transpose([1, 0, 2])
                frame = cv2.cvtColor(view, cv2.COLOR_RGB2BGR)
                frame = cv2.resize(
                    frame, (OUTPUT_WIDTH, OUTPUT_HEIGHT), interpolation=cv2.INTER_AREA
                )
                out.write(frame)

                if self.current_move_idx % 5 == 0 and virtual_time < 0.1:
                    print(
                        f"Frame: Move {self.current_move_idx}/{len(self.transcript)}",
                        end="\r",
                    )

        finally:
            if out:
                out.release()
            pygame.quit()
            print(f"\nVideo saved to {self.output_file}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("transcript", help="Path to transcript JSON")
    parser.add_argument("--output", default="match_replay.mp4", help="Output MP4 path")
    args = parser.parse_args()

    renderer = VideoRenderer(args.transcript, args.output)
    renderer.render()
