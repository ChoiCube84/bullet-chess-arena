import pygame
import chess
import os

# Constants matching your assets
SQUARE_SIZE = 75  # Smaller than video for speed, but big enough for vision
BOARD_SIZE = SQUARE_SIZE * 8
ASSET_DIR = "assets/pieces"

# Cache images
PIECE_IMAGES = {}


def load_assets():
    if PIECE_IMAGES:
        return
    pygame.init()
    # Headless setup if needed
    if os.environ.get("SDL_VIDEODRIVER") is None:
        os.environ["SDL_VIDEODRIVER"] = "dummy"

    screen = pygame.display.set_mode(
        (BOARD_SIZE, BOARD_SIZE)
    )  # Init display for image ops

    pieces = {
        "P": "wp",
        "N": "wn",
        "B": "wb",
        "R": "wr",
        "Q": "wq",
        "K": "wk",
        "p": "bp",
        "n": "bn",
        "b": "bb",
        "r": "br",
        "q": "bq",
        "k": "bk",
    }

    for symbol, filename in pieces.items():
        path = os.path.join(ASSET_DIR, f"{filename}.png")
        if os.path.exists(path):
            img = pygame.image.load(path)
            img = pygame.transform.smoothscale(img, (SQUARE_SIZE, SQUARE_SIZE))
            PIECE_IMAGES[symbol] = img


# Initialize once
try:
    load_assets()
except Exception:
    pass  # Will init on first call if import happens before display init


def render_board_to_file(board: chess.Board, filename="current_vision.jpg"):
    # Ensure initialized
    if not PIECE_IMAGES:
        load_assets()

    surface = pygame.Surface((BOARD_SIZE, BOARD_SIZE))

    # Colors
    LIGHT = (240, 217, 181)
    DARK = (181, 136, 99)

    for r in range(8):
        for c in range(8):
            color = LIGHT if (r + c) % 2 == 0 else DARK
            rect = pygame.Rect(
                c * SQUARE_SIZE, r * SQUARE_SIZE, SQUARE_SIZE, SQUARE_SIZE
            )
            pygame.draw.rect(surface, color, rect)

    # Pieces
    piece_map = board.piece_map()
    for sq, piece in piece_map.items():
        col = chess.square_file(sq)
        row = 7 - chess.square_rank(sq)

        symbol = piece.symbol()
        if symbol in PIECE_IMAGES:
            rect = pygame.Rect(
                col * SQUARE_SIZE, row * SQUARE_SIZE, SQUARE_SIZE, SQUARE_SIZE
            )
            surface.blit(PIECE_IMAGES[symbol], rect)

    pygame.image.save(surface, filename)
    return filename
