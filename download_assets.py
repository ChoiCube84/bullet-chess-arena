import os
import requests

# Ensure assets directory exists
ASSET_DIR = "assets/pieces"
os.makedirs(ASSET_DIR, exist_ok=True)

# Wikipedia Commons URLs for Cburnett style
# Format: {Color}{Piece} -> wP, bK, etc.
# Source names: Chess_{piece}{color}t45.svg.png
# piece: p, n, b, r, q, k
# color: l (light/white), d (dark/black)

BASE_URL = "https://upload.wikimedia.org/wikipedia/commons/thumb"

# Map internal piece names to Wikimedia filename parts
# Wikimedia names: Chess_plt45.svg (White Pawn), Chess_pdt45.svg (Black Pawn)
PIECE_MAP = {
    "P": ("p", "l"),
    "N": ("n", "l"),
    "B": ("b", "l"),
    "R": ("r", "l"),
    "Q": ("q", "l"),
    "K": ("k", "l"),
    "p": ("p", "d"),
    "n": ("n", "d"),
    "b": ("b", "d"),
    "r": ("r", "d"),
    "q": ("q", "d"),
    "k": ("k", "d"),
}

# The URL structure on Wikimedia is a bit complex with hash paths, so we use a direct mirror or a predictable source if possible.
# To avoid hash guessing, I'll use a GitHub repo that hosts these exact extracted PNGs which is more reliable for scripting.
# Using: https://github.com/lichess-org/lila/tree/master/public/piece/cburnett
# Actually, raw.githubusercontent is easiest.
# Lichess stores them as wP.svg, etc. But Pygame doesn't do SVG natively well without huge overhead.
# Let's try to find PNGs.
# https://github.com/pychess/pychess/tree/master/lib/pychess/pieces/cburnett is another.

# Let's fallback to a simpler reliable source for PNGs:
# https://images.chesscomfiles.com/chess-themes/pieces/neo/150/{piece}.png
# "neo" is effectively cburnett.
# Filenames: wp, wn, wb... bp, bn...


def download_pieces():
    print("Downloading chess pieces...")

    pieces = ["p", "n", "b", "r", "q", "k"]
    colors = ["w", "b"]

    for color in colors:
        for piece in pieces:
            filename = f"{color}{piece}.png"
            # Using chess.com CDN for reliable high-quality PNGs of standard style
            url = f"https://images.chesscomfiles.com/chess-themes/pieces/neo/150/{color}{piece}.png"

            save_path = os.path.join(ASSET_DIR, filename)

            # Map to python-chess symbol for clarity in our loader later if needed
            # But standard wP.png is easier.

            try:
                r = requests.get(url)
                if r.status_code == 200:
                    with open(save_path, "wb") as f:
                        f.write(r.content)
                    print(f"Downloaded {filename}")
                else:
                    print(f"Failed {url}: {r.status_code}")
            except Exception as e:
                print(f"Error {filename}: {e}")


if __name__ == "__main__":
    download_pieces()
