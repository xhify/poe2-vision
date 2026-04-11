"""
Design system constants for the PoE 2 Auto-Follow Assistant GUI.
Centralizes colors, fonts, and spacing to ensure visual consistency.
"""


class Colors:
    """Dark theme color palette."""
    # Backgrounds
    BG_PRIMARY = "#0D0D0D"
    BG_SECONDARY = "#1A1A1A"
    BG_TERTIARY = "#252525"
    BG_CANVAS = "#111111"

    # Text
    TEXT_PRIMARY = "#EEEEEE"
    TEXT_SECONDARY = "#B0B0B0"
    TEXT_DISABLED = "#666666"

    # Borders
    BORDER = "#333333"
    BORDER_LIGHT = "#444444"

    # Semantic colors
    SUCCESS = "#51CF66"
    SUCCESS_HOVER = "#40C057"
    ERROR = "#FF6B6B"
    ERROR_HOVER = "#E05555"
    WARNING = "#FFD93D"
    INFO = "#4DA6FF"

    # Player colors (match game overlay)
    P1_COLOR = "#FF00FF"  # Magenta for P1 (gold in-game)
    P2_COLOR = "#FFA500"  # Orange for P2 (cyan in-game)
    DIRECTION = "#00FF00"  # Green for direction arrow

    # Section header
    SECTION_HEADER = "#888888"


class Fonts:
    """Font definitions. Uses Microsoft YaHei for Chinese, Consolas for monospace."""
    TITLE_1 = ("Microsoft YaHei", 20, "bold")
    TITLE_2 = ("Microsoft YaHei", 16, "bold")
    SECTION = ("Microsoft YaHei", 11, "bold")
    BODY = ("Microsoft YaHei", 12)
    BODY_SMALL = ("Microsoft YaHei", 11)
    BUTTON = ("Microsoft YaHei", 14, "bold")
    BUTTON_SMALL = ("Microsoft YaHei", 12)
    MONO = ("Consolas", 11)
    MONO_SMALL = ("Consolas", 10)


class Spacing:
    """Spacing constants on an 4px base grid."""
    XS = 4
    SM = 8
    MD = 12
    LG = 16
    XL = 24
    XXL = 32


class Size:
    """Standard component sizes."""
    BUTTON_SM = 32
    BUTTON_MD = 40
    BUTTON_LG = 50
    LEFT_PANEL_WIDTH = 380
    MIN_WINDOW_W = 1000
    MIN_WINDOW_H = 700
    DEFAULT_WINDOW_W = 1100
    DEFAULT_WINDOW_H = 780
