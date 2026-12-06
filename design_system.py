"""
Design system constants for the PoE 2 Auto-Follow Assistant GUI.
Centralizes colors, fonts, and spacing to ensure visual consistency.
"""


class Colors:
    """Dark theme color palette."""
    # Backgrounds
    BG_PRIMARY = "#101311"
    BG_SECONDARY = "#171B18"
    BG_TERTIARY = "#222821"
    BG_CANVAS = "#0B0E0D"
    BG_INPUT = "#111512"
    BG_INPUT_HOVER = "#1D241E"

    # Text
    TEXT_PRIMARY = "#EDF1EC"
    TEXT_SECONDARY = "#AAB5AA"
    TEXT_DISABLED = "#6D766D"

    # Borders
    BORDER = "#2C352E"
    BORDER_LIGHT = "#3B473D"

    # Semantic colors
    SUCCESS = "#6ED38E"
    SUCCESS_HOVER = "#58BA77"
    SUCCESS_BG = "#173523"
    ERROR = "#FF7C7C"
    ERROR_HOVER = "#E86969"
    ERROR_BG = "#3A1F22"
    WARNING = "#E8C866"
    WARNING_BG = "#342E18"
    INFO = "#76B6FF"
    INFO_BG = "#172A3C"

    # Player colors (match game overlay)
    P1_COLOR = "#E8C866"  # Amber for P1
    P2_COLOR = "#5FCAD3"  # Cyan for P2
    DIRECTION = "#6ED38E"

    # Section header
    SECTION_HEADER = "#D5B873"


class Fonts:
    """Font definitions. Uses Microsoft YaHei for Chinese, Consolas for monospace."""
    TITLE_1 = ("Microsoft YaHei", 21, "bold")
    TITLE_2 = ("Microsoft YaHei", 16, "bold")
    SECTION = ("Microsoft YaHei", 12, "bold")
    BODY = ("Microsoft YaHei", 12)
    BODY_SMALL = ("Microsoft YaHei", 11)
    BUTTON = ("Microsoft YaHei", 13, "bold")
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
    BUTTON_LG = 46
    LEFT_PANEL_WIDTH = 392
    MIN_WINDOW_W = 1000
    MIN_WINDOW_H = 700
    DEFAULT_WINDOW_W = 1180
    DEFAULT_WINDOW_H = 780
