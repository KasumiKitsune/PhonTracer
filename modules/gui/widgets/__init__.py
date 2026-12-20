"""
PhonTracer GUI widgets subpackage.
"""
from .ctk_patches import (
    PHONTRACER_THEME,
    PHONTRACER_FONTS,
    PHONTRACER_RADII,
    PHONTRACER_TABLE,
    theme_color,
    build_toolkit_colors,
    configure_treeview_style,
    install_dynamic_checkbox_patch,
    CTkReleaseButton,
    ToolTip,
    AutoScrollbar,
    format_user_error,
    format_user_error_summary,
    show_error_dialog,
    show_warning_dialog,
    show_info_dialog,
    ask_yes_no_dialog,
)
from .dropdown_popover import (
    _ACTIVE_DROPDOWN_POPOVER,
    _get_physical_screen_bounds,
    _close_active_dropdown_popover,
    _install_custom_dropdown_popover,
    _apply_custom_arrow,
    apply_custom_arrow,
    apply_custom_dropdown_arrow,
)
from .context_menu import (
    _ACTIVE_CONTEXT_MENU,
    _close_active_context_menu,
    ModernContextMenu,
    make_context_menu,
    post_context_menu,
)
from .text_context_menu import (
    bind_text_context_menu,
)
from .empty_state import (
    EmptyStateOverlay,
)

__all__ = [
    "PHONTRACER_THEME",
    "PHONTRACER_FONTS",
    "PHONTRACER_RADII",
    "PHONTRACER_TABLE",
    "theme_color",
    "build_toolkit_colors",
    "configure_treeview_style",
    "install_dynamic_checkbox_patch",
    "CTkReleaseButton",
    "ToolTip",
    "AutoScrollbar",
    "EmptyStateOverlay",
    "format_user_error",
    "format_user_error_summary",
    "show_error_dialog",
    "show_warning_dialog",
    "show_info_dialog",
    "ask_yes_no_dialog",
    "_ACTIVE_DROPDOWN_POPOVER",
    "_get_physical_screen_bounds",
    "_close_active_dropdown_popover",
    "_install_custom_dropdown_popover",
    "_apply_custom_arrow",
    "apply_custom_arrow",
    "apply_custom_dropdown_arrow",
    "_ACTIVE_CONTEXT_MENU",
    "_close_active_context_menu",
    "ModernContextMenu",
    "make_context_menu",
    "post_context_menu",
    "bind_text_context_menu",
]
