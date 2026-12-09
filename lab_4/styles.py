"""Модуль стилей (QSS) и цветовой палитры для графического интерфейса."""

# Основная цветовая палитра (нежные фиолетово-зелёные тона)
COLORS = {
    'bg_main': '#2D2B3A',              # тёмно-фиолетовый фон
    'bg_secondary': '#3A3750',         # средний фиолетовый
    'bg_tertiary': '#48456A',          # светлый фиолетовый
    'accent_lavender': '#9B8BB5',      # нежная лаванда
    'accent_mint': '#8BB59B',          # нежная мята
    'accent_soft_lavender': '#B8A9C9', # мягкая лаванда
    'accent_soft_mint': '#A9C9B8',     # мягкая мята
    'text_light': '#E8E6F0',           # светлый текст
    'text_muted': '#B8B5C4',           # приглушённый текст
    'success': '#8BB59B',              # мятный для успеха
    'error': '#C9A9B8',                # розовато-фиолетовый для ошибок
    'warning': '#D4C9A9',              # мягкий жёлтый
    'border': '#5B5080'                # фиолетовая граница
}


def get_stylesheet() -> str:
    """Возвращает таблицу стилей (QSS) для приложения."""
    c = COLORS
    return f"""
        QMainWindow {{
            background-color: {c['bg_main']};
        }}
        QTabWidget::pane {{
            border: 1px solid {c['border']};
            background-color: {c['bg_secondary']};
            border-radius: 5px;
        }}
        QTabBar::tab {{
            background-color: {c['bg_tertiary']};
            color: {c['text_light']};
            padding: 8px 16px;
            margin: 2px;
            border-radius: 4px;
            font-weight: bold;
        }}
        QTabBar::tab:selected {{
            background-color: {c['accent_lavender']};
            color: {c['bg_main']};
        }}
        QTabBar::tab:hover {{
            background-color: {c['accent_soft_lavender']};
        }}
        QGroupBox {{
            color: {c['accent_soft_mint']};
            font-weight: bold;
            border: 1px solid {c['border']};
            border-radius: 5px;
            margin-top: 10px;
            padding-top: 10px;
        }}
        QGroupBox::title {{
            subcontrol-origin: margin;
            left: 10px;
            padding: 0 5px 0 5px;
            color: {c['accent_mint']};
        }}
        QLabel {{
            color: {c['text_light']};
        }}
        QPushButton {{
            background-color: {c['accent_lavender']};
            color: {c['bg_main']};
            border: none;
            padding: 8px 16px;
            border-radius: 5px;
            font-weight: bold;
            font-size: 12px;
        }}
        QPushButton:hover {{
            background-color: {c['accent_soft_lavender']};
        }}
        QPushButton:pressed {{
            background-color: {c['accent_mint']};
        }}
        QPushButton:disabled {{
            background-color: {c['text_muted']};
            color: {c['bg_secondary']};
        }}
        QTextEdit, QLineEdit {{
            background-color: {c['bg_tertiary']};
            color: {c['text_light']};
            border: 1px solid {c['border']};
            border-radius: 4px;
            padding: 5px;
            font-family: 'Courier New', monospace;
        }}
        QSpinBox, QComboBox {{
            background-color: {c['bg_tertiary']};
            color: {c['text_light']};
            border: 1px solid {c['border']};
            border-radius: 4px;
            padding: 3px;
        }}
        QSpinBox::up-button, QSpinBox::down-button,
        QComboBox::drop-down {{
            background-color: {c['accent_lavender']};
            border: none;
            width: 20px;
        }}
        QProgressBar {{
            border: 1px solid {c['border']};
            border-radius: 5px;
            text-align: center;
            color: {c['text_light']};
            background-color: {c['bg_tertiary']};
        }}
        QProgressBar::chunk {{
            background-color: {c['accent_mint']};
            border-radius: 4px;
        }}
        QTableWidget {{
            background-color: {c['bg_tertiary']};
            color: {c['text_light']};
            border: 1px solid {c['border']};
            gridline-color: {c['border']};
        }}
        QHeaderView::section {{
            background-color: {c['bg_secondary']};
            color: {c['accent_mint']};
            padding: 5px;
            border: 1px solid {c['border']};
            font-weight: bold;
        }}
        QCheckBox {{
            color: {c['text_light']};
            spacing: 5px;
        }}
        QCheckBox::indicator {{
            width: 16px;
            height: 16px;
            border-radius: 3px;
            border: 1px solid {c['border']};
            background-color: {c['bg_tertiary']};
        }}
        QCheckBox::indicator:checked {{
            background-color: {c['accent_mint']};
            border-color: {c['accent_mint']};
        }}
        QStatusBar {{
            background-color: {c['bg_secondary']};
            color: {c['text_muted']};
            border-top: 1px solid {c['border']};
        }}
        QScrollBar:vertical {{
            background-color: {c['bg_secondary']};
            width: 12px;
            border-radius: 6px;
        }}
        QScrollBar::handle:vertical {{
            background-color: {c['accent_lavender']};
            border-radius: 6px;
            min-height: 20px;
        }}
        QScrollBar::handle:vertical:hover {{
            background-color: {c['accent_mint']};
        }}
    """