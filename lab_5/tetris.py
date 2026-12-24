import tkinter as tk
import random

from logging_config import setup_logging

logger = setup_logging("tetris")


# Базовые фигуры тетрамино в виде матриц
SHAPES = [
    [[1, 1, 1, 1]],                             # I
    [[1, 1], [1, 1]],                           # O
    [[1, 1, 0], [0, 1, 1], [0, 0, 0]],          # Z
    [[0, 1, 1], [1, 1]],                        # S
    [[1, 1, 1], [0, 1, 0]],                     # T
    [[0, 1, 1], [1, 1, 0]],                     # L
    [[1, 1, 1], [0, 0, 1]]                      # J
]

COLORS = ['blue', 'green', 'yellow', 'pink', 'orange', 'cyan', 'purple']

BOARD_WIDTH = 10
BOARD_HEIGHT = 20
CELL_SIZE = 20
BASE_DELAY = 1000  # мс
MIN_DELAY = 200
LEVEL_STEP = 5     # линий на уровень


class Tetris(tk.Tk):
    """Игра Тетрис на tkinter."""

    def __init__(self):
        super().__init__()
        self.title('Tetris by ruzhila.cn (extended)')
        self.resizable(False, False)

        self.sidebar_width = 100
        self.canvas = tk.Canvas(
            self,
            width=BOARD_WIDTH * CELL_SIZE + self.sidebar_width,
            height=BOARD_HEIGHT * CELL_SIZE,
            bg='white'
        )
        self.canvas.pack()

        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.bind("<Key>", self.key_press)

        logger.info("Инициализация окна игры")
        self.reset_game()
        self.after(self.delay, self.fall)

    def reset_game(self):
        """Сбросить состояние игры."""
        logger.info("Сброс/старт новой игры")
        self.board = [[0] * BOARD_WIDTH for _ in range(BOARD_HEIGHT)]
        self.score = 0
        self.lines_cleared = 0
        self.level = 1
        self.delay = BASE_DELAY
        self.game_over = False
        self.paused = False
        self.next_shape = random.choice(SHAPES)
        self.next_color = random.choice(COLORS)
        self.new_shape()
        self.redraw()
        logger.debug(
            "Игра инициализирована: уровень=%s, задержка=%s мс",
            self.level, self.delay
        )

    def new_shape(self):
        """Создать новую фигуру и взять следующую из очереди."""
        self.shape = self.next_shape
        self.color = self.next_color
        self.shape_x = BOARD_WIDTH // 2 - len(self.shape[0]) // 2
        self.shape_y = 0
        self.next_shape = random.choice(SHAPES)
        self.next_color = random.choice(COLORS)
        logger.debug(
            "Новая фигура: цвет=%s, позиция=(%s, %s), следующая=%s",
            self.color, self.shape_x, self.shape_y, self.next_color
        )

    def key_press(self, event):
        """Обработка нажатий клавиш."""
        key = event.keysym
        logger.debug("Нажата клавиша: %s", key)

        if key == 'r' or key == 'R':
            if self.game_over:
                logger.info("Рестарт игры по клавише R")
                self.reset_game()
            return

        if key == 'p' or key == 'P':
            if not self.game_over:
                self.paused = not self.paused
                logger.info(
                    "Пауза: %s",
                    "включена" if self.paused else "выключена"
                )
                self.redraw()
            return

        if self.game_over or self.paused:
            return

        if key == 'Up':
            rotated = list(zip(*reversed(self.shape)))
            if self.can_move_shape(rotated, self.shape_x, self.shape_y):
                self.shape = [list(row) for row in rotated]
                logger.debug("Фигура повёрнута")
        elif key == 'Down':
            if self.can_move(0, 1):
                self.shape_y += 1
                logger.debug("Движение вниз: y=%s", self.shape_y)
        elif key == 'Left':
            if self.can_move(-1, 0):
                self.shape_x -= 1
                logger.debug("Движение влево: x=%s", self.shape_x)
        elif key == 'Right':
            if self.can_move(1, 0):
                self.shape_x += 1
                logger.debug("Движение вправо: x=%s", self.shape_x)

        self.redraw()

    def fall(self):
        """Шаг падения фигуры по таймеру."""
        if self.paused or self.game_over:
            self.after(self.delay, self.fall)
            return

        if self.can_move(0, 1):
            self.shape_y += 1
        else:
            self.add_to_board()
            self.check_lines()
            self.new_shape()
            if not self.can_move(0, 0):
                self.game_over = True
                logger.warning("Game Over! Итоговый счёт: %s", self.score)

        self.redraw()
        if not self.game_over:
            self.after(self.delay, self.fall)

    def can_move(self, dx, dy):
        """Можно ли сдвинуть текущую фигуру на (dx, dy)."""
        return self.can_move_shape(self.shape, self.shape_x + dx, self.shape_y + dy)

    def can_move_shape(self, shape, x0, y0):
        """Проверка коллизий для произвольной формы в позиции (x0, y0)."""
        for i, row in enumerate(shape):
            for j, cell in enumerate(row):
                if cell:
                    x = x0 + j
                    y = y0 + i
                    if x < 0 or x >= BOARD_WIDTH or y < 0 or y >= BOARD_HEIGHT:
                        return False
                    if self.board[y][x]:
                        return False
        return True

    def add_to_board(self):
        """Зафиксировать текущую фигуру на доске."""
        logger.info(
            "Фиксация фигуры: цвет=%s, позиция=(%s, %s)",
            self.color, self.shape_x, self.shape_y
        )
        for i, row in enumerate(self.shape):
            for j, cell in enumerate(row):
                if cell:
                    self.board[self.shape_y + i][self.shape_x + j] = 1

    def check_lines(self):
        """Удалить заполненные линии, обновить счёт и уровень."""
        cleared = 0
        for i, row in enumerate(self.board):
            if all(row):
                del self.board[i]
                self.board.insert(0, [0] * BOARD_WIDTH)
                cleared += 1
        if cleared:
            self.lines_cleared += cleared
            self.score += cleared * 10 * self.level
            logger.info(
                "Очищено линий: %s, всего линий: %s, счёт: %s",
                cleared, self.lines_cleared, self.score
            )
            new_level = self.lines_cleared // LEVEL_STEP + 1
            if new_level != self.level:
                self.level = new_level
                self.delay = max(MIN_DELAY, BASE_DELAY - (self.level - 1) * 100)
                logger.info(
                    "Новый уровень: %s, задержка: %s мс",
                    self.level, self.delay
                )

    def draw_shape(self, shape, shape_x, shape_y, color):
        """Нарисовать матрицу shape в координатах (shape_x, shape_y)."""
        for i, row in enumerate(shape):
            for j, cell in enumerate(row):
                if cell:
                    x = (shape_x + j) * CELL_SIZE
                    y = (shape_y + i) * CELL_SIZE
                    self.canvas.create_rectangle(
                        x, y, x + CELL_SIZE, y + CELL_SIZE,
                        fill=color, outline='gray'
                    )

    def draw_sidebar(self):
        """Отрисовать боковую панель: следующая фигура, счёт, уровень."""
        offset_x = BOARD_WIDTH * CELL_SIZE + 10
        self.canvas.create_text(
            offset_x, 10, anchor='nw', text='Next:', fill='black'
        )
        self.draw_shape(self.next_shape, BOARD_WIDTH + 1, 1, self.next_color)
        self.canvas.create_text(
            offset_x, 120, anchor='nw',
            text=f'Score: {self.score}', fill='blue'
        )
        self.canvas.create_text(
            offset_x, 140, anchor='nw',
            text=f'Lines: {self.lines_cleared}', fill='blue'
        )
        self.canvas.create_text(
            offset_x, 160, anchor='nw',
            text=f'Level: {self.level}', fill='blue'
        )

    def redraw(self):
        """Полная перерисовка сцены."""
        self.canvas.delete('all')
        self.draw_shape(self.board, 0, 0, 'lightgray')
        if not self.game_over:
            self.draw_shape(self.shape, self.shape_x, self.shape_y, self.color)
        self.draw_sidebar()

        if self.paused:
            self.canvas.create_text(
                BOARD_WIDTH * CELL_SIZE // 2, BOARD_HEIGHT * CELL_SIZE // 2,
                anchor='center', text='Paused', fill='orange',
                font=('Arial', 20)
            )
        if self.game_over:
            self.canvas.create_text(
                BOARD_WIDTH * CELL_SIZE // 2, BOARD_HEIGHT * CELL_SIZE // 2,
                anchor='center', text='Game Over\nPress R to restart',
                fill='red', font=('Arial', 16), justify='center'
            )

    def on_close(self):
        """Обработка закрытия окна."""
        logger.info("Закрытие окна игры. Итоговый счёт: %s", self.score)
        self.destroy()


if __name__ == '__main__':
    logger.info("Запуск игры Tetris")
    Tetris().mainloop()