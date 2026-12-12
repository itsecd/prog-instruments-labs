"""Tic Tac Toe game logic and console game loop."""

import os
import random


def display_board(board):
    """Clear the screen and print the current board."""
    os.system("cls" if os.name == "nt" else "clear")
    print(board[7] + " | " + board[8] + " | " + board[9])
    print("--|---|--")
    print(board[4] + " | " + board[5] + " | " + board[6])
    print("--|---|--")
    print(board[1] + " | " + board[2] + " | " + board[3])


def player_input():
    """Ask Player 1 to choose X or O and return both markers."""
    marker = " "
    while marker not in ["X", "O"]:
        marker = input("Pick between X and O: ").upper()
    player1_marker = marker
    if player1_marker == "X":
        player2_marker = "O"
    else:
        player2_marker = "X"
    return player1_marker, player2_marker


def place_marker(board, marker, position):
    """Put a marker on the board at the given position."""
    board[position] = marker


def win_check(board, mark):
    """Return True if the given mark has a winning line."""
    return (
        (board[7] == board[8] == board[9] == mark)
        or (board[4] == board[5] == board[6] == mark)
        or (board[1] == board[2] == board[3] == mark)
        or (board[1] == board[4] == board[7] == mark)
        or (board[2] == board[5] == board[8] == mark)
        or (board[3] == board[6] == board[9] == mark)
        or (board[7] == board[5] == board[3] == mark)
        or (board[1] == board[5] == board[9] == mark)
    )


def choose_first():
    """Randomly choose which player goes first."""
    if random.randint(0, 1) == 0:
        return "Player 1"
    return "Player 2"


def space_check(board, position):
    """Return True if the cell is empty."""
    return board[position] == " "


def full_board_check(board):
    """Return True if there are no empty cells left."""
    for position in range(1, 10):
        if space_check(board, position):
            return False
    return True


def player_choice(board):
    """Ask for a valid, empty board position."""
    position = 0
    while position not in range(1, 10) or not space_check(board, position):
        position = int(input("Kindly pick between number 1-9: "))
    return position


def replay():
    """Ask whether the players want another round."""
    play_again = "WRONG"
    while play_again not in ["y", "n"]:
        play_again = input("Do you want to play again? y or n? ").lower()
    return play_again == "y"


def main():
    """Run the Tic Tac Toe game loop."""
    print("Welcome to the Tic Tac Toe game!")
    while True:
        game_board = [" "] * 10
        player1_marker, player2_marker = player_input()
        player_turn = choose_first()
        print(f"{player_turn} will go first.")
        play_game = input(
            f"{player_turn}, are you ready to play? Pick y or n: "
        ).lower()
        while play_game not in ["y", "n"]:
            play_game = input("Please pick between y or n: ").lower()
        if play_game == "y":
            game_on = True
        else:
            game_on = False
        while game_on:
            if player_turn == "Player 1":
                display_board(game_board)
                position = player_choice(game_board)
                place_marker(game_board, player1_marker, position)
                if win_check(game_board, player1_marker):
                    display_board(game_board)
                    print("Congratulations, you have won the game.")
                    game_on = False
                else:
                    if full_board_check(game_board):
                        display_board(game_board)
                        print("This is a draw!")
                        break
                    else:
                        player_turn = "Player 2"
            else:
                display_board(game_board)
                position = player_choice(game_board)
                place_marker(game_board, player2_marker, position)
                if win_check(game_board, player2_marker):
                    display_board(game_board)
                    print("Player 2 has won!")
                    game_on = False
                else:
                    if full_board_check(game_board):
                        display_board(game_board)
                        print("This is a draw!")
                        break
                    else:
                        player_turn = "Player 1"
        if not replay():
            break


if __name__ == "__main__":
    main()
