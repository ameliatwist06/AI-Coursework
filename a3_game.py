"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Includes the hinger game loop for Task 3 

@author: Group B11  (100391384, 100393258, 100500790)
@date:   21/10/2026

""" 


#to measure move times 
from time import perf_counter
# import task 1 + 2 
from a1_state import State
from a2_agent import Agent

# shows when game ends 
def _announce_result(winner, names, scores, times, moves):
    print(f"Scores: {names[0]} {scores[0]}, {names[1]} {scores[1]}")
    print(f"Moves played: {moves}")
    for name, elapsed in zip(names, times):
        print(f"{name} decision time: {elapsed:.3f} seconds")

    if winner is None:
        print("The game is a draw.")
        return None

    print(f"{names[winner]} wins with {scores[winner]} points.")
    return scores[winner], names[winner]

# recieves the board and two players 
def play(state, agentA, agentB):
    """Play on the supplied board and return (winning score, name) or None."""
    players = (agentA, agentB)
    names = [player.name if player is not None else f"Human {label}"
             for player, label in zip(players, ("A", "B"))]
    scores = [100, 100]
    times = [0.0, 0.0]
    moves = 0
    turn = 0

#checks if there is still counters for another move to be viable 
    while any(any(row) for row in state.grid):
        player = players[turn]
        opponent = 1 - turn
        print(state)

        # measure how long each player takes to choose a move 
        start = perf_counter()
        if player is None:
            letter = input(f"{names[turn]}, choose A–Y or Z to resign: ").strip().upper()
        else:
            letter = player.next_move(state)
            #adds time taken
        times[turn] += perf_counter() - start
#immediate win to other player 
        if letter == "Z":
            print(f"{names[turn]} resigns.")
            return _announce_result(opponent, names, scores, times, moves)

        # Use State.move() to validate and apply the move on a copy first
        child = state.clone()
        if not child.move(letter):
            print(f"{names[turn]} made an illegal move: {letter!r}.")
            return _announce_result(opponent, names, scores, times, moves)

#converts into row and column 
        row, col = divmod(ord(letter) - ord("A"), state.size)
        #counts neighbours 
        cost = len(list(state._active_neighbours(row, col)))
        #counts the points 
        bonus = 100 if child.numRegions() > state.numRegions() else 0
        points = bonus - cost
        #updates the real board
        state.move(letter)
        scores[turn] += points
        moves += 1
        print(f"{names[turn]} played {letter} ({points:+d} points).")
        turn = opponent

    winner = None
    if scores[0] > scores[1]:
        winner = 0
    elif scores[1] > scores[0]:
        winner = 1

    return _announce_result(winner, names, scores, times, moves)


def tester():
    class ScriptedPlayer:
        
        def __init__(self, name, moves):
            self.name = name
            self.moves = iter(moves)

        def next_move(self, state):
            return next(self.moves)

    grid = [[0] * 5 for _ in range(5)]
    grid[0][0] = grid[1][1] = grid[2][2] = 1

    # Alice removes G and Bob removes A and Alice removes M 
    chain = State(grid)
    result = play(chain, ScriptedPlayer("Alice", ["G", "M"]),
                  ScriptedPlayer("Bob", ["A"]))
    #Alice wins
    assert result == (198, "Alice")
    assert not any(any(row) for row in chain.grid)

    # Bob tries to remove G after Alice has already removed it
    result = play(State(grid), ScriptedPlayer("Alice", ["G"]),
                  ScriptedPlayer("Bob", ["G"]))
    assert result == (198, "Alice")

    # Resigning with z ends the game immediately 
    chain = State(grid)
    result = play(chain, ScriptedPlayer("Alice", ["Z"]), Agent("Bob"))
    assert result == (100, "Bob")
    assert chain.grid == grid

    # Alice removes single isolated counter 
    grid[1][1] = grid[2][2] = 0
    assert play(State(grid), Agent("Alice"), Agent("Bob")) is None

    # Mock typed input from human
    from unittest.mock import patch

    with patch("builtins.input", return_value=" g "):
        grid[1][1] = grid[2][2] = 1
        result = play(State(grid), None, ScriptedPlayer("Bob", ["Z"]))
    assert result == (198, "Human A")
    print("Task 3 tests passed.")

#Run test
if __name__ == "__main__":
    tester()
