"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Includes an Agent class for Task 2 

@author: Group B11  (100391384, 100393258, 100500790)
@date:   21/10/2026

""" 
    
from a1_state import State
from math import log, sqrt
from random import Random


class Agent:
    def __init__(self, name="B11"):
        self.name = name
        # 3 ways to chose a move 
        self.modes = ["minimax", "alphabeta", "mcts"]
        #looks ahead 3 moves 
        self.depth = 3
        self.simulations = 250

    def __str__(self):
        return self.name

 # Convert each active cell into its move letter 
 
    def _moves(self, state):
        for row, col in state._active_cells():
            yield chr(ord("A") + row * state.size + col)

# compares board from before with copied board after 

    def move_score(self, state, letter, child):
        row, col = divmod(ord(letter) - ord("A"), state.size)
        # see how many active neighbours before the move 
        cost = len(list(state._active_neighbours(row, col)))
        # add 100 points if reigons increased
        bonus = 100 if child.numRegions() > state.numRegions() else 0
        return bonus - cost

# makes a copy of the board for each move to see which one to remove 
    def next_move(self, state, mode="alphabeta"):
        if mode not in self.modes:
            raise ValueError("unknown")
            #mct helps pick a move by playing simulations of the game
        if mode == "mcts":
            return self.mcts(state)

        best_move = None
        best_score = float("-inf")
        alpha = float("-inf")
        beta = float("inf")

        for letter in self._moves(state):
            child = state.clone()
            child.move(letter)
            score = self.move_score(state, letter, child)
            if mode == "minimax":
                value = self.minimax(child, False, self.depth - 1, score)
            else:
                value = self.alphabeta(child, False, self.depth - 1,
                                       score, alpha, beta)
            if value > best_score:
                best_score = value
                best_move = letter
                #best score 
            alpha = max(alpha, best_score)

        return best_move

    def minimax(self, state, is_maximizing, depth, score):
#if depth is 0 or board runs out of counters
        if depth <= 0 or not any(any(row) for row in state.grid):
            return score

#if its the computers turn it tries each letter on a copy
        if is_maximizing:
            # best starts at neagtive 
            best = float("-inf")
            for letter in self._moves(state):
                child = state.clone()
                child.move(letter)
                points = self.move_score(state, letter, child)
                value = self.minimax(child, False, depth - 1, score + points)
                best = max(best, value)
            return best
        else:
            #copying and testing what the opponent can do 
            best = float("inf")
            for letter in self._moves(state):
                child = state.clone()
                child.move(letter)
                points = self.move_score(state, letter, child)
                value = self.minimax(child, True, depth - 1, score - points)
                best = min(best, value)
            return best


    def alphabeta(self, state, is_maximizing, depth, score, alpha, beta):
        if depth <= 0 or not any(any(row) for row in state.grid):
            return score

        if is_maximizing:
            best = float("-inf")
            for letter in self._moves(state):
                child = state.clone()
                child.move(letter)
                points = self.move_score(state, letter, child)
                value = self.alphabeta(child, False, depth - 1,
                                       score + points, alpha, beta)
                best = max(best, value)
                #alpha tracks best score 
                alpha = max(alpha, best)
                if beta <= alpha:
                    break
            return best
        else:
            best = float("inf")
            for letter in self._moves(state):
                child = state.clone()
                child.move(letter)
                points = self.move_score(state, letter, child)
                value = self.alphabeta(child, True, depth - 1,
                                       score - points, alpha, beta)
                best = min(best, value)
                #beta tracks how low the computers result can be 
                beta = min(beta, best)
                if beta <= alpha:
                    break
            return best

    def mcts(self, state):
        # Monte Carlo Tree Search - 250 games to decide what to do
        root = SearchNode(state.clone(), True, 0)
        if not root.untried:
            return None
        random = Random(0)

        for _ in range(self.simulations):
            node = root
            # Selection: balance exploration and average simulated reward
            while not node.untried and node.children:
                sign = 1 if node.maximizing else -1
                node = max(node.children, key=lambda child:
                           sign * child.total / child.visits
                           + sqrt(2 * log(node.visits) / child.visits))

            # try one previously unexplored move
            if node.untried:
                letter = node.untried.pop(0)
                child = node.state.clone()
                child.move(letter)
                points = self.move_score(node.state, letter, child)
                score = node.score + points if node.maximizing else node.score - points
                new_node = SearchNode(child, not node.maximizing, score,
                                      parent=node, letter=letter)
                node.children.append(new_node)
                node = new_node

            # play random moves until all counters are removed
            board = node.state.clone()
            score = node.score
            maximizing = node.maximizing
            while True:
                moves = list(self._moves(board))
                if not moves:
                    break
                letter = random.choice(moves)
                child = board.clone()
                child.move(letter)
                points = self.move_score(board, letter, child)
                score += points if maximizing else -points
                maximizing = not maximizing
                board = child

            # walk back through saved saved positions
            reward = 1 if score > 0 else -1 if score < 0 else 0
            while node is not None:
                node.visits += 1
                node.total += reward
                node = node.parent

        return max(root.children, key=lambda child: child.visits).letter


class SearchNode:
    # record of one board position in the MCT
    def __init__(self, state, maximizing, score, parent=None, letter=None):
        self.state = state
        self.maximizing = maximizing
        self.score = score
        self.parent = parent
        self.letter = letter
        self.untried = [
            chr(ord("A") + row * state.size + col)
            for row, col in state._active_cells()
        ]
        self.children = []
        self.visits = 0
        self.total = 0


def tester():
    agent = Agent()
    grid = [[0] * 5 for _ in range(5)]
    # checks all three return none
    empty = State(grid)
    for mode in agent.modes:
        assert agent.next_move(empty, mode) is None

# all of them choose A 
    grid[0][0] = 1
    single = State(grid)
    for mode in agent.modes:
        assert agent.next_move(single, mode) == "A"

    # removing g scores 98 as one region goes into two 
    grid[1][1] = grid[2][2] = 1
    chain = State(grid)
    child = chain.clone()
    child.move("G")
    assert agent.move_score(chain, "G", child) == 98
    for mode in agent.modes:
        chosen = agent.next_move(chain, mode)
        print(mode, "chooses", chosen)
        assert chosen == "G"
    assert chain.grid == grid

    # minimax and alpha-beta choose same move and leave the board 
    board = State([
        [1, 1, 0, 0, 1],
        [1, 1, 0, 0, 0],
        [0, 0, 1, 1, 1],
        [0, 0, 0, 1, 1],
        [0, 0, 0, 0, 1],
    ])
    before = str(board)
    minimax_move = agent.next_move(board, "minimax")
    alpha_move = agent.next_move(board, "alphabeta")
 
    assert minimax_move == alpha_move
    assert alpha_move in list(agent._moves(board))
    assert str(board) == before

    print("Figure 1.1:", alpha_move)
    print("Task 2 completed.")

# runs the test
if __name__ == "__main__":
    tester()
