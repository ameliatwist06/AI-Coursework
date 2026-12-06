"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Includes a State class for Task 1

@author: Group B11  (100391384, 100393258, 100500790)
@date:   21/10/2026

""" 


# A 5x5 board with empty(0) or active cells (1)

class State:
    size = 5

# checking the board has correct values

    def __init__(self, grid):
        if len(grid) != self.size or any(len(row) != self.size for row in grid):
            raise ValueError("Expected five rows of five cells.")
        if any(cell not in (0, 1) for row in grid for cell in row):
            raise ValueError("Each cell must contain 0 or 1.")
        self.grid = [row.copy() for row in grid]

#displaying the board 

    def __str__(self):
        out = ""
        for row in self.grid:
            out += " ".join(str(cell) for cell in row) + "\n"
        return out.rstrip("\n")

#making a move 

    def move(self, letter):
        # checks if move is valid
        if not isinstance(letter, str) or len(letter) != 1:
            return False
        if letter == "Z":
            return any(any(row) for row in self.grid)
        if not "A" <= letter <= "Y":
            return False
        row, col = divmod(ord(letter) - ord("A"), self.size)
        if self.grid[row][col] == 0:
            return False
        self.grid[row][col] = 0
        return True

    def _active_cells(self):
        for row in range(self.size):
            for col in range(self.size):
                if self.grid[row][col]:
                    yield row, col

    def clone(self):
        # Creates a copy of the current state
        return State(self.grid)

    def successors(self):
        # Generate a copy of the board for each possible valid move
        for row, col in self._active_cells():
            child = self.clone()
            letter = chr(ord("A") + row * self.size + col)
            child.move(letter)
            yield child

#counting regions
    def _active_neighbours(self, row, col):
        for r in range(max(0, row - 1), min(self.size, row + 2)):
            for c in range(max(0, col - 1), min(self.size, col + 2)):
                if (r, c) != (row, col) and self.grid[r][c]:
                    yield r, c

    def numRegions(self):
        # Use depth-first search to count connected regions on the board
        visited = set()
        regions = 0
        for start in self._active_cells():
            if start in visited:
                continue
            regions += 1
            stack = [start]
            visited.add(start)
            while stack:
                row, col = stack.pop()
                for neighbour in self._active_neighbours(row, col):
                    if neighbour not in visited:
                        visited.add(neighbour)
                        stack.append(neighbour)
        return regions

 # Count counters removal increases the number of regions
    def numHingers(self):
        before = self.numRegions()
        hingers = 0
        for child in self.successors():
            if child.numRegions() > before:
                hingers += 1
        return hingers

#testing 
def tester():
    grid = [
        [1, 1, 0, 0, 1],
        [1, 1, 0, 0, 0],
        [0, 0, 1, 1, 1],
        [0, 0, 0, 1, 1],
        [0, 0, 0, 0, 1],
    ]
    sa = State(grid)
    print(sa)
    assert sa.numRegions() == 2
    children = list(sa.successors())
    assert len({str(child) for child in children}) == 11
    assert all(sum(map(sum, child.grid)) == 10 for child in children)
    assert sa.grid == grid
    assert sa.move("Z") and sa.grid == grid
    assert not sa.move("C") and not sa.move("?")
    assert sa.move("Y") and sa.numRegions() == 2
    assert not sa.move("Y")
    assert sa.move("M") and sa.numRegions() == 3
    assert grid[4][4] == 1

    # Test that removing the middle counter splits one region into two.
    chain = State([[0] * 5 for _ in range(5)])
    for i in range(3):
        chain.grid[i][i] = 1
    assert chain.numRegions() == 1 and chain.numHingers() == 1
    chain.move("G")
    assert chain.numRegions() == 2 and chain.numHingers() == 0

    empty = State([[0] * 5 for _ in range(5)])
    assert empty.numRegions() == empty.numHingers() == 0
    assert list(empty.successors()) == []
    print("Task 1 completed.")


if __name__ == "__main__":
    tester()
