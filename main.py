import os

# Maze shortest path, fastest hybrid:
#  - no walls / one row or column / adjacent: answered directly
#  - dense mazes (perfect mazes, serpentines, dense walls): bidirectional
#    level BFS over a flat padded byte grid, expanding the smaller frontier
#  - open mazes: level BFS over one big integer bitset (the newline column
#    is a wall, so shifts never wrap), which expands a whole level in C
#  - a short bitset probe decides: if the frontier stays narrow the maze is
#    corridor-like and the cell search takes over; the same check repeats
#    while the bitset runs, so a late corridor cannot trap it either.

_BIT_TABLE = bytes(48 if i in (35, 10) else 49 for i in range(256))
_CELL_TABLE = bytes(0 if i in (35, 10) else 3 for i in range(256))


def _cell_search(maze, width, start, exit_):
    """Bidirectional BFS. Grid cells: 0 wall/visited pad, 3 open,
    1 visited from S, 2 visited from E. A padded row above and below
    plus the newline column make every neighbour index safe."""
    stride = width + 1
    pad = b"\x00" * stride
    grid = bytearray(pad + maze.translate(_CELL_TABLE) + pad)
    start += stride
    exit_ += stride
    grid[start] = 1
    grid[exit_] = 2
    front_a = [start]
    front_b = [exit_]
    depth_a = 0
    depth_b = 0
    while front_a and front_b:
        if len(front_a) <= len(front_b):
            depth_a += 1
            nxt = []
            append = nxt.append
            for pos in front_a:
                q = pos - 1
                v = grid[q]
                if v == 3:
                    grid[q] = 1
                    append(q)
                elif v == 2:
                    return depth_a + depth_b
                q = pos + 1
                v = grid[q]
                if v == 3:
                    grid[q] = 1
                    append(q)
                elif v == 2:
                    return depth_a + depth_b
                q = pos - stride
                v = grid[q]
                if v == 3:
                    grid[q] = 1
                    append(q)
                elif v == 2:
                    return depth_a + depth_b
                q = pos + stride
                v = grid[q]
                if v == 3:
                    grid[q] = 1
                    append(q)
                elif v == 2:
                    return depth_a + depth_b
            front_a = nxt
        else:
            depth_b += 1
            nxt = []
            append = nxt.append
            for pos in front_b:
                q = pos - 1
                v = grid[q]
                if v == 3:
                    grid[q] = 2
                    append(q)
                elif v == 1:
                    return depth_a + depth_b
                q = pos + 1
                v = grid[q]
                if v == 3:
                    grid[q] = 2
                    append(q)
                elif v == 1:
                    return depth_a + depth_b
                q = pos - stride
                v = grid[q]
                if v == 3:
                    grid[q] = 2
                    append(q)
                elif v == 1:
                    return depth_a + depth_b
                q = pos + stride
                v = grid[q]
                if v == 3:
                    grid[q] = 2
                    append(q)
                elif v == 1:
                    return depth_a + depth_b
            front_b = nxt
    return -1



def _solve(maze):
    width = maze.find(b"\n")
    if width < 0:
        width = len(maze)
    stride = width + 1
    size = len(maze)
    start = maze.find(b"S")
    exit_ = maze.find(b"E")
    manhattan = abs(start // stride - exit_ // stride) + abs(
        start % stride - exit_ % stride
    )
    if manhattan == 1:
        return 1
    if b"#" not in maze:
        return manhattan
    if width == 1 or size == width:
        lo, hi = (start, exit_) if start < exit_ else (exit_, start)
        return -1 if b"#" in maze[lo:hi] else manhattan
    if size > 4000:
        # Wall density from three samples: dense mazes are corridor-like,
        # where the cell search beats whole-grid bitset levels.
        mid = size // 2
        sample = maze[:4096] + maze[mid - 2048 : mid + 2048] + maze[-4096:]
        if sample.count(b"#") * 100 > len(sample) * 44:
            return _cell_search(maze, width, start, exit_)

    # Bitset BFS: bit (size-1-pos) is cell pos, open cells are 1 bits.
    # Translating to '0'/'1' bytes and parsing base 2 packs the bits in C.
    avail = int(maze.translate(_BIT_TABLE), 2)
    frontier = 1 << (size - 1 - start)
    target = 1 << (size - 1 - exit_)
    avail ^= frontier
    threshold = size // 12000
    if threshold < 12:
        threshold = 12
    cap = manhattan * 3 // 2 + 256
    depth = 0
    while frontier:
        depth += 1
        frontier = (
            (frontier << 1)
            | (frontier >> 1)
            | (frontier << stride)
            | (frontier >> stride)
        ) & avail
        if frontier & target:
            return depth
        avail ^= frontier
        if depth == 24:
            if frontier.bit_count() < 12:
                return _cell_search(maze, width, start, exit_)
        elif depth % 64 == 0:
            wide = frontier.bit_count()
            # Switch only when much maze remains beyond a narrow frontier
            # (or the path has detoured far past Manhattan): near the exit
            # the frontier naturally shrinks and finishing here is cheaper
            # than restarting the cell search.
            if (wide < threshold or depth > cap) and avail.bit_count() > wide * 256:
                return _cell_search(maze, width, start, exit_)
    return -1


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(in_dir)[0]
    with open(os.path.join(in_dir, name), "rb") as handle:
        data = handle.read()
    if data.endswith(b"\n"):
        data = data[:-1]
    answers = [_solve(maze) for maze in data.split(b"\n\n")]
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join(out_dir, out_name), "wb") as handle:
        handle.write(("\n".join(map(str, answers)) + "\n").encode())


main()
