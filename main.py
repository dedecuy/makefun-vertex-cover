"""Exact minimum vertex cover sizes for a batch of undirected graphs.

For each graph the answer is |V_active| - alpha, where alpha is the size of
a maximum independent set.  Alpha is found exactly:

* vertices of degree at most one are peeled first (a leaf, or an isolated
  vertex, belongs to some maximum independent set, so taking it and deleting
  it together with its neighbours is safe);
* the remaining graph is split into connected components, solved apart;
* each component is solved as a maximum clique problem on the complement
  graph with a greedy-colouring upper bound (Tomita-style branch and bound
  over Python integer bitmasks).  Vertices are ordered by increasing degree,
  which makes both the initial greedy independent set and the colouring
  bound strong on sparse and dense graphs alike.

Input (grading): the single file in /input, named <id>.in; the answers are
written to /output/<id>.out, one integer per line.  With no /input file the
batch is read from standard input and the answers printed, so the public
sample can be checked with a plain pipe.
"""

import os
import sys


def _components(adj, mask):
    """Yield the vertex mask of each connected component inside mask."""
    while mask:
        seed = mask & -mask
        comp = seed
        frontier = seed
        while frontier:
            nxt = 0
            f = frontier
            while f:
                lsb = f & -f
                nxt |= adj[lsb.bit_length() - 1]
                f ^= lsb
            nxt &= mask & ~comp
            comp |= nxt
            frontier = nxt
        yield comp
        mask &= ~comp


def _alpha_component(adj, mask):
    """Maximum independent set size of one component, via complement clique."""
    verts = []
    m = mask
    while m:
        lsb = m & -m
        verts.append(lsb.bit_length() - 1)
        m ^= lsb
    n = len(verts)
    if n == 0:
        return 0
    verts.sort(key=lambda v: (adj[v] & mask).bit_count())
    pos = [-1] * 40
    for i, v in enumerate(verts):
        pos[v] = i
    full = (1 << n) - 1
    # cm[i] = neighbours of i in the complement graph (relabelled vertices):
    # exactly the vertices that may still join an independent set with i.
    cm = [0] * n
    for i, v in enumerate(verts):
        pm = 0
        nb = adj[v] & mask
        while nb:
            lsb = nb & -nb
            pm |= 1 << pos[lsb.bit_length() - 1]
            nb ^= lsb
        cm[i] = full ^ pm ^ (1 << i)

    # Greedy independent set, lowest degree first: the starting incumbent.
    best = 0
    cand = full
    for v in range(n):
        if (cand >> v) & 1:
            best += 1
            cand &= cm[v]

    def expand(p, depth):
        # Colour-sort p: colour classes are independent sets of the
        # complement graph, so depth + colour bounds any clique inside p.
        nonlocal best
        order = []
        colors = []
        uncolored = p
        color = 0
        while uncolored:
            color += 1
            avail = uncolored
            while avail:
                lsb = avail & -avail
                v = lsb.bit_length() - 1
                order.append(v)
                colors.append(color)
                uncolored &= ~lsb
                avail &= ~(cm[v] | lsb)
        for i in range(len(order) - 1, -1, -1):
            if depth + colors[i] <= best:
                return
            v = order[i]
            new_p = p & cm[v]
            if new_p:
                expand(new_p, depth + 1)
            elif depth + 1 > best:
                best = depth + 1
            p &= ~(1 << v)

    expand(full, 0)
    return best


def _cover_size(adj, n):
    mask = 0
    for v in range(n):
        if adj[v]:
            mask |= 1 << v
    active = mask.bit_count()
    if not active:
        return 0
    # Peel vertices of degree at most one into the independent set.
    peeled = 0
    while mask:
        low = -1
        m = mask
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            m ^= lsb
            if (adj[v] & mask).bit_count() <= 1:
                low = v
                break
        if low < 0:
            break
        peeled += 1
        mask &= ~((1 << low) | adj[low])
    alpha = peeled
    for comp in _components(adj, mask):
        alpha += _alpha_component(adj, comp)
    return active - alpha


def solve(data):
    it = iter(map(int, data.split()))
    try:
        t = next(it)
    except StopIteration:
        return ""
    out = []
    for _ in range(t):
        n = next(it)
        m = next(it)
        adj = [0] * n
        for _ in range(m):
            u = next(it)
            v = next(it)
            adj[u] |= 1 << v
            adj[v] |= 1 << u
        out.append(str(_cover_size(adj, n)))
    return "\n".join(out) + "\n"


def main():
    try:
        names = [f for f in os.listdir("/input") if f.endswith(".in")]
    except OSError:
        names = []
    if names:
        name = names[0]
        with open(os.path.join("/input", name), "rb") as fh:
            data = fh.read()
        os.makedirs("/output", exist_ok=True)
        with open(os.path.join("/output", name[:-3] + ".out"), "w") as fh:
            fh.write(solve(data))
    else:
        sys.stdout.write(solve(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
