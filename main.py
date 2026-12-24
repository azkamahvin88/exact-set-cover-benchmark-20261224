import os
import sys

sys.setrecursionlimit(10000)


def greedy_gain(full, masks):
    """Plain max-gain greedy cover count (an upper bound)."""
    uncovered = full
    taken = 0
    while uncovered:
        best_set = 0
        best_gain = 0
        for s in masks:
            gain = (s & uncovered).bit_count()
            if gain > best_gain:
                best_gain = gain
                best_set = s
        uncovered &= ~best_set
        taken += 1
    return taken


def packing_bound(uncovered, co_cover):
    """Greedy maximal packing: elements no two of which share a set.

    Each packed element needs its own set, so the count lower-bounds
    any cover of `uncovered`.
    """
    count = 0
    rest = uncovered
    while rest:
        element = (rest & -rest).bit_length() - 1
        count += 1
        rest &= ~co_cover[element]
    return count


def solve_mask(full, masks):
    """Exact minimum number of `masks` covering every bit of `full`.

    Returns -1 when some bit is in no mask.  Bitmask branch and bound:
    kernel reductions (dominated sets, essential sets, redundant
    elements), connected-component splitting, greedy upper bounds and
    a packing lower bound inside an MRV element-branching search.
    """
    masks = [m & full for m in masks if m & full]
    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1
    if full in masks:
        return 1

    # Quick path: if greedy already meets a lower bound, done without
    # paying for the reduction loop (common on easy cases).
    width = full.bit_length()
    co_cover = [0] * width
    for m in masks:
        bits = m
        while bits:
            low = bits & -bits
            co_cover[low.bit_length() - 1] |= m
            bits ^= low
    upper = greedy_gain(full, masks)
    biggest = max(m.bit_count() for m in masks)
    lower = packing_bound(full, co_cover)
    counting = (full.bit_count() + biggest - 1) // biggest
    if counting > lower:
        lower = counting
    if lower >= upper:
        return upper

    # Kernel reductions, iterated to a fixed point.  `base` counts sets
    # forced into every optimal cover.
    base = 0
    while True:
        masks = list(set(masks))
        masks.sort(key=lambda x: -x.bit_count())
        maximal = []
        for m in masks:
            dominated = False
            for kept in maximal:
                if m | kept == kept:
                    dominated = True
                    break
            if not dominated:
                maximal.append(m)
        masks = maximal

        # coverers[e] = bitmask over mask indices that contain e.
        coverers = [0] * width
        for index, m in enumerate(masks):
            bits = m
            while bits:
                low = bits & -bits
                coverers[low.bit_length() - 1] |= 1 << index
                bits ^= low
        alive = [e for e in range(width) if (full >> e) & 1]

        essential = None
        for e in alive:
            c = coverers[e]
            if c and c & (c - 1) == 0:
                essential = masks[c.bit_length() - 1]
                break
        if essential is not None:
            base += 1
            full &= ~essential
            if not full:
                return base
            masks = [m & full for m in masks if m & full]
            continue

        # e is redundant when some other element f is covered only by
        # sets that also cover e: covering f then covers e for free.
        redundant = 0
        for e in alive:
            ce = coverers[e]
            for f in alive:
                if e != f and coverers[f] | ce == ce and (
                    coverers[f] != ce or f < e
                ):
                    redundant |= 1 << e
                    break
        if not redundant:
            break
        full &= ~redundant
        if not full:
            return base
        masks = [m & full for m in masks if m & full]

    # Split into connected components of the element/set incidence
    # graph; independent components are solved and summed.
    parent = list(range(width))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for m in masks:
        bits = m
        first = (bits & -bits).bit_length() - 1
        bits ^= bits & -bits
        root_first = find(first)
        while bits:
            low = bits & -bits
            root = find(low.bit_length() - 1)
            if root != root_first:
                parent[root] = root_first
            bits ^= low
    components = {}
    bits = full
    while bits:
        low = bits & -bits
        components[find(low.bit_length() - 1)] = (
            components.get(find(low.bit_length() - 1), 0) | low
        )
        bits ^= low
    if len(components) > 1:
        total = base
        for comp in components.values():
            total += solve_mask(comp, [m & comp for m in masks if m & comp])
        return total

    # Frequencies, then two greedy upper bounds: max gain and
    # rarity-weighted gain (rare elements are the hard ones).
    freq = [0] * width
    for m in masks:
        bits = m
        while bits:
            low = bits & -bits
            freq[low.bit_length() - 1] += 1
            bits ^= low
    upper = greedy_gain(full, masks)
    weight = [1.0 / f if f else 0.0 for f in freq]
    uncovered = full
    taken = 0
    while uncovered:
        best_set = 0
        best_score = -1.0
        for s in masks:
            gain_bits = s & uncovered
            if not gain_bits:
                continue
            score = 0.0
            while gain_bits:
                low = gain_bits & -gain_bits
                score += weight[low.bit_length() - 1]
                gain_bits ^= low
            if score > best_score:
                best_score = score
                best_set = s
        uncovered &= ~best_set
        taken += 1
    if taken < upper:
        upper = taken

    cover_lists = [[] for _ in range(width)]
    co_cover = [0] * width
    for m in masks:
        bits = m
        while bits:
            low = bits & -bits
            element = low.bit_length() - 1
            cover_lists[element].append(m)
            co_cover[element] |= m
            bits ^= low
    for lst in cover_lists:
        lst.sort(key=lambda x: -x.bit_count())
    biggest = max(m.bit_count() for m in masks)
    # Static MRV order: rarest element first.
    order = sorted(
        (e for e in range(width) if (full >> e) & 1), key=lambda e: freq[e]
    )
    lower = packing_bound(full, co_cover)
    counting = (full.bit_count() + biggest - 1) // biggest
    if counting > lower:
        lower = counting
    if lower >= upper:
        return base + upper

    best = upper
    seen_at_depth = {}

    def search(uncovered, depth):
        nonlocal best
        limit = best - depth
        if limit <= 1:
            return
        if (uncovered.bit_count() + biggest - 1) // biggest >= limit:
            return
        # Packing bound with early exit once it reaches the limit,
        # tried from both ends (the two greedy packings differ).
        rest = uncovered
        packed = 0
        while rest:
            element = (rest & -rest).bit_length() - 1
            packed += 1
            if packed >= limit:
                return
            rest &= ~co_cover[element]
        rest = uncovered
        packed = 0
        while rest:
            element = rest.bit_length() - 1
            packed += 1
            if packed >= limit:
                return
            rest &= ~co_cover[element]
        previous = seen_at_depth.get(uncovered)
        if previous is not None and previous <= depth:
            return
        seen_at_depth[uncovered] = depth
        for element in order:
            if (uncovered >> element) & 1:
                break
        next_depth = depth + 1
        for s in cover_lists[element]:
            remaining = uncovered & ~s
            if not remaining:
                best = next_depth
                return
            search(remaining, next_depth)
            if next_depth >= best:
                return

    search(full, 0)
    return base + best


def solve_batch(raw):
    data = list(map(int, raw.split()))
    if not data:
        return ""
    pos = 1
    answers = []
    for _ in range(data[0]):
        universe = data[pos]
        count = data[pos + 1]
        pos += 2
        masks = []
        for _ in range(count):
            size = data[pos]
            pos += 1
            mask = 0
            for element in data[pos:pos + size]:
                mask |= 1 << element
            pos += size
            masks.append(mask)
        answers.append(str(solve_mask((1 << universe) - 1, masks)))
    return "\n".join(answers) + "\n"


def main():
    # The grader hands over one file in /input and expects the answer
    # in /output under the same id; locally, stdin/stdout are used.
    try:
        names = [n for n in os.listdir("/input") if n.endswith(".in")]
    except OSError:
        names = []
    if names:
        name = sorted(names)[0]
        with open(os.path.join("/input", name), "rb") as handle:
            result = solve_batch(handle.read())
        os.makedirs("/output", exist_ok=True)
        out_name = name[:-3] + ".out"
        with open(os.path.join("/output", out_name), "w") as handle:
            handle.write(result)
    else:
        sys.stdout.write(solve_batch(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
