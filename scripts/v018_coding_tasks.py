"""30 self-contained algorithmic Python coding tasks with deterministic unit tests."""

CODING_TASKS = [
    (
        "min_window_subseq",
        "Write a Python function `min_window(s: str, t: str) -> str` returning the minimum contiguous substring of `s` containing `t` as a subsequence (empty string if impossible, earliest start on tie).",
        """
assert min_window("abcdebdde", "bde") == "bcde"
assert min_window("jmeqksfrsdcmsiwvaovztaqenprpvnbstl", "u") == ""
assert min_window("cnhczmccqouqadqtmjjzl", "mm") == "mccqouqadqtm"
assert min_window("abacaba", "aba") == "aba"
assert min_window("aaaaaa", "aaa") == "aaa"
""",
    ),
    (
        "edit_distance",
        "Write `edit_distance(a: str, b: str) -> int` computing Levenshtein edit distance (insert, delete, replace).",
        """
assert edit_distance("horse", "ros") == 3
assert edit_distance("intention", "execution") == 5
assert edit_distance("", "abc") == 3
assert edit_distance("same", "same") == 0
""",
    ),
    (
        "longest_increasing_subseq",
        "Write `lis_length(nums: list[int]) -> int` returning the length of the strictly longest increasing subsequence in O(n log n).",
        """
assert lis_length([10, 9, 2, 5, 3, 7, 101, 18]) == 4
assert lis_length([0, 1, 0, 3, 2, 3]) == 4
assert lis_length([7, 7, 7, 7]) == 1
assert lis_length([]) == 0
""",
    ),
    (
        "merge_intervals",
        "Write `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` merging all overlapping closed intervals sorted by start.",
        """
assert merge_intervals([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]
assert merge_intervals([[1, 4], [4, 5]]) == [[1, 5]]
assert merge_intervals([[5, 6], [1, 2], [2, 5]]) == [[1, 6]]
assert merge_intervals([]) == []
""",
    ),
    (
        "lru_cache",
        "Write class `LRUCache` with `__init__(self, capacity: int)`, `get(self, key: int) -> int` (-1 if absent), and `put(self, key: int, value: int) -> None` in O(1).",
        """
c = LRUCache(2)
c.put(1, 1)
c.put(2, 2)
assert c.get(1) == 1
c.put(3, 3)
assert c.get(2) == -1
c.put(4, 4)
assert c.get(1) == -1
assert c.get(3) == 3
assert c.get(4) == 4
""",
    ),
    (
        "dijkstra_shortest",
        "Write `shortest_path(n: int, edges: list[tuple[int, int, int]], src: int, dst: int) -> int` on a directed weighted graph (non-negative weights, nodes 0..n-1), returning -1 if unreachable.",
        """
assert shortest_path(4, [(0, 1, 1), (1, 2, 2), (0, 2, 5), (2, 3, 1)], 0, 3) == 4
assert shortest_path(3, [(0, 1, 4)], 0, 2) == -1
assert shortest_path(2, [(0, 1, 0)], 0, 0) == 0
""",
    ),
    (
        "topo_sort_cycle",
        "Write `can_finish(num_courses: int, prerequisites: list[list[int]]) -> bool` returning True iff all courses can be completed (no cycle, pair [a, b] means b before a).",
        """
assert can_finish(2, [[1, 0]]) is True
assert can_finish(2, [[1, 0], [0, 1]]) is False
assert can_finish(4, [[1, 0], [2, 1], [3, 2]]) is True
assert can_finish(3, [[0, 1], [1, 2], [2, 0]]) is False
""",
    ),
    (
        "union_find_components",
        "Write `count_components(n: int, edges: list[tuple[int, int]]) -> int` returning the number of connected components in an undirected graph with nodes 0..n-1.",
        """
assert count_components(5, [(0, 1), (1, 2), (3, 4)]) == 2
assert count_components(5, [(0, 1), (1, 2), (2, 3), (3, 4)]) == 1
assert count_components(4, []) == 4
""",
    ),
    (
        "eval_rpn",
        "Write `eval_rpn(tokens: list[str]) -> int` evaluating Reverse Polish Notation with +, -, *, / (division truncates toward zero).",
        """
assert eval_rpn(["2", "1", "+", "3", "*"]) == 9
assert eval_rpn(["4", "13", "5", "/", "+"]) == 6
assert eval_rpn(["10", "6", "9", "3", "+", "-11", "*", "/", "*", "17", "+", "5", "+"]) == 22
""",
    ),
    (
        "basic_calculator",
        "Write `calculate(s: str) -> int` evaluating an integer arithmetic expression with +, -, *, /, spaces, and parentheses (integer division truncates toward zero).",
        """
assert calculate("3+2*2") == 7
assert calculate(" (1 + (4 + 5 + 2) - 3) + (6 + 8) ") == 23
assert calculate("2*(5+5*2)/3+(6/2+8)") == 21
assert calculate("-3 + 5 * (-2)") == -13
""",
    ),
    (
        "regex_match",
        "Write `is_match(s: str, p: str) -> bool` implementing full-string regex matching supporting '.' (any single char) and '*' (zero or more of preceding element).",
        """
assert is_match("aa", "a") is False
assert is_match("aa", "a*") is True
assert is_match("ab", ".*") is True
assert is_match("aab", "c*a*b") is True
assert is_match("mississippi", "mis*is*p*.") is False
""",
    ),
    (
        "coin_change_min",
        "Write `coin_change(coins: list[int], amount: int) -> int` returning the fewest coins to make `amount` or -1 if impossible.",
        """
assert coin_change([1, 2, 5], 11) == 3
assert coin_change([2], 3) == -1
assert coin_change([1], 0) == 0
assert coin_change([186, 419, 83, 408], 6249) == 20
""",
    ),
    (
        "word_break",
        "Write `word_break(s: str, word_dict: list[str]) -> bool` returning True iff `s` can be segmented into a sequence of dictionary words.",
        """
assert word_break("leetcode", ["leet", "code"]) is True
assert word_break("applepenapple", ["apple", "pen"]) is True
assert word_break("catsandog", ["cats", "dog", "sand", "and", "cat"]) is False
""",
    ),
    (
        "trap_rain_water",
        "Write `trap(height: list[int]) -> int` computing how much water can be trapped after raining.",
        """
assert trap([0, 1, 0, 2, 1, 0, 1, 3, 2, 1, 2, 1]) == 6
assert trap([4, 2, 0, 3, 2, 5]) == 9
assert trap([]) == 0
""",
    ),
    (
        "largest_rectangle_hist",
        "Write `largest_rectangle_area(heights: list[int]) -> int` returning the area of the largest rectangle in a histogram in O(n).",
        """
assert largest_rectangle_area([2, 1, 5, 6, 2, 3]) == 10
assert largest_rectangle_area([2, 4]) == 4
assert largest_rectangle_area([1, 1, 1, 1]) == 4
""",
    ),
    (
        "sliding_window_max",
        "Write `max_sliding_window(nums: list[int], k: int) -> list[int]` returning the maximum in every contiguous window of size `k` in O(n).",
        """
assert max_sliding_window([1, 3, -1, -3, 5, 3, 6, 7], 3) == [3, 3, 5, 5, 6, 7]
assert max_sliding_window([1], 1) == [1]
assert max_sliding_window([9, 11], 2) == [11]
""",
    ),
    (
        "median_two_sorted",
        "Write `find_median_sorted_arrays(a: list[int], b: list[int]) -> float` returning the median of two sorted arrays in O(log(min(m, n))).",
        """
assert abs(find_median_sorted_arrays([1, 3], [2]) - 2.0) < 1e-9
assert abs(find_median_sorted_arrays([1, 2], [3, 4]) - 2.5) < 1e-9
assert abs(find_median_sorted_arrays([], [5]) - 5.0) < 1e-9
""",
    ),
    (
        "kth_largest",
        "Write `find_kth_largest(nums: list[int], k: int) -> int` returning the k-th largest element (1-indexed).",
        """
assert find_kth_largest([3, 2, 1, 5, 6, 4], 2) == 5
assert find_kth_largest([3, 2, 3, 1, 2, 4, 5, 5, 6], 4) == 4
assert find_kth_largest([-1, -2, 0], 1) == 0
""",
    ),
    (
        "trie_prefix",
        "Write class `Trie` supporting `insert(self, word: str)`, `search(self, word: str) -> bool`, and `starts_with(self, prefix: str) -> bool`.",
        """
tr = Trie()
tr.insert("apple")
assert tr.search("apple") is True
assert tr.search("app") is False
assert tr.starts_with("app") is True
tr.insert("app")
assert tr.search("app") is True
""",
    ),
    (
        "fenwick_range_sum",
        "Write class `NumArray` initialized with `nums: list[int]`, supporting `update(self, index: int, val: int)` and `sum_range(self, left: int, right: int) -> int` (inclusive) in O(log n).",
        """
na = NumArray([1, 3, 5])
assert na.sum_range(0, 2) == 9
na.update(1, 2)
assert na.sum_range(0, 2) == 8
assert na.sum_range(1, 2) == 7
""",
    ),
    (
        "longest_palindromic_substr",
        "Write `longest_palindrome(s: str) -> str` returning the longest palindromic substring of `s`.",
        """
r1 = longest_palindrome("babad")
assert r1 in ("bab", "aba")
assert longest_palindrome("cbbd") == "bb"
assert longest_palindrome("racecar") == "racecar"
assert longest_palindrome("a") == "a"
""",
    ),
    (
        "subarray_sum_equals_k",
        "Write `subarray_sum(nums: list[int], k: int) -> int` returning the count of contiguous subarrays whose sum equals `k` in O(n).",
        """
assert subarray_sum([1, 1, 1], 2) == 2
assert subarray_sum([1, 2, 3], 3) == 2
assert subarray_sum([1, -1, 0], 0) == 3
""",
    ),
    (
        "spiral_matrix",
        "Write `spiral_order(matrix: list[list[int]]) -> list[int]` returning all elements of an m x n matrix in clockwise spiral order.",
        """
assert spiral_order([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) == [1, 2, 3, 6, 9, 8, 7, 4, 5]
assert spiral_order([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]]) == [1, 2, 3, 4, 8, 12, 11, 10, 9, 5, 6, 7]
assert spiral_order([[42]]) == [42]
""",
    ),
    (
        "decode_ways",
        "Write `num_decodings(s: str) -> int` returning the number of ways to decode a digit string ('1'->A .. '26'->Z).",
        """
assert num_decodings("12") == 2
assert num_decodings("226") == 3
assert num_decodings("06") == 0
assert num_decodings("11106") == 2
""",
    ),
    (
        "burst_balloons",
        "Write `max_coins(nums: list[int]) -> int` returning maximum coins obtained by bursting balloons wisely.",
        """
assert max_coins([3, 1, 5, 8]) == 167
assert max_coins([1, 5]) == 10
assert max_coins([7]) == 7
""",
    ),
    (
        "knapsack_01",
        "Write `knapsack(weights: list[int], values: list[int], cap: int) -> int` returning maximum total value for 0/1 knapsack.",
        """
assert knapsack([1, 3, 4, 5], [1, 4, 5, 7], 7) == 9
assert knapsack([2, 3, 4], [3, 4, 5], 5) == 7
assert knapsack([10], [100], 5) == 0
""",
    ),
    (
        "kmp_search",
        "Write `find_all_occurrences(text: str, pattern: str) -> list[int]` returning all starting indices where `pattern` occurs in `text` (including overlaps) in O(n + m).",
        """
assert find_all_occurrences("ababa", "aba") == [0, 2]
assert find_all_occurrences("aaaaa", "aa") == [0, 1, 2, 3]
assert find_all_occurrences("hello", "world") == []
""",
    ),
    (
        "min_spanning_tree",
        "Write `mst_cost(n: int, edges: list[tuple[int, int, int]]) -> int` returning the minimum spanning tree total weight for an undirected graph on nodes 0..n-1, or -1 if disconnected.",
        """
assert mst_cost(4, [(0, 1, 10), (0, 2, 6), (0, 3, 5), (1, 3, 15), (2, 3, 4)]) == 19
assert mst_cost(3, [(0, 1, 5)]) == -1
assert mst_cost(1, []) == 0
""",
    ),
    (
        "json_flatten",
        "Write `flatten_dict(d: dict, sep: str = '.') -> dict` recursively flattening nested dicts (non-dict values including lists stay as leaf values).",
        """
assert flatten_dict({"a": 1, "b": {"c": 2, "d": {"e": 3}}}) == {"a": 1, "b.c": 2, "b.d.e": 3}
assert flatten_dict({"x": [1, 2], "y": {}}) == {"x": [1, 2]}
""",
    ),
    (
        "rate_limiter_sliding",
        "Write class `SlidingWindowLimiter(limit: int, window_sec: float)` with `allow(self, now: float) -> bool` allowing at most `limit` calls strictly within `(now - window_sec, now]`.",
        """
rl = SlidingWindowLimiter(2, 10.0)
assert rl.allow(1.0) is True
assert rl.allow(5.0) is True
assert rl.allow(9.0) is False
assert rl.allow(11.0) is True
assert rl.allow(12.0) is False
assert rl.allow(15.0) is True
""",
    ),
]
