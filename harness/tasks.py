"""Coding tasks, from easy to hard.

Each check is a Python expression that must be true once the answer is loaded.
Each solution is a known-good answer, used only to test the checks themselves.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Task:
    level: str
    name: str  # the function or class the answer must define
    prompt: str
    checks: tuple
    solution: str
    forbid: tuple = ()  # modules or built-in functions the answer must not use

    @property
    def full_prompt(self):
        return (
            f"{self.prompt}\n\nReply with one Python code block containing the complete "
            "solution, including any imports. Use only the standard library."
        )


TASKS = [
    # --- easy ---
    Task("easy", "fibonacci",
        "Write a Python function `fibonacci(n)` that returns the nth Fibonacci number, "
        "where fibonacci(0) is 0 and fibonacci(1) is 1. It must be fast for n up to 100.",
        ("[fibonacci(i) for i in range(8)] == [0, 1, 1, 2, 3, 5, 8, 13]",
         "fibonacci(90) == 2880067194370816120"),
        """
def fibonacci(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a
"""),
    Task("easy", "is_palindrome",
        "Write a Python function `is_palindrome(s)` that returns True if the string reads the same "
        "forwards and backwards, ignoring case and any characters that are not letters or digits. "
        "An empty string is a palindrome.",
        ("is_palindrome('A man, a plan, a canal: Panama') is True",
         "is_palindrome('ab') is False",
         "is_palindrome('0P') is False",
         "is_palindrome('') is True"),
        """
def is_palindrome(s):
    t = [c.lower() for c in s if c.isalnum()]
    return t == t[::-1]
"""),
    Task("easy", "second_largest",
        "Write a Python function `second_largest(numbers)` that returns the second largest distinct "
        "value in a list, or None if there are fewer than two distinct values.",
        ("second_largest([3, 1, 4, 1, 5]) == 4",
         "second_largest([5, 5, 2]) == 2",
         "second_largest([-1, -2, -3]) == -2",
         "second_largest([7, 7]) is None",
         "second_largest([]) is None"),
        """
def second_largest(numbers):
    values = sorted(set(numbers))
    return values[-2] if len(values) > 1 else None
"""),
    Task("easy", "word_counts",
        "Write a Python function `word_counts(text)` that returns a dictionary mapping each word to how "
        "often it appears. Words are runs of letters a-z, compared in lowercase; everything else "
        "separates words.",
        ("dict(word_counts('The cat. the DOG, the end!')) == {'the': 3, 'cat': 1, 'dog': 1, 'end': 1}",
         "dict(word_counts('a-b a1b')) == {'a': 2, 'b': 2}",
         "dict(word_counts('')) == {}"),
        """
import re
from collections import Counter
def word_counts(text):
    return dict(Counter(re.findall(r'[a-z]+', text.lower())))
"""),
    Task("easy", "chunk",
        "Write a Python function `chunk(items, size)` that splits a list into a list of consecutive "
        "lists of length `size`; the last one may be shorter. Raise ValueError if size is less than 1.",
        ("chunk([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]",
         "chunk([], 3) == []",
         "chunk([1, 2], 5) == [[1, 2]]",
         "[1 for size in (0, -1) for e in [__import__('unittest').TestCase()] "
         "if e.assertRaises(ValueError, chunk, [1], size) is None] == [1, 1]"),
        """
def chunk(items, size):
    if size < 1:
        raise ValueError('size must be at least 1')
    return [items[i:i + size] for i in range(0, len(items), size)]
"""),
    Task("easy", "run_length_encode",
        "Write a Python function `run_length_encode(s)` that returns a list of (character, count) "
        "tuples for each run of equal characters, in order.",
        ("run_length_encode('aaabcc') == [('a', 3), ('b', 1), ('c', 2)]",
         "run_length_encode('abab') == [('a', 1), ('b', 1), ('a', 1), ('b', 1)]",
         "run_length_encode('') == []"),
        """
from itertools import groupby
def run_length_encode(s):
    return [(c, len(list(g))) for c, g in groupby(s)]
"""),
    # --- medium ---
    Task("medium", "merge_intervals",
        "Write a Python function `merge_intervals(intervals)` that takes a list of [start, end] lists in "
        "any order, merges those that overlap or touch at an endpoint, and returns the result as a "
        "sorted list of [start, end] lists.",
        ("merge_intervals([[5, 6], [1, 3], [3, 4], [8, 10], [9, 9]]) == [[1, 4], [5, 6], [8, 10]]",
         "merge_intervals([[1, 10], [2, 3], [4, 12]]) == [[1, 12]]",
         "merge_intervals([]) == []"),
        """
def merge_intervals(intervals):
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out
"""),
    Task("medium", "roman_to_int",
        "Write a Python function `roman_to_int(s)` that converts a Roman numeral to an integer. "
        "Raise ValueError if s is not a valid numeral from I to MMMCMXCIX in standard form.",
        ("[roman_to_int(s) for s in ('III', 'IV', 'LVIII', 'MCMXCIV', 'MMMCMXCIX')] == [3, 4, 58, 1994, 3999]",
         "all(__import__('unittest').TestCase().assertRaises(ValueError, roman_to_int, s) is None "
         "for s in ('IIII', 'IC', 'VV', 'ABC', ''))"),
        """
import re
def roman_to_int(s):
    if not s or not re.fullmatch('M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})', s):
        raise ValueError(s)
    v = [dict(I=1, V=5, X=10, L=50, C=100, D=500, M=1000)[c] for c in s]
    return sum(-a if a < b else a for a, b in zip(v, v[1:] + [0]))
"""),
    Task("medium", "group_anagrams",
        "Write a Python function `group_anagrams(words)` that groups words that are anagrams of each "
        "other. Return a list of lists. Order the groups by where their first word appears in the input, "
        "and keep the input order within each group.",
        ("group_anagrams(['eat', 'tea', 'tan', 'ate', 'nat', 'bat']) == "
         "[['eat', 'tea', 'ate'], ['tan', 'nat'], ['bat']]",
         "group_anagrams(['', 'a', '']) == [['', ''], ['a']]",
         "group_anagrams([]) == []"),
        """
def group_anagrams(words):
    groups = {}
    for w in words:
        groups.setdefault(''.join(sorted(w)), []).append(w)
    return list(groups.values())
"""),
    Task("medium", "longest_unique_substring",
        "Write a Python function `longest_unique_substring(s)` that returns the longest substring with no "
        "repeated characters. If several are equally long, return the first. It must run in linear time.",
        ("longest_unique_substring('abcabcbb') == 'abc'",
         "longest_unique_substring('pwwkew') == 'wke'",
         "longest_unique_substring('abba') == 'ab'",
         "longest_unique_substring('') == ''",
         "len(longest_unique_substring(''.join(map(chr, range(1000, 21000))) * 5)) == 20000"),
        """
def longest_unique_substring(s):
    last, start, best = {}, 0, (0, 0)
    for i, c in enumerate(s):
        if last.get(c, -1) >= start:
            start = last[c] + 1
        last[c] = i
        if i + 1 - start > best[1] - best[0]:
            best = (start, i + 1)
    return s[best[0]:best[1]]
"""),
    Task("medium", "spiral_order",
        "Write a Python function `spiral_order(matrix)` that returns the elements of a rectangular matrix "
        "(a list of rows) in clockwise spiral order, starting at the top left. The matrix may be empty.",
        ("spiral_order([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) == [1, 2, 3, 6, 9, 8, 7, 4, 5]",
         "spiral_order([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]]) == [1, 2, 3, 4, 8, 12, 11, 10, 9, 5, 6, 7]",
         "spiral_order([[1], [2], [3]]) == [1, 2, 3]",
         "spiral_order([[1, 2, 3]]) == [1, 2, 3]",
         "spiral_order([]) == []"),
        """
def spiral_order(matrix):
    rows, out = [list(r) for r in matrix], []
    while rows:
        out += rows.pop(0)
        rows = [list(r) for r in zip(*rows)][::-1]
    return out
"""),
    Task("medium", "coin_change",
        "Write a Python function `coin_change(coins, amount)` that returns the smallest number of coins "
        "needed to make the amount, using each coin value any number of times, or -1 if it is impossible. "
        "It must be fast for amounts up to 10,000.",
        ("coin_change([1, 2, 5], 11) == 3",
         "coin_change([1, 3, 4], 6) == 2",
         "coin_change([2], 3) == -1",
         "coin_change([5], 0) == 0",
         "coin_change([186, 419, 83, 408], 6249) == 20"),
        """
def coin_change(coins, amount):
    best = [0] + [float('inf')] * amount
    for i in range(1, amount + 1):
        best[i] = min((best[i - c] + 1 for c in coins if c <= i), default=float('inf'))
    return -1 if best[amount] == float('inf') else best[amount]
"""),
    Task("medium", "LRUCache",
        "Write a Python class `LRUCache` with a constructor `LRUCache(capacity)` and methods `get(key)`, "
        "which returns the value or -1 if missing, and `put(key, value)`. When a put would exceed the "
        "capacity, remove the least recently used key. Both get and put count as use.",
        ("(lambda c: [c.put(1, 1), c.put(2, 2), c.get(1), c.put(3, 3), c.get(2), c.put(4, 4), "
         "c.get(1), c.get(3), c.get(4)])(LRUCache(2)) == [None, None, 1, None, -1, None, -1, 3, 4]",
         "(lambda c: [c.put(1, 1), c.put(2, 2), c.put(1, 10), c.put(3, 3), c.get(1), c.get(2)])"
         "(LRUCache(2))[-2:] == [10, -1]"),
        """
from collections import OrderedDict
class LRUCache:
    def __init__(self, capacity):
        self.capacity, self.data = capacity, OrderedDict()
    def get(self, key):
        if key not in self.data:
            return -1
        self.data.move_to_end(key)
        return self.data[key]
    def put(self, key, value):
        self.data[key] = value
        self.data.move_to_end(key)
        if len(self.data) > self.capacity:
            self.data.popitem(last=False)
"""),
    # --- hard ---
    Task("hard", "eval_expr",
        "Write a Python function `eval_expr(s)` that evaluates an arithmetic expression string with "
        "+, -, *, /, parentheses, spaces, decimal numbers and unary minus, using normal precedence. "
        "Return a number. Do not use eval, exec, compile or the ast module.",
        ("abs(eval_expr('2*(3+4) - 10/4') - 11.5) < 1e-9",
         "eval_expr('8-3-2') == 3",
         "eval_expr('-(2+3)*2') == -10",
         "eval_expr('2*-3') == -6",
         "abs(eval_expr('1.5 + 2.25') - 3.75) < 1e-9"),
        """
import re
def eval_expr(s):
    t = re.findall(r'[\\d.]+|[-+*/()]', s)
    def atom():
        x = t.pop(0)
        if x == '-':
            return -atom()
        if x == '(':
            v = add()
            t.pop(0)
            return v
        return float(x)
    def mul():
        v = atom()
        while t and t[0] in '*/':
            v = v * atom() if t.pop(0) == '*' else v / atom()
        return v
    def add():
        v = mul()
        while t and t[0] in '+-':
            v = v + mul() if t.pop(0) == '+' else v - mul()
        return v
    return add()
""", forbid=("eval", "exec", "compile", "ast")),
    Task("hard", "topo_order",
        "Write a Python function `topo_order(n, edges)` for a directed graph with nodes 0 to n-1, where "
        "each edge (a, b) means a must come before b. Return a list of all nodes in a valid order, "
        "or an empty list if the graph has a cycle. It must handle 5,000 nodes in one long chain.",
        ("(lambda E: (lambda o: sorted(o) == list(range(6)) and all(o.index(a) < o.index(b) for a, b in E))"
         "(topo_order(6, E)))([(5, 2), (5, 0), (4, 0), (4, 1), (2, 3), (3, 1)])",
         "sorted(topo_order(3, [])) == [0, 1, 2]",
         "topo_order(3, [(0, 1), (1, 2), (2, 1)]) == []",
         "topo_order(5000, [(i, i + 1) for i in range(4999)]) == list(range(5000))"),
        """
def topo_order(n, edges):
    nxt, deg = [[] for _ in range(n)], [0] * n
    for a, b in edges:
        nxt[a].append(b)
        deg[b] += 1
    order = [i for i in range(n) if not deg[i]]
    for a in order:
        for b in nxt[a]:
            deg[b] -= 1
            if not deg[b]:
                order.append(b)
    return order if len(order) == n else []
"""),
    Task("hard", "parse_csv_line",
        "Write a Python function `parse_csv_line(line)` that splits one CSV line into a list of strings. "
        "Fields are separated by commas. A field may be wrapped in double quotes, in which case it may "
        "contain commas, and two double quotes in a row inside it mean one literal double quote. Keep "
        "spaces as they are. Do not use the csv module.",
        ("parse_csv_line('a,b,c') == ['a', 'b', 'c']",
         "parse_csv_line('a,,') == ['a', '', '']",
         "parse_csv_line('\"x,y\", z') == ['x,y', ' z']",
         "parse_csv_line('\"say \"\"hi\"\"\",1') == ['say \"hi\"', '1']",
         "parse_csv_line('\"\",\"\"\"\"') == ['', '\"']"),
        """
def parse_csv_line(line):
    out, cur, quoted, i = [], '', False, 0
    while i < len(line):
        c = line[i]
        if quoted:
            if c == '"' and line[i + 1:i + 2] == '"':
                cur += '"'
                i += 1
            elif c == '"':
                quoted = False
            else:
                cur += c
        elif c == '"':
            quoted = True
        elif c == ',':
            out.append(cur)
            cur = ''
        else:
            cur += c
        i += 1
    return out + [cur]
""", forbid=("csv",)),
    Task("hard", "decode_string",
        "Write a Python function `decode_string(s)` that expands strings where k[text] means text "
        "repeated k times. Brackets can be nested and k can have several digits. For example, "
        "'3[a2[c]]x' becomes 'accaccaccx'.",
        ("decode_string('3[a2[c]]x') == 'accaccaccx'",
         "decode_string('10[ab]') == 'ab' * 10",
         "decode_string('2[abc]3[cd]ef') == 'abcabccdcdcdef'",
         "decode_string('') == ''"),
        """
def decode_string(s):
    stack, cur, k = [], '', 0
    for c in s:
        if c.isdigit():
            k = k * 10 + int(c)
        elif c == '[':
            stack.append((cur, k))
            cur, k = '', 0
        elif c == ']':
            before, n = stack.pop()
            cur = before + cur * n
        else:
            cur += c
    return cur
"""),
    Task("hard", "regex_match",
        "Write a Python function `regex_match(s, p)` that returns True if pattern p matches the whole "
        "string s. In the pattern, '.' matches any one character and '*' means zero or more of the "
        "character before it. It must not take exponential time. Do not use the re module.",
        ("regex_match('aa', 'a') is False",
         "regex_match('aab', 'c*a*b') is True",
         "regex_match('mississippi', 'mis*is*p*.') is False",
         "regex_match('ab', '.*') is True",
         "regex_match('', 'a*b*') is True",
         "regex_match('a' * 40, 'a*' * 20 + 'b') is False"),
        """
from functools import lru_cache
def regex_match(s, p):
    @lru_cache(None)
    def go(i, j):
        if j == len(p):
            return i == len(s)
        one = i < len(s) and p[j] in (s[i], '.')
        if p[j + 1:j + 2] == '*':
            return go(i, j + 2) or (one and go(i + 1, j))
        return one and go(i + 1, j + 1)
    return go(0, 0)
""", forbid=("re",)),
    Task("hard", "min_window",
        "Write a Python function `min_window(s, t)` that returns the shortest substring of s containing "
        "every character of t, including repeats, or an empty string if there is none. If several are "
        "equally short, return the first. It must run in linear time.",
        ("min_window('ADOBECODEBANC', 'ABC') == 'BANC'",
         "min_window('aa', 'aa') == 'aa'",
         "min_window('a', 'aa') == ''",
         "min_window('abba', 'ab') == 'ab'",
         "min_window('x' * 50000 + 'ab' + 'x' * 50000, 'ba') == 'ab'"),
        """
from collections import Counter
def min_window(s, t):
    need, missing, left, best = Counter(t), len(t), 0, ''
    for i, c in enumerate(s):
        missing -= need[c] > 0
        need[c] -= 1
        while not missing and left <= i:
            if not best or i + 1 - left < len(best):
                best = s[left:i + 1]
            need[s[left]] += 1
            missing += need[s[left]] > 0
            left += 1
    return best
"""),
    Task("hard", "justify_text",
        "Write a Python function `justify_text(words, width)` that packs as many words as possible onto "
        "each line and returns a list of lines, each exactly `width` characters long. Spread extra spaces "
        "between words as evenly as possible, with the leftmost gaps getting any remainder. The last line "
        "and lines with a single word are left-aligned and padded with spaces on the right. No word is "
        "longer than width.",
        ("justify_text(['This', 'is', 'an', 'example', 'of', 'text', 'justification.'], 16) == "
         "['This    is    an', 'example  of text', 'justification.  ']",
         "justify_text(['What', 'must', 'be', 'acknowledgment', 'shall', 'be'], 16) == "
         "['What   must   be', 'acknowledgment  ', 'shall be        ']",
         "justify_text(['a'], 3) == ['a  ']"),
        """
def justify_text(words, width):
    lines, cur = [], []
    for w in words:
        if cur and sum(map(len, cur)) + len(cur) + len(w) > width:
            lines.append(cur)
            cur = []
        cur.append(w)
    out = []
    for line in lines:
        gaps = len(line) - 1
        if not gaps:
            out.append(line[0].ljust(width))
            continue
        q, r = divmod(width - sum(map(len, line)), gaps)
        out.append(''.join(w + ' ' * (q + (i < r)) for i, w in enumerate(line[:-1])) + line[-1])
    return out + [' '.join(cur).ljust(width)]
"""),
]
