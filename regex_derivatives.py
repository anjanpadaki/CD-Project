"""
Regex engine and lexer using Brzozowski derivatives (lazy DFA construction).

Idea:
  The DERIVATIVE of a regex R with respect to a character c is a new regex
  that matches every string w such that  c + w  is matched by R.
      e.g.  d/da (abc) = bc        d/dx (abc) = EMPTY (no match)

  To match a string s:  take the derivative for each character in turn,
  then check if the final regex is NULLABLE (accepts the empty string).

  Every distinct regex we reach is a DFA state. We cache transitions, so the
  DFA is built lazily - only the states the input actually needs.
  This is the technique used by .NET 7's NonBacktracking regex engine
  (Moseley et al., "Derivative Based Nonbacktracking Real-World Regex
  Matching with Backtracking Semantics", PLDI 2023).

  Because it never backtracks, patterns like (a+)+b that freeze Python's
  built-in `re` module run in linear time here.

Run:  python regex_derivatives.py
"""

import re
import sys
import time
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# 1. Regex AST
# ---------------------------------------------------------------------------

class Regex:
    pass


@dataclass(frozen=True)
class Empty(Regex):          # matches nothing (the "dead" state)
    def __repr__(self): return "∅"


@dataclass(frozen=True)
class Eps(Regex):            # matches only the empty string ""
    def __repr__(self): return "ε"


@dataclass(frozen=True)
class Chars(Regex):          # one character from a set (or NOT in a set)
    chars: frozenset
    negated: bool = False

    def matches(self, c):
        return (c in self.chars) != self.negated

    def __repr__(self):
        if not self.negated and len(self.chars) == 1:
            return next(iter(self.chars))
        if self.negated and not self.chars:
            return "."
        body = "".join(sorted(self.chars))
        return f"[{'^' if self.negated else ''}{body}]"


@dataclass(frozen=True)
class Cat(Regex):            # r followed by s
    left: Regex
    right: Regex

    def __repr__(self): return f"{self.left!r}{self.right!r}"


@dataclass(frozen=True)
class Alt(Regex):            # any one of several alternatives
    options: frozenset       # a set => order and duplicates don't matter

    def __repr__(self):
        return "(" + "|".join(sorted(map(repr, self.options))) + ")"


@dataclass(frozen=True)
class Star(Regex):           # zero or more repetitions
    inner: Regex

    def __repr__(self):
        s = repr(self.inner)
        if len(s) == 1 or isinstance(self.inner, (Alt, Chars)):
            return f"{s}*"
        return f"({s})*"


EMPTY, EPS = Empty(), Eps()


# ---------------------------------------------------------------------------
# 2. Smart constructors
#    They simplify as they build (e.g. r|∅ = r, rε = r, (r*)* = r*).
#    Brzozowski proved that with these simplifications, a regex has only a
#    FINITE number of distinct derivatives -> the DFA is finite.
# ---------------------------------------------------------------------------

def cat(r, s):
    if r == EMPTY or s == EMPTY:
        return EMPTY
    if r == EPS:
        return s
    if s == EPS:
        return r
    if isinstance(r, Cat):                       # (ab)c  ->  a(bc)
        return cat(r.left, cat(r.right, s))
    return Cat(r, s)


def alt(*regexes):
    opts = set()
    for r in regexes:
        if isinstance(r, Alt):
            opts |= r.options                    # flatten nested alternations
        elif r != EMPTY:                         # r | ∅ = r
            opts.add(r)
    if not opts:
        return EMPTY
    if len(opts) == 1:
        return opts.pop()
    return Alt(frozenset(opts))


def star(r):
    if r in (EMPTY, EPS):
        return EPS
    if isinstance(r, Star):                      # (r*)* = r*
        return r
    return Star(r)


# ---------------------------------------------------------------------------
# 3. The two core functions: nullable() and derivative()
# ---------------------------------------------------------------------------

def nullable(r):
    """Does r accept the empty string?"""
    if isinstance(r, Eps) or isinstance(r, Star):
        return True
    if isinstance(r, Cat):
        return nullable(r.left) and nullable(r.right)
    if isinstance(r, Alt):
        return any(nullable(o) for o in r.options)
    return False                                  # Empty, Chars


def derivative(r, c):
    """The regex matching what can follow character c in r."""
    if isinstance(r, (Empty, Eps)):
        return EMPTY
    if isinstance(r, Chars):
        return EPS if r.matches(c) else EMPTY
    if isinstance(r, Alt):                        # d(r|s) = dr | ds
        return alt(*(derivative(o, c) for o in r.options))
    if isinstance(r, Star):                       # d(r*) = (dr) r*
        return cat(derivative(r.inner, c), r)
    if isinstance(r, Cat):                        # d(rs) = (dr)s | ds  if r nullable
        first = cat(derivative(r.left, c), r.right)
        if nullable(r.left):
            return alt(first, derivative(r.right, c))
        return first
    raise TypeError(r)


# ---------------------------------------------------------------------------
# 4. Parser: regex string -> AST   (recursive descent)
#    Grammar:
#      alt    := concat ('|' concat)*
#      concat := repeat*
#      repeat := atom ('*' | '+' | '?')*
#      atom   := char | '.' | '(' alt ')' | '[' class ']' | '\' escape
# ---------------------------------------------------------------------------

ESCAPES = {
    "d": Chars(frozenset("0123456789")),
    "w": Chars(frozenset("abcdefghijklmnopqrstuvwxyz"
                         "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")),
    "s": Chars(frozenset(" \t\n\r")),
}


class Parser:
    def __init__(self, text):
        self.text, self.pos = text, 0

    def peek(self):
        return self.text[self.pos] if self.pos < len(self.text) else None

    def take(self):
        c = self.text[self.pos]
        self.pos += 1
        return c

    def parse(self):
        r = self.parse_alt()
        if self.peek() is not None:
            raise SyntaxError(f"unexpected {self.peek()!r} at {self.pos}")
        return r

    def parse_alt(self):
        options = [self.parse_concat()]
        while self.peek() == "|":
            self.take()
            options.append(self.parse_concat())
        return alt(*options)

    def parse_concat(self):
        r = EPS
        while self.peek() not in (None, "|", ")"):
            r = cat(r, self.parse_repeat())
        return r

    def parse_repeat(self):
        r = self.parse_atom()
        while self.peek() in ("*", "+", "?"):
            op = self.take()
            if op == "*":
                r = star(r)
            elif op == "+":
                r = cat(r, star(r))               # r+ = r r*
            else:
                r = alt(r, EPS)                   # r? = r | ε
        return r

    def parse_atom(self):
        c = self.take()
        if c == "(":
            r = self.parse_alt()
            if self.peek() != ")":
                raise SyntaxError("missing )")
            self.take()
            return r
        if c == "[":
            return self.parse_class()
        if c == ".":
            return Chars(frozenset(), negated=True)   # "not in {}" = any char
        if c == "\\":
            e = self.take()
            return ESCAPES.get(e, Chars(frozenset(e)))
        return Chars(frozenset(c))

    def parse_class(self):
        negated = self.peek() == "^"
        if negated:
            self.take()
        chars = set()
        while self.peek() != "]":
            if self.peek() is None:
                raise SyntaxError("missing ]")
            c = self.take()
            if c == "\\":
                e = self.take()
                chars |= ESCAPES[e].chars if e in ESCAPES else {e}
            elif self.peek() == "-" and self.text[self.pos + 1] != "]":
                self.take()
                end = self.take()
                chars |= {chr(x) for x in range(ord(c), ord(end) + 1)}
            else:
                chars.add(c)
        self.take()
        return Chars(frozenset(chars), negated)


def parse(text):
    return Parser(text).parse()


# ---------------------------------------------------------------------------
# 5. Matcher with a lazily built, cached DFA
# ---------------------------------------------------------------------------

class DerivativeRegex:
    def __init__(self, pattern):
        self.pattern = pattern
        self.start = parse(pattern)
        self.transitions = {}                 # (state, char) -> state

    def step(self, state, c):
        key = (state, c)
        if key not in self.transitions:       # build this DFA edge on demand
            self.transitions[key] = derivative(state, c)
        return self.transitions[key]

    def fullmatch(self, s):
        state = self.start
        for c in s:
            state = self.step(state, c)
            if state == EMPTY:                # dead state: stop early
                return False
        return nullable(state)

    def states(self):
        return {self.start} | {k[0] for k in self.transitions} | set(self.transitions.values())


def build_full_dfa(pattern, alphabet):
    """Explore the complete DFA over a given alphabet (for printing)."""
    start = parse(pattern)
    ids, edges, todo = {start: 0}, [], [start]
    while todo:
        s = todo.pop()
        for c in alphabet:
            t = derivative(s, c)
            if t == EMPTY:
                continue
            if t not in ids:
                ids[t] = len(ids)
                todo.append(t)
            edges.append((ids[s], c, ids[t]))
    return ids, edges


def print_dfa(pattern, alphabet):
    ids, edges = build_full_dfa(pattern, alphabet)
    print(f"DFA for  {pattern}   (alphabet: {''.join(alphabet)})")
    for state, n in sorted(ids.items(), key=lambda x: x[1]):
        mark = "  (accepting)" if nullable(state) else ""
        start = "  <- start" if n == 0 else ""
        print(f"  q{n}: {state!r}{mark}{start}")
    for a, c, b in sorted(edges):
        print(f"    q{a} --{c}--> q{b}")


def to_dot(pattern, alphabet):
    """Graphviz output: paste into https://dreampuf.github.io/GraphvizOnline"""
    ids, edges = build_full_dfa(pattern, alphabet)
    lines = ["digraph DFA {", "  rankdir=LR;", '  start [shape=point];', "  start -> q0;"]
    for state, n in ids.items():
        shape = "doublecircle" if nullable(state) else "circle"
        lines.append(f'  q{n} [shape={shape}];')
    for a, c, b in edges:
        lines.append(f'  q{a} -> q{b} [label="{c}"];')
    lines.append("}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 6. Lexer: many token rules matched at once (longest match wins,
#    earlier rule wins a tie). The DFA state is a tuple of derivatives.
# ---------------------------------------------------------------------------

class Lexer:
    def __init__(self, rules, skip=("WHITESPACE",)):
        self.names = [name for name, _ in rules]
        self.start = tuple(parse(p) for _, p in rules)
        self.skip = set(skip)
        self.cache = {}

    def step(self, state, c):
        key = (state, c)
        if key not in self.cache:
            self.cache[key] = tuple(derivative(r, c) for r in state)
        return self.cache[key]

    def tokens(self, text):
        pos, line = 0, 1
        while pos < len(text):
            state, i = self.start, pos
            best = None                                   # (end, rule index)
            while i < len(text):
                state = self.step(state, text[i])
                i += 1
                if all(r == EMPTY for r in state):
                    break
                for k, r in enumerate(state):
                    if nullable(r):
                        best = (i, k)                     # longest so far
                        break                             # earliest rule
            if best is None:
                raise SyntaxError(f"line {line}: unexpected character {text[pos]!r}")
            end, k = best
            lexeme = text[pos:end]
            if self.names[k] not in self.skip:
                yield (self.names[k], lexeme, line)
            line += lexeme.count("\n")
            pos = end


# ---------------------------------------------------------------------------
# 7. Demo
# ---------------------------------------------------------------------------

def demo_matching():
    print("=" * 64)
    print("1. MATCHING")
    print("=" * 64)
    tests = [
        ("(a|b)*abb", ["abb", "aababb", "ab", "abba"]),
        ("[a-z_][a-z0-9_]*", ["count", "x1", "_tmp", "9lives"]),
        (r"\d+(\.\d+)?", ["42", "3.14", "3.", ".5"]),
        ("colou?r", ["color", "colour", "colouur"]),
    ]
    for pattern, strings in tests:
        r = DerivativeRegex(pattern)
        for s in strings:
            ours = r.fullmatch(s)
            python = re.fullmatch(pattern, s) is not None
            check = "ok" if ours == python else "MISMATCH"
            print(f"  {pattern:20} {s!r:12} -> {str(ours):5}  (python re agrees: {check})")
    print()


def demo_derivatives():
    print("=" * 64)
    print("2. STEP-BY-STEP DERIVATIVES  for  (a|b)*abb  on input 'aabb'")
    print("=" * 64)
    r = parse("(a|b)*abb")
    print(f"  start          : {r!r}")
    for c in "aabb":
        r = derivative(r, c)
        print(f"  after '{c}'      : {r!r}")
    print(f"  nullable at end? {nullable(r)}  -> match")
    print()


def demo_dfa():
    print("=" * 64)
    print("3. DFA BUILT FROM DERIVATIVES")
    print("=" * 64)
    print_dfa("(a|b)*abb", "ab")
    print("\n  (Graphviz version saved to dfa.dot)")
    with open("dfa.dot", "w") as f:
        f.write(to_dot("(a|b)*abb", "ab"))
    print()


def demo_lexer():
    print("=" * 64)
    print("4. LEXER for a small C-like language")
    print("=" * 64)
    rules = [
        ("KEYWORD",    "if|else|while|int|return"),
        ("IDENT",      "[a-zA-Z_][a-zA-Z0-9_]*"),
        ("NUMBER",     r"\d+(\.\d+)?"),
        ("OP",         r"==|!=|<=|>=|[+\-*/=<>]"),
        ("PUNCT",      r"[(){};,]"),
        ("WHITESPACE", r"\s+"),
    ]
    source = """int main() {
    int x = 10;
    while (x >= 1) { x = x - 1; }
    if (x == 0) return 3.14;
}"""
    print(source, "\n")
    lexer = Lexer(rules)
    for kind, lexeme, line in lexer.tokens(source):
        print(f"  line {line}  {kind:8} {lexeme!r}")
    print(f"\n  DFA states created lazily: {len(set(k[0] for k in lexer.cache))}")
    print()


def demo_redos():
    print("=" * 64)
    print("5. CATASTROPHIC BACKTRACKING:  pattern (a+)+b  on 'aaa...a!'")
    print("=" * 64)
    pattern = "(a+)+b"
    ours = DerivativeRegex(pattern)
    print(f"  {'n':>3}  {'python re':>12}  {'derivatives':>12}")
    for n in range(16, 25, 2):
        text = "a" * n + "!"
        t0 = time.perf_counter()
        re.fullmatch(pattern, text)
        t_re = time.perf_counter() - t0
        t0 = time.perf_counter()
        ours.fullmatch(text)
        t_ours = time.perf_counter() - t0
        print(f"  {n:>3}  {t_re:>10.4f} s  {t_ours:>10.6f} s")
    print("\n  Python's time roughly quadruples every +2 characters (exponential).")
    print("  The derivative engine stays flat (linear time, no backtracking).")
    print(f"  Total DFA states it ever needed: {len(ours.states())}")
    print()


if __name__ == "__main__":
    demos = {"match": demo_matching, "deriv": demo_derivatives,
             "dfa": demo_dfa, "lexer": demo_lexer, "redos": demo_redos}
    chosen = sys.argv[1:] or list(demos)
    for name in chosen:
        demos[name]()
