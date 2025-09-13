#!/usr/bin/env python3
"""
math_tool.py - unified scientific calculator

Sections:
  1) Basic Arithmetic
  2) Advanced Arithmetic (complex, logs, roots, factorial, combinatorics)
  3) Trigonometry (degree<->radian helpers)
  4) Calculus (SymPy) - derivatives, integrals, limits, series, solve, ODE
  5) Matrix (SymPy) - det, inv, eigen, solve, LU, rref

Interactive menu unified under one program; also usable as a module.
"""

from __future__ import annotations
import math, cmath, ast, operator, json, random
from fractions import Fraction
from typing import Any, Dict, List, Optional, Tuple, Union

# Try import sympy
try:
    import sympy as sp
    _HAS_SYMPY = True
except Exception:
    _HAS_SYMPY = False

# ---------------------------
# Helpers: parsing and safe-eval
# ---------------------------
Number = Union[int, float, complex, Fraction]

_ALLOWED_OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg,
    ast.UAdd: operator.pos, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv,
}

def safe_eval(expr: str) -> Number:
    """Safely evaluate arithmetic with + - * / ** % // parentheses and percent tokens."""
    import re
    if expr is None or not expr.strip():
        raise ValueError("Empty expression")
    # replace percent '50%' -> (50/100)
    expr2 = re.sub(r'(\d+(?:\.\d+)?)\s*%', r'(\1/100)', expr)
    node = ast.parse(expr2, mode='eval')
    return _eval_ast(node)

def _eval_ast(node: ast.AST):
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant):  # python3.8+
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("Only numeric constants allowed")
    if isinstance(node, ast.Num):
        return node.n
    if isinstance(node, ast.BinOp):
        left = _eval_ast(node.left); right = _eval_ast(node.right)
        op_type = type(node.op)
        if op_type in _ALLOWED_OPERATORS:
            return _ALLOWED_OPERATORS[op_type](left, right)
        raise ValueError("Operator not allowed")
    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type in _ALLOWED_OPERATORS:
            return _ALLOWED_OPERATORS[op_type](_eval_ast(node.operand))
        raise ValueError("Unary operator not allowed")
    raise ValueError(f"Unsupported expression node: {type(node)}")

def parse_num(s: str) -> Number:
    """Parse ints, floats, fractions, or complex (allow 'i' or 'j')."""
    s = s.strip()
    if '/' in s and not any(c in s for c in 'ijIJ'):
        # fraction like 3/4
        a,b = s.split('/')
        return Fraction(int(a.strip()), int(b.strip()))
    s2 = s.replace('I','j').replace('i','j')
    # int
    try: return int(s2)
    except: pass
    # float
    try: return float(s2)
    except: pass
    # complex
    try: return complex(s2)
    except Exception as e:
        raise ValueError(f"Could not parse number '{s}': {e}")

def to_jsonable(v: Any):
    if isinstance(v, complex):
        return {"real": v.real, "imag": v.imag}
    if isinstance(v, Fraction):
        return f"{v.numerator}/{v.denominator}"
    if isinstance(v, (int, float, str, bool)) or v is None:
        return v
    if isinstance(v, (list, tuple)):
        return [to_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {k: to_jsonable(vv) for k,vv in v.items()}
    return str(v)

# ---------------------------
# Basic Arithmetic (lightweight)
# ---------------------------
class BasicArithmetic:
    def eval(self, expr: str) -> Number:
        return safe_eval(expr)

    def fraction(self, expr: str) -> Fraction:
        val = self.eval(expr)
        return Fraction(str(val)).limit_denominator()

    def gcd(self, a: int, b: int) -> int:
        return math.gcd(a,b)

    def lcm(self, a: int, b: int) -> int:
        if a==0 or b==0: return 0
        return abs(a*b)//math.gcd(a,b)

# ---------------------------
# Advanced Arithmetic (complex aware)
# ---------------------------
class AdvancedArithmetic:
    def pow(self, base: Number, exp: Number) -> Number:
        # complex-aware
        try:
            if isinstance(base, complex) or isinstance(exp, complex):
                return complex(base) ** complex(exp)
            if isinstance(base, (int, float)) and base < 0 and isinstance(exp, float) and not exp.is_integer():
                return complex(base) ** exp
            return base ** exp
        except Exception:
            return complex(base) ** complex(exp)

    def mod_pow(self, base:int, exp:int, mod:int) -> int:
        return pow(base, exp, mod)

    def factorial(self, n:int) -> int:
        if n < 0 or not isinstance(n,int): raise ValueError("Factorial for non-negative integer only")
        return math.factorial(n)

    def gamma(self, x):
        if isinstance(x, complex):
            if _HAS_SYMPY:
                return complex(sp.gamma(sp.N(x)))
            else:
                raise NotImplementedError("Complex gamma requires sympy")
        return math.gamma(x)

    # nth roots
    def real_nth_root(self, x: Number, k: int) -> Number:
        if isinstance(x, complex):
            return complex(x) ** (1.0/k)
        if x < 0 and k%2==0:
            return complex(x) ** (1.0/k)
        return x ** (1.0/k)

    def integer_nth_root(self, n:int, k:int) -> Tuple[int,bool]:
        if n < 0 and k%2==0:
            raise ValueError("Even root of negative integer not allowed")
        if n < 0:
            r, ok = self.integer_nth_root(-n,k); return -r, ok
        lo, hi = 0, 1 << ((n.bit_length()+k-1)//k + 1)
        while lo+1 < hi:
            mid = (lo+hi)//2; p = mid**k
            if p == n: return mid, True
            if p < n: lo = mid
            else: hi = mid
        return lo, (lo**k == n)

    def nCr(self, n:int, r:int) -> int:
        try: return math.comb(n,r)
        except AttributeError: return math.factorial(n)//(math.factorial(r)*math.factorial(n-r))

    def nPr(self, n:int, r:int) -> int:
        try: return math.perm(n,r)
        except AttributeError: return math.factorial(n)//math.factorial(n-r)

    # logs & exp
    def ln(self, x: Number):
        if isinstance(x, complex): return cmath.log(x)
        if x <= 0: return complex(math.log(abs(x)), math.pi) if x < 0 else math.log(x)
        return math.log(x)

    def log10(self, x: Number):
        if isinstance(x, complex): return cmath.log10(x)
        return math.log10(x)

    def log(self, x: Number, base: Number = math.e):
        if isinstance(x, complex) or isinstance(base, complex):
            return cmath.log(x) / cmath.log(base)
        if base == math.e: return self.ln(x)
        return math.log(x, base)

    def exp(self, x: Number):
        if isinstance(x, complex): return cmath.exp(x)
        return math.exp(x)

    # primality & factorize (Miller-Rabin + trial)
    def is_probable_prime(self, n:int, rounds:int=7) -> bool:
        if n < 2: return False
        small = [2,3,5,7,11,13,17,19,23,29]
        for p in small:
            if n == p: return True
            if n % p == 0: return False
        d = n-1; s = 0
        while d % 2 == 0:
            d//=2; s+=1
        def try_comp(a):
            x = pow(a, d, n)
            if x == 1 or x == n-1: return False
            for _ in range(s-1):
                x = (x*x) % n
                if x == n-1: return False
            return True
        for _ in range(rounds):
            a = random.randrange(2, n-1)
            if try_comp(a): return False
        return True

    def factorize(self, n:int) -> List[Tuple[int,int]]:
        n0 = abs(n)
        if n0 < 2: return []
        res=[]
        cnt=0
        while n0 % 2 == 0:
            n0//=2; cnt+=1
        if cnt: res.append((2,cnt))
        f=3
        while f*f <= n0:
            if n0 % f == 0:
                c=0
                while n0 % f == 0:
                    n0//=f; c+=1
                res.append((f,c))
            f+=2
        if n0>1: res.append((n0,1))
        return res

# ---------------------------
# TrigTool (SymPy for symbolic; cmath for numeric/complex)
# ---------------------------
class TrigTool:
    def deg2rad(self, deg: Number):
        return (deg * math.pi / 180) if not isinstance(deg, complex) else complex(deg) * math.pi / 180

    def rad2deg(self, rad: Number):
        return (rad * 180 / math.pi) if not isinstance(rad, complex) else complex(rad) * 180 / math.pi

    def sin(self, x: Number, degrees: bool=False):
        if degrees: x = self.deg2rad(x)
        return cmath.sin(x) if isinstance(x, complex) else math.sin(x)

    def cos(self, x: Number, degrees: bool=False):
        if degrees: x = self.deg2rad(x)
        return cmath.cos(x) if isinstance(x, complex) else math.cos(x)

    def tan(self, x: Number, degrees: bool=False):
        if degrees: x = self.deg2rad(x)
        return cmath.tan(x) if isinstance(x, complex) else math.tan(x)

    # symbolic helpers if sympy present
    def simplify(self, expr: str):
        if not _HAS_SYMPY: raise RuntimeError("SymPy required for symbolic trig ops")
        E = sp.sympify(expr)
        return sp.trigsimp(E)

# ---------------------------
# CalculusTool (SymPy-based)
# ---------------------------
class CalculusTool:
    def __init__(self):
        if not _HAS_SYMPY:
            raise RuntimeError("SymPy required for calculus features")

    def diff(self, expr: str, var: str = 'x'):
        x = sp.Symbol(var)
        E = sp.sympify(expr)
        return sp.diff(E, x)

    def integrate(self, expr: str, var: str = 'x'):
        x = sp.Symbol(var)
        E = sp.sympify(expr)
        return sp.integrate(E, x)

    def definite_integral(self, expr: str, a, b, var: str='x'):
        x = sp.Symbol(var)
        E = sp.sympify(expr)
        return sp.integrate(E, (x, sp.sympify(a), sp.sympify(b)))

    def limit(self, expr: str, var: str='x', point=0):
        x = sp.Symbol(var)
        E = sp.sympify(expr)
        return sp.limit(E, x, sp.sympify(point))

    def series(self, expr: str, var: str='x', order: int=6):
        x = sp.Symbol(var)
        E = sp.sympify(expr)
        return sp.series(E, x, 0, order)

    def solve(self, expr: str, vars: Optional[List[str]] = None):
        E = sp.sympify(expr)
        if vars:
            syms = [sp.Symbol(v) for v in vars]
            return sp.solve(E, *syms)
        return sp.solve(E)

# ---------------------------
# MatrixTool (SymPy-based)
# ---------------------------
class MatrixTool:
    def __init__(self):
        if not _HAS_SYMPY:
            raise RuntimeError("SymPy required for matrix features")

    def parse(self, text: str):
        """Simple parse like '1 2; 3 4' or python list string."""
        txt = text.strip()
        if txt.startswith('['):
            return sp.Matrix(eval(txt, {"Matrix": sp.Matrix, "sp": sp}))
        rows = [r.strip() for r in txt.replace('\n',';').split(';') if r.strip()]
        mat = []
        for r in rows:
            parts = [p for p in r.replace(',', ' ').split() if p]
            vals = [sp.sympify(p) for p in parts]
            mat.append(vals)
        return sp.Matrix(mat)

    def det(self, M: sp.Matrix):
        return M.det()
    def inv(self, M: sp.Matrix):
        return M.inv()
    def rref(self, M: sp.Matrix):
        return M.rref()
    def eigen(self, M: sp.Matrix):
        return M.eigenvals(), M.eigenvects()
    def solve(self, M: sp.Matrix, b):
        return M.LUsolve(sp.Matrix(b)) if M.shape[0]==M.shape[1] else M.gauss_jordan_solve(sp.Matrix(b))

# ---------------------------
# Unified CLI / interactive
# ---------------------------
def interactive():
    print("WELCOME to MathTool — unified calculator")
    print("Tools: basic, advanced, trig, calculus, matrix, exit")
    basic = BasicArithmetic(); adv = AdvancedArithmetic(); trig = TrigTool()
    calc = None; mattool = None
    if _HAS_SYMPY:
        calc = CalculusTool(); mattool = MatrixTool()

    while True:
        try:
            choice = input("\nChoose tool> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nbye"); return
        if not choice: continue
        if choice in ('exit','quit'):
            print("bye"); return

        if choice == 'basic':
            expr = input("Enter arithmetic expr (e.g. 2+3*4, 50%*200): ")
            try:
                val = basic.eval(expr)
                print("=>", val)
            except Exception as e:
                print("Error:", e)

        elif choice == 'advanced':
            print("advanced ops: pow, mod_pow, factorial, gamma, root, int_root, nCr, nPr, ln, log10, log, exp, isprime, factorize")
            cmd = input("cmd> ").strip().split()
            if not cmd: continue
            op = cmd[0].lower(); args = cmd[1:]
            try:
                if op == 'pow':
                    a = parse_num(args[0]); b = parse_num(args[1]); print(adv.pow(a,b))
                elif op == 'mod_pow':
                    print(adv.mod_pow(int(args[0]), int(args[1]), int(args[2])))
                elif op == 'factorial':
                    print(adv.factorial(int(args[0])))
                elif op == 'gamma':
                    x = parse_num(args[0]); print(adv.gamma(x))
                elif op in ('root','nth_root','real_root'):
                    x = parse_num(args[0]); k = int(args[1]); print(adv.real_nth_root(x,k))
                elif op == 'int_root':
                    print(adv.integer_nth_root(int(args[0]), int(args[1])))
                elif op == 'ncr':
                    print(adv.nCr(int(args[0]), int(args[1])))
                elif op == 'npr':
                    print(adv.nPr(int(args[0]), int(args[1])))
                elif op == 'ln':
                    print(adv.ln(parse_num(args[0])))
                elif op == 'log10':
                    print(adv.log10(parse_num(args[0])))
                elif op == 'log':
                    x = parse_num(args[0]); base = parse_num(args[1]) if len(args)>1 else math.e; print(adv.log(x, base))
                elif op == 'exp':
                    print(adv.exp(parse_num(args[0])))
                elif op == 'isprime':
                    print(adv.is_probable_prime(int(args[0])))
                elif op == 'factorize':
                    print(adv.factorize(int(args[0])))
                else:
                    print("Unknown advanced op")
            except Exception as e:
                print("Error:", e)

        elif choice == 'trig':
            print("trig ops: sin, cos, tan (add 'deg' to treat arg as degrees). Example: sin 30 deg")
            parts = input("cmd> ").strip().split()
            if not parts: continue
            op = parts[0]; args = parts[1:]
            try:
                if op in ('sin','cos','tan'):
                    val = parse_num(args[0])
                    degrees = ('deg' in args) or ('d' in args)
                    if op == 'sin': print(trig.sin(val, degrees=degrees))
                    if op == 'cos': print(trig.cos(val, degrees=degrees))
                    if op == 'tan': print(trig.tan(val, degrees=degrees))
                else:
                    print("Unknown trig op")
            except Exception as e:
                print("Error:", e)

        elif choice == 'calculus':
            if not _HAS_SYMPY:
                print("SymPy not available — install sympy to use calculus features")
                continue
            print("calc ops: diff, integrate, definite, limit, series, solve")
            cmd = input("cmd> ").strip().split()
            if not cmd: continue
            op = cmd[0]; args = cmd[1:]
            try:
                if op == 'diff':
                    expr = input("expr> "); var = input("var (default x)> ") or 'x'
                    print(calc.diff(expr,var))
                elif op == 'integrate':
                    expr = input("expr> "); var = input("var (default x)> ") or 'x'
                    print(calc.integrate(expr,var))
                elif op == 'definite':
                    expr = input("expr> "); a = input("lower> "); b = input("upper> "); var = input("var (default x)> ") or 'x'
                    print(calc.definite_integral(expr,a,b,var))
                elif op == 'limit':
                    expr = input("expr> "); var = input("var (default x)> ") or 'x'; pt = input("point (default 0)> ") or '0'
                    print(calc.limit(expr,var,pt))
                elif op == 'series':
                    expr = input("expr> "); var = input("var (default x)> ") or 'x'; order = int(input("order (default 6)> ") or 6)
                    print(calc.series(expr,var,order))
                elif op == 'solve':
                    expr = input("expr> "); vars = input("vars comma separated or ENTER> ").strip()
                    vars_list = [v.strip() for v in vars.split(",")] if vars else None
                    print(calc.solve(expr, vars_list))
                else:
                    print("Unknown calculus op")
            except Exception as e:
                print("Error:", e)

        elif choice == 'matrix':
            if not _HAS_SYMPY:
                print("SymPy not available — install sympy to use matrix features")
                continue
            print("matrix ops: parse, det, inv, rref, eigen, solve")
            mat_in = input("Enter matrix in '1 2;3 4' or python-list form> ")
            try:
                M = mattool.parse(mat_in)
                print("Matrix parsed:\n", M)
                mop = input("operation (det/inv/rref/eigen/solve/none)> ").strip().lower()
                if mop == 'det':
                    print(mattool.det(M))
                elif mop == 'inv':
                    print(mattool.inv(M))
                elif mop == 'rref':
                    print(mattool.rref(M))
                elif mop == 'eigen':
                    print(mattool.eigen(M))
                elif mop == 'solve':
                    b = input("Enter RHS column as '1,2' or '1;2'> ")
                    bvec = [sp.sympify(x) for x in b.replace(';',',').split(',') if x.strip()]
                    print(mattool.solve(M, bvec))
                else:
                    print("Done.")
            except Exception as e:
                print("Error:", e)

        else:
            print("Unknown tool. Choose one of: basic, advanced, trig, calculus, matrix")

# ---------------------------
# Module usage: if run, start interactive
# ---------------------------
if __name__ == '__main__':
    interactive()
