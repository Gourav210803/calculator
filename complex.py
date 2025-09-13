# advanced_arithmetic_complex.py
"""
AdvancedArithmetic with complex number support.

Features:
 - Complex-aware pow, roots, logs, trig, exp
 - Accepts complex literals in CLI: '1+2j' or '1+2i' (I -> j conversion)
 - Factorial (integer), Gamma (real via math; complex via sympy if available)
 - Modular exponentiation only for integers (mod must be int)
"""

from __future__ import annotations
import math, cmath, sys, json, random
from decimal import Decimal, getcontext, ROUND_HALF_EVEN
from typing import Any, List, Tuple, Optional
from fractions import Fraction

getcontext().prec = 60

# Try to import sympy for complex Gamma (optional)
try:
    import sympy as sp
    _HAS_SYMPY = True
except Exception:
    _HAS_SYMPY = False

# ---------- Helper parsing ----------
def parse_num(s: str):
    """Parse a string into int/float/complex. Supports 'i' as imaginary unit (converted to 'j')."""
    s = s.strip()
    if not s:
        raise ValueError("Empty string")
    # replace unicode degree sign etc? not needed here
    s2 = s.replace('I', 'j').replace('i', 'j')  # allow 'i' as user shorthand
    # attempt int
    try:
        if '/' in s2:
            # allow fractions like 3/4
            p,q = s2.split('/')
            return Fraction(int(p), int(q))
        return int(s2)
    except Exception:
        pass
    # attempt float
    try:
        return float(s2)
    except Exception:
        pass
    # attempt complex
    try:
        return complex(s2)
    except Exception as e:
        raise ValueError(f"Could not parse number '{s}': {e}")

# ---------- numeric helpers ----------
def is_integer_like(x) -> bool:
    return isinstance(x, int) or (isinstance(x, float) and x.is_integer())

def safe_pow(base, exponent):
    """Complex-aware exponentiation fallback: uses complex if needed."""
    # if either is complex or base negative with fractional exponent, use complex pow
    try:
        if isinstance(base, complex) or isinstance(exponent, complex):
            return complex(base) ** complex(exponent)
        # negative base with fractional exponent -> complex
        if isinstance(base, (int, float)) and base < 0 and not is_integer_like(exponent):
            return complex(base) ** exponent
        return base ** exponent
    except Exception:
        # last resort: use complex exponent
        return complex(base) ** complex(exponent)

def complex_ln(x):
    """Natural log for complex numbers using cmath (returns complex)."""
    return cmath.log(x)

def complex_log10(x):
    return cmath.log10(x)

def complex_log(x, base=math.e):
    if base == math.e:
        return cmath.log(x)
    # use change of base
    return cmath.log(x) / cmath.log(base)

def complex_exp(x):
    return cmath.exp(x)

def complex_sin(x): return cmath.sin(x)
def complex_cos(x): return cmath.cos(x)
def complex_tan(x): return cmath.tan(x)
def complex_asin(x): return cmath.asin(x)
def complex_acos(x): return cmath.acos(x)
def complex_atan(x): return cmath.atan(x)
def complex_sinh(x): return cmath.sinh(x)
def complex_cosh(x): return cmath.cosh(x)
def complex_tanh(x): return cmath.tanh(x)

# integer n-th root (exactness) works only for integers (unchanged)
def integer_nth_root(n: int, k: int) -> Tuple[int,bool]:
    if n < 0 and k % 2 == 0:
        raise ValueError("Even integer root of negative integer not allowed.")
    if n < 0:
        r, exact = integer_nth_root(-n, k)
        return -r, exact
    if n in (0,1): return n, True
    lo, hi = 0, 1 << ((n.bit_length() + k - 1)//k + 1)
    while lo + 1 < hi:
        mid = (lo + hi)//2
        p = mid ** k
        if p == n: return mid, True
        if p < n: lo = mid
        else: hi = mid
    return lo, (lo**k == n)

def real_nth_root(x, k, precision=60):
    """Return principal real (or complex for negative with odd k) root using Decimal or cmath fallback."""
    # handle complex inputs
    if isinstance(x, complex):
        return complex(x) ** (1.0 / k)
    if x < 0 and k % 2 == 0:
        # return complex result
        return complex(x) ** (1.0 / k)
    # use Decimal for positive reals
    getcontext().prec = precision
    try:
        d = Decimal(str(x))
        root = d ** (Decimal(1) / Decimal(k))
        return float(root)
    except Exception:
        return (complex(x) ** (1.0/k)) if x < 0 else float(x ** (1.0/k))

# Miller-Rabin (unchanged)
def is_probable_prime(n:int, rounds:int=7) -> bool:
    if n < 2: return False
    small_primes = [2,3,5,7,11,13,17,19,23,29]
    for p in small_primes:
        if n == p: return True
        if n % p == 0: return False
    d = n-1; s=0
    while d % 2 == 0:
        d//=2; s+=1
    def try_composite(a):
        x = pow(a,d,n)
        if x == 1 or x == n-1: return False
        for _ in range(s-1):
            x = (x*x) % n
            if x == n-1: return False
        return True
    for _ in range(rounds):
        a = random.randrange(2, n-1)
        if try_composite(a):
            return False
    return True

def prime_factors(n:int):
    n0 = abs(n)
    if n0 < 2: return []
    factors=[]
    cnt=0
    while n0 % 2 == 0:
        n0//=2; cnt+=1
    if cnt: factors.append((2,cnt))
    f=3
    while f*f <= n0:
        if n0 % f == 0:
            cnt=0
            while n0 % f == 0:
                n0//=f; cnt+=1
            factors.append((f,cnt))
        f+=2
    if n0>1: factors.append((n0,1))
    return factors

# ---------- AdvancedArithmetic class ----------
class AdvancedArithmetic:
    def __init__(self, decimal_precision:int=60):
        self.decimal_precision = decimal_precision

    # pow (complex-aware)
    def pow(self, base, exponent):
        return safe_pow(base, exponent)

    def mod_pow(self, base:int, exponent:int, mod:int) -> int:
        if not (isinstance(base,int) and isinstance(exponent,int) and isinstance(mod,int)):
            raise ValueError("mod_pow requires integer base, exponent, mod.")
        return pow(base, exponent, mod)

    # factorial & gamma
    def factorial(self, n:int) -> int:
        if not isinstance(n, int) or n < 0:
            raise ValueError("Factorial defined for non-negative integers only.")
        return math.factorial(n)

    def gamma(self, x):
        # support real via math, complex via sympy if available
        if isinstance(x, complex):
            if _HAS_SYMPY:
                return complex(sp.gamma(sp.N(x)))
            else:
                raise NotImplementedError("Complex Gamma requires sympy. Install sympy or use real arguments.")
        # real
        return math.gamma(x)

    # roots
    def integer_nth_root(self, n:int, k:int):
        return integer_nth_root(n,k)

    def real_nth_root(self, x, k:int):
        return real_nth_root(x,k,precision=self.decimal_precision)

    def cbrt(self, x):
        return self.real_nth_root(x, 3)

    # combinatorics
    def nPr(self, n:int, r:int):
        if r < 0 or n < 0 or r > n: return 0
        try: return math.perm(n,r)
        except AttributeError: return math.factorial(n)//math.factorial(n-r)

    def nCr(self, n:int, r:int):
        if r < 0 or n < 0 or r > n: return 0
        try: return math.comb(n,r)
        except AttributeError: return math.factorial(n)//(math.factorial(r)*math.factorial(n-r))

    # gcd, lcm
    def gcd(self,a:int,b:int): return math.gcd(a,b)
    def lcm(self,a:int,b:int):
        if a==0 or b==0: return 0
        return abs(a*b)//math.gcd(a,b)

    # primality & factorization
    def is_prime(self,n:int, rounds:int=7): return is_probable_prime(n, rounds)
    def factorize(self,n:int): return prime_factors(n)

    # complex math: logs, exp, trig
    def ln(self, x): return complex_ln(x)
    def log10(self, x): return complex_log10(x)
    def log(self, x, base=math.e): return complex_log(x, base)
    def exp(self, x): return complex_exp(x)

    def sin(self, x): return complex_sin(x)
    def cos(self, x): return complex_cos(x)
    def tan(self, x): return complex_tan(x)
    def asin(self, x): return complex_asin(x)
    def acos(self, x): return complex_acos(x)
    def atan(self, x): return complex_atan(x)
    def sinh(self, x): return complex_sinh(x)
    def cosh(self, x): return complex_cosh(x)
    def tanh(self, x): return complex_tanh(x)

    # utilities
    def to_jsonable(self, v):
        if isinstance(v, complex):
            return {"real":v.real, "imag":v.imag}
        if isinstance(v, (int,float,str,bool)) or v is None:
            return v
        if isinstance(v, (list,tuple)):
            return [self.to_jsonable(x) for x in v]
        if isinstance(v, dict):
            return {k:self.to_jsonable(vv) for k,vv in v.items()}
        return str(v)

# ---------- CLI ----------
def run_cli():
    aa = AdvancedArithmetic()
    print("AdvancedArithmetic CLI (complex-enabled). Type 'help' for examples.")
    while True:
        try:
            cmd = input("\ncmd> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye"); return
        if not cmd:
            continue
        key = cmd.lower().strip()
        if key in ('exit','quit'):
            print("bye"); return
        if key == 'help':
            print("Examples (complex literals accept 'i' or 'j'):")
            print("  pow 2 8")
            print("  pow -1 0.5      -> complex result (sqrt of -1)")
            print("  pow 1+2i 2")
            print("  ln -1           -> complex pi*i")
            print("  ln 1+1i")
            print("  sin 1+2i")
            print("  cbrt -8")
            print("  root 16 4")
            print("  gamma 0.5")
            print("  gamma 1+0.5j    (requires sympy)")
            continue
        parts = cmd.split()
        op = parts[0].lower()
        args = parts[1:]
        try:
            if op == 'pow':
                a = parse_num(args[0]); b = parse_num(args[1])
                print(aa.pow(a,b))
            elif op == 'mod_pow':
                a=int(args[0]); b=int(args[1]); m=int(args[2]); print(aa.mod_pow(a,b,m))
            elif op == 'factorial':
                n=int(args[0]); print(aa.factorial(n))
            elif op == 'gamma':
                x = parse_num(args[0])
                print(aa.gamma(x))
            elif op == 'nth_root_int':
                n=int(args[0]); k=int(args[1]); print(aa.integer_nth_root(n,k))
            elif op in ('nth_root_real','root'):
                x = parse_num(args[0]); k = int(args[1]); print(aa.real_nth_root(x,k))
            elif op == 'cbrt':
                x = parse_num(args[0]); print(aa.cbrt(x))
            elif op in ('ncr','comb'):
                n=int(args[0]); r=int(args[1]); print(aa.nCr(n,r))
            elif op in ('npr','perm'):
                n=int(args[0]); r=int(args[1]); print(aa.nPr(n,r))
            elif op == 'is_prime':
                n=int(args[0]); print(aa.is_prime(n))
            elif op == 'factorize':
                n=int(args[0]); print(aa.factorize(n))
            elif op == 'gcd':
                a=int(args[0]); b=int(args[1]); print(aa.gcd(a,b))
            elif op == 'lcm':
                a=int(args[0]); b=int(args[1]); print(aa.lcm(a,b))

            # complex-aware functions
            elif op == 'ln':
                x = parse_num(args[0]); print(aa.ln(x))
            elif op == 'log10':
                x = parse_num(args[0]); print(aa.log10(x))
            elif op == 'log':
                x = parse_num(args[0]); base = parse_num(args[1]) if len(args)>1 else math.e; print(aa.log(x, base))
            elif op == 'exp':
                x = parse_num(args[0]); print(aa.exp(x))

            elif op == 'sin':
                x = parse_num(args[0]); print(aa.sin(x))
            elif op == 'cos':
                x = parse_num(args[0]); print(aa.cos(x))
            elif op == 'tan':
                x = parse_num(args[0]); print(aa.tan(x))
            elif op == 'asin':
                x = parse_num(args[0]); print(aa.asin(x))
            elif op == 'acos':
                x = parse_num(args[0]); print(aa.acos(x))
            elif op == 'atan':
                x = parse_num(args[0]); print(aa.atan(x))
            elif op == 'sinh':
                x = parse_num(args[0]); print(aa.sinh(x))
            elif op == 'cosh':
                x = parse_num(args[0]); print(aa.cosh(x))
            elif op == 'tanh':
                x = parse_num(args[0]); print(aa.tanh(x))

            else:
                print("Unknown command:", op)
        except Exception as e:
            print("Error:", e)

if __name__ == '__main__':
    run_cli()

