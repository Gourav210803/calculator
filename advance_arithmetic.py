# advanced_arithmetic.py
"""
AdvancedArithmetic
- Exponentiation (including fractional exponents)
- Integer n-th roots and real n-th roots (cube root etc.)
- Factorial (large ints), Gamma function (math.gamma)
- Permutations (nPr), Combinations (nCr)
- Modular exponentiation (pow(base, exp, mod))
- Integer n-th root check (is_exact_nth_root)
- Miller-Rabin primality test (fast for big ints)
- Prime factorization (trial division fallback)
- Helpful CLI and programmatic API
"""

from __future__ import annotations
import math
import sys
import json
from fractions import Fraction
from decimal import Decimal, getcontext, ROUND_HALF_EVEN
from typing import Any, Dict, Optional, Tuple, List

# Increase Decimal precision for root calculations when needed
getcontext().prec = 60

# --------- Helpers ----------
def safe_pow(base: float, exponent: float) -> float:
    """Safe exponentiation supporting negative bases with rational exponents where possible."""
    try:
        return base ** exponent
    except Exception:
        # fallback to Decimal for more precision or complex result if needed
        return float(Decimal(str(base)) ** Decimal(str(exponent)))

def integer_nth_root(n: int, k: int) -> Tuple[int, bool]:
    """
    Returns (r, exact) where r = floor(n**(1/k)) and exact is True if r**k == n.
    Uses integer binary search (works for big ints).
    """
    if n < 0 and k % 2 == 0:
        raise ValueError("Even root of negative number is not an integer.")
    if n < 0:
        # odd root of negative number
        r, exact = integer_nth_root(-n, k)
        return -r, exact
    if n in (0,1):
        return n, True
    lo, hi = 0, 1 << ((n.bit_length() + k - 1) // k + 1)
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        p = mid ** k
        if p == n:
            return mid, True
        if p < n:
            lo = mid
        else:
            hi = mid
    return lo, (lo ** k == n)

def real_nth_root(x: float, k: int, precision: int = 40) -> float:
    """
    Real n-th root with Decimal for accuracy. Returns float rounded to default precision.
    Handles negative x when k is odd.
    """
    if x < 0 and k % 2 == 0:
        raise ValueError("Even root of negative number is not real.")
    sign = -1 if x < 0 else 1
    x_abs = abs(Decimal(str(x)))
    getcontext().prec = precision
    root = x_abs ** (Decimal(1) / Decimal(k))
    root = root.copy_abs()  # ensure positive Decimal
    return float((root * (1 if sign > 0 else -1)).quantize(Decimal('1e-{0}'.format(min(precision, 15))), rounding=ROUND_HALF_EVEN))

# Miller-Rabin primality test
import random
def is_probable_prime(n: int, rounds: int = 7) -> bool:
    if n < 2:
        return False
    small_primes = [2,3,5,7,11,13,17,19,23,29]
    for p in small_primes:
        if n == p:
            return True
        if n % p == 0:
            return False
    # write n-1 as d*2^s
    d = n-1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    def try_composite(a):
        x = pow(a, d, n)
        if x == 1 or x == n-1:
            return False
        for _ in range(s-1):
            x = (x * x) % n
            if x == n-1:
                return False
        return True  # definitely composite
    for _ in range(rounds):
        a = random.randrange(2, n-1)
        if try_composite(a):
            return False
    return True

def prime_factors(n: int) -> List[Tuple[int,int]]:
    """Return list of (prime, exponent). Works reasonably well up to moderate sizes."""
    n0 = abs(n)
    if n0 < 2:
        return []
    factors = []
    # trial divide by 2
    cnt = 0
    while n0 % 2 == 0:
        n0 //= 2
        cnt += 1
    if cnt:
        factors.append((2, cnt))
    f = 3
    while f * f <= n0:
        if n0 % f == 0:
            cnt = 0
            while n0 % f == 0:
                n0 //= f
                cnt += 1
            factors.append((f, cnt))
        f += 2
    if n0 > 1:
        factors.append((n0, 1))
    return factors

# --------- API Class ----------
class AdvancedArithmetic:
    def __init__(self, decimal_precision: int = 60):
        self.decimal_precision = decimal_precision
        getcontext().prec = decimal_precision

    # Exponentiation
    def pow(self, base: float, exponent: float) -> float:
        """Return base ** exponent (supports floats and big ints)."""
        return safe_pow(base, exponent)

    def mod_pow(self, base: int, exponent: int, mod: int) -> int:
        """Return (base**exponent) % mod efficiently."""
        return pow(base, exponent, mod)

    # Factorials and Gamma
    def factorial(self, n: int) -> int:
        if n < 0:
            raise ValueError("Factorial not defined for negative integers.")
        return math.factorial(n)

    def gamma(self, x: float) -> float:
        return math.gamma(x)

    # nth roots
    def integer_nth_root(self, n: int, k: int) -> Tuple[int, bool]:
        return integer_nth_root(n, k)

    def real_nth_root(self, x: float, k: int, precision: Optional[int] = None) -> float:
        if precision is None:
            precision = self.decimal_precision
        return real_nth_root(x, k, precision=precision)

    # factorial-related combinatorics
    def nPr(self, n: int, r: int) -> int:
        if r < 0 or n < 0 or r > n:
            return 0
        try:
            return math.perm(n, r)
        except AttributeError:
            # fallback for older Python
            return math.factorial(n) // math.factorial(n-r)

    def nCr(self, n: int, r: int) -> int:
        if r < 0 or n < 0 or r > n:
            return 0
        try:
            return math.comb(n, r)
        except AttributeError:
            return math.factorial(n) // (math.factorial(r) * math.factorial(n-r))

    # arithmetic helpers
    def gcd(self, a: int, b: int) -> int:
        return math.gcd(a, b)

    def lcm(self, a: int, b: int) -> int:
        if a == 0 or b == 0:
            return 0
        return abs(a*b) // math.gcd(a,b)

    # primes & factorization
    def is_prime(self, n: int, rounds: int = 7) -> bool:
        return is_probable_prime(n, rounds=rounds)

    def factorize(self, n: int) -> List[Tuple[int,int]]:
        return prime_factors(n)

    # advanced roots: cube root shortcut
    def cbrt(self, x: float) -> float:
        return self.real_nth_root(x, 3)

    # utilities
    def to_jsonable(self, value: Any) -> Any:
        if isinstance(value, (int, float, str, bool)) or value is None:
            return value
        if isinstance(value, list):
            return [self.to_jsonable(v) for v in value]
        if isinstance(value, tuple):
            return [self.to_jsonable(v) for v in value]
        if isinstance(value, dict):
            return {k: self.to_jsonable(v) for k,v in value.items()}
        # fallback
        return str(value)

# --------- CLI ----------
def run_cli():
    aa = AdvancedArithmetic()
    print("AdvancedArithmetic CLI — operations: pow, mod_pow, factorial, gamma, nth_root_int, nth_root_real, cbrt, nCr, nPr, is_prime, factorize, gcd, lcm")
    while True:
        try:
            cmd = input("\nEnter command (or 'help'/'exit'): ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nbye")
            return
        if cmd in ('exit','quit'):
            print("bye")
            return
        if not cmd or cmd == 'help':
            print("Examples:")
            print("  pow 2 8           -> 256")
            print("  pow 9 0.5         -> 3.0")
            print("  mod_pow 3 200 13  -> pow(3,200,13)")
            print("  factorial 20")
            print("  gamma 0.5")
            print("  nth_root_int 27 3")
            print("  nth_root_real -8 3")
            print("  cbrt 27")
            print("  nCr 10 3")
            print("  nPr 10 3")
            print("  is_prime 1000003")
            print("  factorize 360")
            print("  gcd 24 36")
            print("  lcm 12 18")
            continue

        parts = cmd.split()
        op = parts[0]
        args = parts[1:]
        try:
            if op == 'pow':
                b = float(args[0]); e = float(args[1])
                print(aa.pow(b, e))
            elif op == 'mod_pow':
                b = int(args[0]); e = int(args[1]); m = int(args[2])
                print(aa.mod_pow(b,e,m))
            elif op == 'factorial':
                n = int(args[0]); print(aa.factorial(n))
            elif op == 'gamma':
                x = float(args[0]); print(aa.gamma(x))
            elif op == 'nth_root_int':
                n = int(args[0]); k = int(args[1]); r, exact = aa.integer_nth_root(n,k); print(r, exact)
            elif op == 'nth_root_real':
                x = float(args[0]); k = int(args[1]); print(aa.real_nth_root(x,k))
            elif op == 'cbrt':
                x = float(args[0]); print(aa.cbrt(x))
            elif op == 'ncr':
                n = int(args[0]); r = int(args[1]); print(aa.nCr(n,r))
            elif op == 'npr':
                n = int(args[0]); r = int(args[1]); print(aa.nPr(n,r))
            elif op == 'is_prime':
                n = int(args[0]); print(aa.is_prime(n))
            elif op == 'factorize':
                n = int(args[0]); print(aa.factorize(n))
            elif op == 'gcd':
                a = int(args[0]); b = int(args[1]); print(aa.gcd(a,b))
            elif op == 'lcm':
                a = int(args[0]); b = int(args[1]); print(aa.lcm(a,b))

            elif op == 'ln':
                x = float(args[0]); print(aa.ln(x))
            elif op == 'log10':
                x = float(args[0]); print(aa.log10(x))
            elif op == 'log':
                x = float(args[0])
                base = float(args[1]) if len(args) > 1 else math.e
                print(aa.log(x, base))
            elif op == 'exp':
                x = float(args[0]); print(aa.exp(x))
            else:
                print("Unknown command:", op)

        except Exception as e:
            print("Error:", e)
            

            

        except Exception as e:
            print("Error:", e)


        # logarithms and exponentials
def ln(self, x: float) -> float:
        """Natural log (base e)."""
        if x <= 0:
            raise ValueError("ln undefined for non-positive x")
        return math.log(x)

def log10(self, x: float) -> float:
        """Log base 10."""
        if x <= 0:
            raise ValueError("log10 undefined for non-positive x")
        return math.log10(x)

def log(self, x: float, base: float = math.e) -> float:
        """Logarithm with arbitrary base."""
        if x <= 0 or base <= 0 or base == 1:
            raise ValueError("log undefined for x<=0, base<=0, or base=1")
        return math.log(x, base)

def exp(self, x: float) -> float:
        """Exponential e^x."""
        return math.exp(x)


# Run CLI when executed
if __name__ == '__main__':
    run_cli()


