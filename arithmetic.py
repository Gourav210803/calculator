"""
arithmetic_tool.py

Simple Arithmetic utility:
 - safe expression evaluation (basic arithmetic + parentheses + pow)
 - fraction support, percent parsing (e.g. "50%")
 - gcd, lcm, modular inverse, modulo arithmetic
 - base conversions (bin/oct/hex <-> int)
 - rounding, floor, ceil, round-to-n-decimals
 - basic stats: mean, median, mode
 - interactive CLI and programmatic API
 - JSON export for results

Usage:
  - python arithmetic_tool.py   # runs interactive mode
  - import ArithmeticTool and use programmatic API
"""

from __future__ import annotations
import ast, operator, math, json, statistics
from fractions import Fraction
from typing import Any, Dict, List, Optional, Tuple, Union

Number = Union[int, float, Fraction]

# Allowed AST nodes and operators for safe eval
_ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}

def _eval_ast(node: ast.AST) -> Number:
    """Evaluate a parsed AST expression (only allowed ops)."""
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Num):  # type: ignore[attr-defined]
        return node.n
    if isinstance(node, ast.Constant):  # py3.8+
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("Only numeric constants allowed")
    if isinstance(node, ast.BinOp):
        left = _eval_ast(node.left)
        right = _eval_ast(node.right)
        op_type = type(node.op)
        if op_type in _ALLOWED_OPERATORS:
            return _ALLOWED_OPERATORS[op_type](left, right)
        raise ValueError(f"Operator {op_type} not allowed")
    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type in _ALLOWED_OPERATORS:
            return _ALLOWED_OPERATORS[op_type](_eval_ast(node.operand))
        raise ValueError(f"Unary operator {op_type} not allowed")
    if isinstance(node, ast.Call):
        # allow conversion functions like int(...), float(...), Fraction(...)
        if isinstance(node.func, ast.Name) and node.func.id in ("int","float","Fraction"):
            args = [_eval_ast(a) for a in node.args]
            if node.func.id == "int":
                return int(args[0])
            if node.func.id == "float":
                return float(args[0])
            if node.func.id == "Fraction":
                return Fraction(args[0])
        raise ValueError("Function calls not allowed except int(), float(), Fraction()")
    raise ValueError(f"Unsupported expression: {ast.dump(node)}")

def safe_eval(expr: str) -> Number:
    """
    Safely evaluate a basic arithmetic expression string.
    Supports + - * / ** % // parentheses and numeric constants.
    Also supports percentage tokens like '50%' (interpreted as 0.5).
    """
    # handle percent tokens
    expr = expr.strip()
    # replace occurrences like '50%' with '(50/100)'
    import re
    expr = re.sub(r'(\d+(?:\.\d+)?)\s*%', r'(\1/100)', expr)

    # parse AST
    node = ast.parse(expr, mode='eval')
    return _eval_ast(node)

def to_fraction(n: Number) -> Fraction:
    if isinstance(n, Fraction):
        return n
    if isinstance(n, int):
        return Fraction(n, 1)
    return Fraction(str(n)).limit_denominator()

def gcd(a: int, b: int) -> int:
    return math.gcd(a, b)

def lcm(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return abs(a*b) // math.gcd(a,b)

def base_to_int(s: str) -> int:
    """Detects prefix 0b/0o/0x or accepts base:number like 'bin:101'."""
    s = s.strip().lower()
    if s.startswith("0b"):
        return int(s, 2)
    if s.startswith("0o"):
        return int(s, 8)
    if s.startswith("0x"):
        return int(s, 16)
    if ":" in s:
        prefix, num = s.split(":",1)
        if prefix in ("bin","b"):
            return int(num, 2)
        if prefix in ("oct","o"):
            return int(num, 8)
        if prefix in ("hex","h"):
            return int(num, 16)
    return int(s)

def int_to_bases(n: int) -> Dict[str,str]:
    return {"bin": bin(n), "oct": oct(n), "hex": hex(n), "dec": str(n)}

def mod_inverse(a: int, m: int) -> Optional[int]:
    """Return modular inverse a^-1 mod m if exists, else None."""
    a = a % m
    try:
        # Python 3.8+ has pow with mod inverse support if gcd==1
        return pow(a, -1, m)
    except TypeError:
        # fallback extended Euclid
        def egcd(a,b):
            if b == 0:
                return (1,0,a)
            x,y,g = egcd(b, a % b)
            return (y, x - (a//b)*y, g)
        x,y,g = egcd(a,m)
        if g != 1:
            return None
        return x % m
    except ValueError:
        return None

def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n in (2,3):
        return True
    if n % 2 == 0:
        return False
    r = int(n**0.5)
    for i in range(3, r+1, 2):
        if n % i == 0:
            return False
    return True

def factorize(n: int) -> List[Tuple[int,int]]:
    """Return list of (prime, exponent)."""
    n0 = abs(n)
    factors = []
    d = 2
    while d*d <= n0:
        if n0 % d == 0:
            cnt = 0
            while n0 % d == 0:
                n0 //= d
                cnt += 1
            factors.append((d,cnt))
        d += 1 if d==2 else 2
    if n0 > 1:
        factors.append((n0,1))
    return factors

def mean_median_mode(nums: List[Number]) -> Dict[str, Any]:
    # convert Fractions to float for mean/median but return fractions optionally
    if not nums:
        raise ValueError("Empty list")
    nums_f = [float(n) for n in nums]
    try:
        mode = statistics.mode(nums_f)
    except statistics.StatisticsError:
        # multiple modes or no unique mode
        mode = None
    return {"mean": statistics.mean(nums_f), "median": statistics.median(nums_f), "mode": mode}

# Main class
class ArithmeticTool:
    DEFAULT_OPS = [
        'eval', 'fraction', 'percent', 'gcd', 'lcm', 'base_convert',
        'mod_inverse', 'is_prime', 'factorize', 'round', 'floor', 'ceil',
        'stats'
    ]

    def __init__(self):
        self.history: List[Dict[str,Any]] = []

    def arithmetic_ops(self,
                       expression: Optional[str] = None,
                       ops: Optional[List[str]] = None,
                       numbers: Optional[List[Number]] = None,
                       base_input: Optional[str] = None,
                       mod_pair: Optional[Tuple[int,int]] = None,
                       round_digits: Optional[int] = None
                       ) -> Dict[str, Any]:
        """
        expression: arithmetic expression string (e.g. '2+3*4', '50% of 200' -> '50%*200' or '50%')
        numbers: numeric list for stats or gcd/lcm (if provided)
        base_input: string like '0b101' or 'bin:101'
        mod_pair: (a,m) for mod inverse
        round_digits: int for rounding
        """
        if ops is None:
            ops = self.DEFAULT_OPS[:]
        results: Dict[str, Any] = {}

        for op in ops:
            try:
                if op == 'eval':
                    if expression is None:
                        results['eval'] = "Provide expression"
                    else:
                        results['eval'] = safe_eval(expression)
                elif op == 'fraction':
                    if expression is None:
                        results['fraction'] = "Provide expression"
                    else:
                        val = safe_eval(expression)
                        results['fraction'] = to_fraction(val)
                elif op == 'percent':
                    if expression is None:
                        results['percent'] = "Provide something like '50%' or '20%*300'"
                    else:
                        # percent handled in safe_eval by replacement
                        results['percent'] = safe_eval(expression)
                elif op == 'gcd':
                    if numbers:
                        a,b = int(numbers[0]), int(numbers[1]) if len(numbers)>1 else (int(numbers[0]), 0)
                        results['gcd'] = gcd(a,b)
                    else:
                        results['gcd'] = "Provide numbers list [a,b]"
                elif op == 'lcm':
                    if numbers:
                        a,b = int(numbers[0]), int(numbers[1]) if len(numbers)>1 else (int(numbers[0]), 0)
                        results['lcm'] = lcm(a,b)
                    else:
                        results['lcm'] = "Provide numbers list [a,b]"
                elif op == 'base_convert':
                    if base_input is None:
                        results['base_convert'] = "Provide base_input string"
                    else:
                        i = base_to_int(base_input)
                        results['base_convert'] = int_to_bases(i)
                elif op == 'mod_inverse':
                    if mod_pair:
                        a,m = mod_pair
                        results['mod_inverse'] = mod_inverse(a,m)
                    else:
                        results['mod_inverse'] = "Provide mod_pair (a,m)"
                elif op == 'is_prime':
                    if numbers:
                        results['is_prime'] = is_prime(int(numbers[0]))
                    elif expression:
                        results['is_prime'] = is_prime(int(safe_eval(expression)))
                    else:
                        results['is_prime'] = "Provide number"
                elif op == 'factorize':
                    if numbers:
                        results['factorize'] = factorize(int(numbers[0]))
                    elif expression:
                        results['factorize'] = factorize(int(safe_eval(expression)))
                    else:
                        results['factorize'] = "Provide number"
                elif op == 'round':
                    val = safe_eval(expression) if expression else None
                    if val is None:
                        results['round'] = "Provide expression"
                    else:
                        if round_digits is None:
                            results['round'] = round(float(val))
                        else:
                            results['round'] = round(float(val), round_digits)
                elif op == 'floor':
                    val = safe_eval(expression) if expression else None
                    results['floor'] = math.floor(float(val)) if val is not None else "Provide expression"
                elif op == 'ceil':
                    val = safe_eval(expression) if expression else None
                    results['ceil'] = math.ceil(float(val)) if val is not None else "Provide expression"
                elif op == 'stats':
                    if numbers:
                        results['stats'] = mean_median_mode(numbers)
                    else:
                        results['stats'] = "Provide numbers list"
                else:
                    results[op] = f"Unknown op: {op}"
            except Exception as e:
                results[op] = f"Error: {e}"

        # push to history
        self.history.append({"expression": expression, "ops": ops, "results": results})
        return results

    def display_results(self, results: Dict[str,Any]):
        for k,v in results.items():
            print(f"--- {k} ---")
            print(v)

    def to_json(self, results: Dict[str,Any]) -> str:
        def _conv(v):
            if isinstance(v, Fraction):
                return f"{v.numerator}/{v.denominator}"
            if isinstance(v, (list, tuple)):
                return [_conv(x) for x in v]
            if isinstance(v, dict):
                return {str(kk): _conv(vv) for kk,vv in v.items()}
            return v
        return json.dumps({k:_conv(v) for k,v in results.items()}, indent=2)

def run_interactive():
    print("=== ArithmeticTool interactive ===")
    at = ArithmeticTool()
    expr = input("Enter arithmetic expression (supports + - * / ** %, //, parentheses). Use % like '50%' or '50%*200'):\n").strip()
    ops_in = input("Ops (comma separated) or ENTER for defaults (eval,fraction,percent,gcd,lcm,base_convert,mod_inverse,is_prime,factorize,round,floor,ceil,stats):\n").strip()
    ops = [o.strip() for o in ops_in.split(",")] if ops_in else None
    numbers = None
    if 'gcd' in (ops or []) or 'lcm' in (ops or []) or 'is_prime' in (ops or []) or 'factorize' in (ops or []) or 'stats' in (ops or []):
        ns = input("Enter numbers list as comma separated (e.g. 12,18) if needed: ").strip()
        if ns:
            numbers = [Fraction(x.strip()) if '/' in x else float(x.strip()) if '.' in x else int(x.strip()) for x in ns.split(",")]
    base_input = None
    if 'base_convert' in (ops or []):
        base_input = input("Enter base string like '0b101' or 'bin:101' or '0x1f': ").strip()
    mod_pair = None
    if 'mod_inverse' in (ops or []):
        mp = input("Enter mod pair 'a,m' for modular inverse (e.g. 3,11): ").strip()
        if mp:
            a,m = [int(x.strip()) for x in mp.split(",")]
            mod_pair = (a,m)
    rd = None
    if 'round' in (ops or []):
        rd_s = input("Digits to round to (ENTER for nearest int): ").strip()
        if rd_s:
            rd = int(rd_s)

    results = at.arithmetic_ops(expression=expr, ops=ops, numbers=numbers, base_input=base_input, mod_pair=mod_pair, round_digits=rd)
    at.display_results(results)
    if input("Save JSON? (y/N): ").lower().startswith('y'):
        fn = input("Filename (default arithmetic_results.json): ").strip() or "arithmetic_results.json"
        with open(fn, "w") as f:
            f.write(at.to_json(results))
        print("Saved to", fn)
    print("Done.")

if __name__ == "__main__":
    run_interactive()
