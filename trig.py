"""
trig_tool.py

TrigTool: utilities for trigonometric expressions using SymPy.
Features:
 - parse trig expressions
 - simplify_trig, expand_trig, trigsimp, rewrite_trig
 - deg2rad / rad2deg helpers and convert expression from degrees to radians
 - evaluate expressions with angles given in degrees
 - derivative, integral, limit, solve
 - pretty printing and JSON export
 - interactive CLI (run_interactive)
"""

import sympy as sp
import json
from typing import Any, Dict, List, Optional, Union

ExprLike = Union[str, sp.Expr]

def parse_expr_input(text: str) -> sp.Expr:
    """
    Safely parse a user expression into a SymPy expression.
    Accepts standard sympy math syntax, e.g. "sin(x) + cos(2*x)" or "sin(30*pi/180)".
    """
    if not text or not text.strip():
        raise ValueError("Empty expression")
    try:
        return sp.sympify(text, evaluate=True)
    except Exception as e:
        raise ValueError(f"Could not parse expression: {e}")

def deg2rad_value(deg: Union[int, float, sp.Basic]) -> sp.Expr:
    """Convert a numeric or symbolic degree value to radians (deg * pi/180)."""
    return sp.sympify(deg) * sp.pi / 180

def rad2deg_value(rad: Union[int, float, sp.Basic]) -> sp.Expr:
    """Convert radians to degrees (rad * 180/pi)."""
    return sp.sympify(rad) * 180 / sp.pi

def expr_degrees_to_radians(expr: sp.Expr, angle_symbols: Optional[List[str]] = None) -> sp.Expr:
    """
    Convert an expression where angles are written in degrees to an expression in radians.
    - If angle_symbols is None, attempt to replace any function argument that is a plain number
      like sin(30) -> sin(30*pi/180). This is conservative: only replaces integer/float literals.
    - If angle_symbols provided (e.g. ['theta']), it will replace occurrences of Symbol('theta')
      by theta*pi/180 (so theta interpreted as degrees).
    NOTE: If your expression already has explicit pi (e.g., sin(pi/6)), don't convert it.
    """
    expr = sp.sympify(expr)
    # replace numeric literal function arguments:
    def _replace_numeric_args(e):
        if isinstance(e, sp.Function):
            # replace numeric args by arg*pi/180 when arg is number (not containing pi)
            args = list(e.args)
            new_args = []
            changed = False
            for a in args:
                if a.is_Number and not a.has(sp.pi):
                    new_args.append(a * sp.pi / 180)
                    changed = True
                else:
                    new_args.append(a)
            if changed:
                return e.func(*new_args)
        return None

    expr2 = sp.preorder_traversal(expr)
    # apply numeric-arg replacement via xreplace/replace
    expr = expr.xreplace({n: _replace_numeric_args(n) for n in list(sp.preorder_traversal(expr)) if isinstance(n, sp.Function)})
    # replace named angle symbols if provided
    if angle_symbols:
        for s in angle_symbols:
            sym = sp.Symbol(s)
            expr = expr.xreplace({sym: sym * sp.pi / 180})
    return expr

def expr_radians_to_degrees(expr: sp.Expr, angle_symbols: Optional[List[str]] = None) -> sp.Expr:
    """
    Replace occurrences of symbol* pi/180 back to symbol (degrees) for nicer display.
    Also transforms numeric radian values to degree numeric values when possible.
    This is heuristic and intended for pretty-printing.
    """
    expr = sp.sympify(expr)

    # replace symbolic pattern x*pi/180 -> x
    x = sp.Wild('x')
    pattern = x * sp.pi / 180
    expr = sp.traverse_replace(expr, lambda e: e.xreplace({}) if not isinstance(e, sp.Basic) else e)
    # Use replace method
    expr = expr.replace(lambda t: t.is_Mul and any(f == sp.pi for f in t.args),
                        lambda t: sp.simplify(t/ (sp.pi/180)) if (t % (sp.pi/180)) == 0 else t)
    # fallback: attempt to replace (sym*pi/180) -> sym for provided angle_symbols
    if angle_symbols:
        for s in angle_symbols:
            sym = sp.Symbol(s)
            expr = expr.xreplace({sym * sp.pi / 180: sym})
    return expr

def _to_json_compatible(obj: Any) -> Any:
    if isinstance(obj, sp.Matrix):
        return [list(map(lambda x: float(x.evalf()) if x.is_real else str(x), row)) for row in obj.tolist()]
    if isinstance(obj, sp.Basic):
        try:
            if obj.is_real:
                return float(obj.evalf())
        except Exception:
            pass
        return str(obj)
    if isinstance(obj, (list, tuple)):
        return [_to_json_compatible(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _to_json_compatible(v) for k, v in obj.items()}
    return obj

class TrigTool:
    DEFAULT_OPS = [
        'simplify_trig', 'expand_trig', 'trigsimp', 'rewrite_trig',
        'diff', 'integrate', 'limit', 'solve', 'eval', 'deg_to_rad_expr',
        'rad_to_deg_expr', 'evaluate_in_degrees'
    ]

    def __init__(self, numeric: bool = False):
        self.numeric = numeric

    def pretty(self, obj: Any) -> str:
        if isinstance(obj, sp.Basic):
            return sp.pretty(obj)
        if isinstance(obj, dict):
            return json.dumps({k: str(v) for k, v in obj.items()}, indent=2)
        return str(obj)

    def trig_ops(self, expr: ExprLike, ops: Optional[List[str]] = None,
                 var: Optional[str] = 'x', solve_for: Optional[str] = None,
                 angle_symbols: Optional[List[str]] = None,
                 deg_value: Optional[Union[int, float]] = None) -> Dict[str, Any]:
        """
        Perform trig operations on expr.

        Parameters:
        - expr: expression string or sympy.Expr
        - ops: list of operations to run (see DEFAULT_OPS)
        - var: variable name used for derivative/integral/limit/solve
        - solve_for: symbol to solve for (string)
        - angle_symbols: list of symbol names that should be interpreted as degrees when converting
        - deg_value: numeric degree value used for evaluate_in_degrees if provided
        """
        E = parse_expr_input(str(expr)) if not isinstance(expr, sp.Basic) else expr
        var_sym = sp.Symbol(var)

        if ops is None:
            ops = self.DEFAULT_OPS[:]

        results: Dict[str, Any] = {}
        for op in ops:
            try:
                if op == 'simplify_trig':
                    results['simplify_trig'] = sp.simplify(sp.trigsimp(E))
                elif op == 'expand_trig':
                    results['expand_trig'] = sp.expand_trig(E)
                elif op == 'trigsimp':
                    results['trigsimp'] = sp.trigsimp(E)  # attempts trig-specific simplifications
                elif op == 'rewrite_trig':
                    # example: E.rewrite(sp.exp) or E.rewrite(sp.cos)
                    results['rewrite_trig'] = {
                        'as_exp': E.rewrite(sp.exp) if hasattr(E, 'rewrite') else E,
                        'as_cos_sin': E.rewrite(sp.cos) if hasattr(E, 'rewrite') else E
                    }
                elif op == 'diff':
                    results['diff'] = sp.diff(E, var_sym)
                elif op == 'integrate':
                    results['integrate'] = sp.integrate(E, var_sym)
                elif op == 'limit':
                    results['limit'] = sp.limit(E, var_sym, 0)
                elif op == 'solve':
                    target = solve_for if solve_for else var
                    results['solve'] = sp.solve(sp.Eq(E, 0), sp.Symbol(target))
                elif op == 'eval':
                    if self.numeric:
                        results['eval'] = sp.N(E)
                    else:
                        results['eval'] = E
                elif op == 'deg_to_rad_expr':
                    # Convert expressions where angle_symbols represent degrees or numeric args exist
                    results['deg_to_rad_expr'] = expr_degrees_to_radians(E, angle_symbols=angle_symbols)
                elif op == 'rad_to_deg_expr':
                    results['rad_to_deg_expr'] = expr_radians_to_degrees(E, angle_symbols=angle_symbols)
                elif op == 'evaluate_in_degrees':
                    # Evaluate E treating provided variable or symbol list as degrees.
                    # If deg_value provided numeric, substitute var=deg_value (degrees)
                    # and convert to radians before evaluating.
                    if deg_value is None:
                        # if no numeric value, just substitute var -> var*pi/180
                        conv = expr_degrees_to_radians(E, angle_symbols=angle_symbols)
                        results['evaluate_in_degrees'] = conv
                    else:
                        # substitute the variable with deg2rad_value(deg_value) and evaluate numeric
                        rad_val = deg2rad_value(deg_value)
                        conv_expr = E.xreplace({sp.Symbol(var): rad_val}) if not angle_symbols else expr_degrees_to_radians(E, angle_symbols=angle_symbols)
                        # ensure substitution is correct for other symbols?
                        res_eval = conv_expr.evalf() if self.numeric else conv_expr
                        results['evaluate_in_degrees'] = res_eval
                else:
                    results[op] = f"Unknown op: {op}"
            except Exception as e:
                results[op] = f"Error: {e}"
        return results

    def display_results(self, results: Dict[str, Any], latex: bool=False):
        for k, v in results.items():
            print(f"\n--- {k} ---")
            if isinstance(v, sp.Basic):
                print(sp.pretty(v))
                if latex:
                    print("\nLaTeX:\n", sp.latex(v))
            else:
                try:
                    print(self.pretty(v))
                except:
                    print(str(v))

    def to_json(self, results: Dict[str, Any]) -> str:
        return json.dumps({k: _to_json_compatible(v) for k, v in results.items()}, indent=2)


def run_interactive():
    print("=== TrigTool interactive ===")
    raw = input("Enter trig expression (e.g. sin(x) + cos(2*x) or sin(30) ):\n")
    try:
        E = parse_expr_input(raw)
    except Exception as e:
        print("Parse error:", e)
        return
    print("Parsed expression:", sp.pretty(E))

    numeric = input("Use numeric approximations? (y/N): ").lower().startswith('y')
    tt = TrigTool(numeric=numeric)

    ops_in = input("Ops (comma separated) or ENTER for defaults:\n").strip()
    ops = [o.strip() for o in ops_in.split(",")] if ops_in else None

    var = input("Main variable name (default 'x'):\n").strip() or 'x'
    angle_syms = input("Angle variable names that should be interpreted as degrees (comma separated), or ENTER to skip:\n").strip()
    angle_symbols = [s.strip() for s in angle_syms.split(",")] if angle_syms else None

    deg_val = None
    if 'evaluate_in_degrees' in (ops or []):
        dv = input("If you want to evaluate numerically, enter degree value (e.g. 30) or ENTER to just convert expression:\n").strip()
        if dv:
            try:
                deg_val = float(dv)
            except:
                deg_val = sp.sympify(dv)

    results = tt.trig_ops(E, ops=ops, var=var, angle_symbols=angle_symbols, deg_value=deg_val)
    tt.display_results(results, latex=True)

    if input("Save JSON? (y/N): ").lower().startswith('y'):
        fname = input("Filename (default trig_results.json): ").strip() or "trig_results.json"
        with open(fname, "w") as f:
            f.write(tt.to_json(results))
        print("Saved to", fname)
    print("Done.")

if __name__ == "__main__":
    run_interactive()
