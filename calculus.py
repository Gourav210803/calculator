"""
calculus_tool.py

Features:
- Interactive CLI (run_interactive)
- Programmatic API via CalculusTool().calculus_ops(expr, ops=..., vars=..., ...)
- Pretty printing using sympy.pretty and LaTeX output
- JSON export of results
"""

import sympy as sp
import json
from typing import Any, Dict, List, Optional, Union

ExprLike = Union[str, sp.Expr]

def parse_expr_input(text: str, local_symbols: Optional[Dict[str, sp.Symbol]] = None) -> sp.Expr:
    """
    Parse a user expression string into a SymPy expression.
    Examples accepted:
      - "sin(x)*exp(x)"
      - "x**2 + 2*x + 1"
      - "x,y" for variable lists is not parsed here.
    """
    txt = text.strip()
    if not txt:
        raise ValueError("Empty expression")
    # Basic safe eval using sympy.sympify with common functions enabled
    try:
        # Provide typical math functions in namespace
        namespace = {}
        if local_symbols:
            namespace.update(local_symbols)
        # sympify uses sympy names (sin, cos, exp, sqrt...) by default
        expr = sp.sympify(txt, locals=namespace)
        return expr
    except Exception as e:
        raise ValueError(f"Could not parse expression: {e}")

def _to_json_compatible(obj: Any) -> Any:
    """Convert SymPy objects to JSON-serializable objects (friendly)."""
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

class CalculusTool:
    DEFAULT_OPS = [
        'simplify','expand','differentiate','partial_diff','integrate','definite_integral',
        'limit','series','taylor','solve','odesolve','subs','eval','numeric'
    ]

    def __init__(self, numeric: bool=False):
        """
        numeric: if True, return numeric approximations for results where appropriate.
        """
        self.numeric = numeric

    def pretty(self, obj: Any) -> str:
        if isinstance(obj, sp.Expr) or isinstance(obj, sp.Basic):
            return sp.pretty(obj)
        if isinstance(obj, dict):
            return json.dumps({k: str(v) for k, v in obj.items()}, indent=2)
        return str(obj)

    def calculus_ops(self,
                     expr: ExprLike,
                     ops: Optional[List[str]] = None,
                     variables: Optional[Union[str, List[str]]] = None,
                     var_values: Optional[Dict[str, Union[int, float, str]]] = None,
                     ode_ivp: Optional[Dict[str, Any]] = None,
                     series_order: int = 6,
                     limit_point: Optional[Union[int, float, str]] = None,
                     integral_limits: Optional[Union[List[Union[str, float, int]], List[List[Union[str,float,int]]]]] = None
                     ) -> Dict[str, Any]:
        """
        Main API to perform calculus operations.

        Parameters:
        - expr: expression string or sympy.Expr
        - ops: list of operations. If None, use DEFAULT_OPS.
        - variables: variable names string or list (e.g. 'x' or ['x','y'])
        - var_values: dictionary for substitution/evaluation, e.g. {'x':2, 'y':5}
        - ode_ivp: dict for ODE solving: {'y': 'y(x)', 'ode': 'Eq(diff(y(x),x,2) + y(x), 0)', 'ics': {x0: y0, x1: y1}}
        - series_order: number of terms for series/taylor
        - limit_point: point for limit (e.g. 0 or sp.oo or 'oo')
        - integral_limits: for definite integrals: 
            either [lower, upper] for single variable or [[a,b],[c,d]] for multiple integrals.
        """
        # prepare expr and variables
        if isinstance(expr, sp.Basic):
            E = expr
        else:
            E = parse_expr_input(str(expr))

        # variables handling
        if variables is None:
            # try to infer free symbols (but order may be arbitrary)
            vars_syms = list(E.free_symbols)
        else:
            if isinstance(variables, str):
                var_names = [v.strip() for v in variables.replace(",", " ").split()]
            else:
                var_names = variables
            vars_syms = [sp.Symbol(v) for v in var_names]

        results: Dict[str, Any] = {}
        if ops is None:
            ops = self.DEFAULT_OPS[:]

        for op in ops:
            try:
                if op == 'simplify':
                    results['simplify'] = sp.simplify(E)
                elif op == 'expand':
                    results['expand'] = sp.expand(E)
                elif op == 'differentiate':
                    # full derivative wrt first variable if exists
                    if not vars_syms:
                        results['differentiate'] = f"No variable available to differentiate."
                    else:
                        results['differentiate'] = sp.diff(E, vars_syms[0])
                elif op == 'partial_diff':
                    # compute partial derivatives for all variables
                    pd = {str(v): sp.diff(E, v) for v in vars_syms}
                    results['partial_diff'] = pd
                elif op == 'integrate':
                    # indefinite integral wrt first variable
                    if not vars_syms:
                        results['integrate'] = "No variable available for integration."
                    else:
                        results['integrate'] = sp.integrate(E, vars_syms[0])
                elif op == 'definite_integral':
                    if not integral_limits:
                        results['definite_integral'] = "Provide integral_limits=[lower, upper]"
                    else:
                        # single variable definite integral support
                        if isinstance(integral_limits[0], (list, tuple)):
                            # support multiple integrals (nested)
                            res = E
                            for vlim, v in zip(integral_limits, vars_syms):
                                a, b = vlim
                                res = sp.integrate(res, (v, sp.sympify(a), sp.sympify(b)))
                            results['definite_integral'] = res
                        else:
                            a, b = integral_limits
                            results['definite_integral'] = sp.integrate(E, (vars_syms[0], sp.sympify(a), sp.sympify(b)))
                elif op == 'limit':
                    pt = limit_point if limit_point is not None else 0
                    results['limit'] = sp.limit(E, vars_syms[0], sp.sympify(pt))
                elif op in ('series','taylor'):
                    # taylor series at 0 by default
                    results['series'] = sp.series(E, vars_syms[0], 0, series_order)
                elif op == 'solve':
                    # solve equation or expression==0
                    # If expression contains '=', use sympy.Eq; else solve for zero
                    if isinstance(E, sp.Equality) or '=' in str(expr):
                        # try to handle "f(x) = 0" style
                        # user should pass Eq if possible; fallback:
                        results['solve'] = sp.solve(E, *vars_syms)
                    else:
                        results['solve'] = sp.solve(sp.Eq(E, 0), *vars_syms)
                elif op == 'odesolve':
                    # ode_ivp: {'y': 'y(x)', 'ode': 'diff(y(x),x) + y(x) - sin(x)', 'ics': {0:1}}
                    if not ode_ivp:
                        results['odesolve'] = "Provide ode_ivp dict"
                    else:
                        # parse y symbol and ODE
                        y_str = ode_ivp.get('y')
                        ode_str = ode_ivp.get('ode')
                        ics = ode_ivp.get('ics', {})
                        if not y_str or not ode_str:
                            results['odesolve'] = "ode_ivp must include 'y' and 'ode' keys"
                        else:
                            # example: y(x) -> y = sp.Function('y')(x)
                            # evaluate ode_str in a local namespace where diff and Function exist
                            x = sp.symbols('x')
                            yfunc = sp.Function(y_str.split("(")[0])(x) if "(" in y_str else sp.Function(y_str)(x)
                            local_ns = {'x': x, str(yfunc.func): yfunc.func, 'sin': sp.sin, 'cos': sp.cos, 'exp': sp.exp, 'sp': sp}
                            try:
                                ode_parsed = sp.sympify(ode_str, locals=local_ns)
                                sol = sp.dsolve(ode_parsed, yfunc, ics=ics if ics else None)
                                results['odesolve'] = sol
                            except Exception as e:
                                results['odesolve'] = f"Could not parse/solve ODE: {e}"
                elif op == 'subs':
                    if not var_values:
                        results['subs'] = "Provide var_values dict"
                    else:
                        subbed = E.subs({sp.Symbol(k): v for k, v in var_values.items()})
                        results['subs'] = subbed
                elif op == 'eval':
                    # evaluate numeric (float) after substitution if provided
                    subbed = E
                    if var_values:
                        subbed = E.subs({sp.Symbol(k): v for k, v in var_values.items()})
                    results['eval'] = subbed.evalf() if self.numeric else subbed
                elif op == 'numeric':
                    results['numeric'] = sp.N(E)
                else:
                    results[op] = f"Unknown op: {op}"
            except Exception as e:
                results[op] = f"Error: {e}"
        return results

    def display_results(self, results: Dict[str, Any], latex: bool=False):
        for k, v in results.items():
            print(f"\n--- {k} ---")
            try:
                if isinstance(v, dict):
                    for kk, vv in v.items():
                        print(f"{kk} -> {sp.pretty(vv) if isinstance(vv, sp.Basic) else vv}")
                else:
                    if isinstance(v, sp.Basic):
                        print(sp.pretty(v))
                        if latex:
                            print("\nLaTeX:")
                            print(sp.latex(v))
                    else:
                        print(v)
            except Exception:
                print(str(v))

    def to_json(self, results: Dict[str, Any]) -> str:
        return json.dumps({k: _to_json_compatible(v) for k, v in results.items()}, indent=2)


def run_interactive():
    print("=== CalculusTool interactive ===")
    raw = input("Enter expression (e.g. sin(x)*exp(x) or x**2 + y**2):\n")
    try:
        E = parse_expr_input(raw)
    except Exception as e:
        print("Error parsing expression:", e)
        return
    print("Parsed expression:")
    print(sp.pretty(E))
    numeric = input("Use numeric approximations where possible? (y/N): ").lower().startswith('y')
    ct = CalculusTool(numeric=numeric)

    vars_in = input("Enter variables (comma separated) or ENTER to auto-detect:\n").strip()
    variables = None if not vars_in else [v.strip() for v in vars_in.split(",")]

    print("\nAvailable ops: simplify, expand, differentiate, partial_diff, integrate, definite_integral, limit, series, solve, odesolve, subs, eval, numeric")
    ops_in = input("Ops (comma separated) or ENTER for defaults:\n").strip()
    ops = [o.strip() for o in ops_in.split(",")] if ops_in else None

    var_values = None
    if 'subs' in (ops or []) or 'eval' in (ops or []):
        vs = input("Enter substitutions as comma-separated pairs (x=2,y=3) or ENTER to skip:\n").strip()
        if vs:
            var_values = {}
            for pair in [p.strip() for p in vs.split(",") if p.strip()]:
                if "=" in pair:
                    k, val = pair.split("=", 1)
                    try:
                        var_values[k.strip()] = sp.sympify(val.strip())
                    except:
                        var_values[k.strip()] = val.strip()

    integral_limits = None
    if 'definite_integral' in (ops or []):
        il = input("Enter integral limits as 'a,b' or for multiple integrals 'a,b; c,d':\n").strip()
        if il:
            if ";" in il:
                integral_limits = []
                for part in il.split(";"):
                    a,b = [s.strip() for s in part.split(",")]
                    integral_limits.append([a,b])
            else:
                a,b = [s.strip() for s in il.split(",")]
                integral_limits = [a,b]

    limit_point = None
    if 'limit' in (ops or []):
        lp = input("Limit point (e.g. 0, oo, -oo) or ENTER for 0:\n").strip()
        limit_point = lp if lp else 0

    ode_ivp = None
    if 'odesolve' in (ops or []):
        print("For ODE solve enter e.g.: y='y(x)', ode='diff(y(x), x, 2) + y(x)', ics as Python dict")
        y = input("y (e.g. y(x)):\n").strip()
        ode = input("ode (as expression equal to 0 or Eq(...)):\n").strip()
        ics_raw = input("ics (e.g. {0:1,} or leave empty):\n").strip()
        ics = None
        if ics_raw:
            try:
                ics = eval(ics_raw, {})
            except:
                ics = None
        ode_ivp = {'y': y, 'ode': ode, 'ics': ics}

    series_order = None
    if 'series' in (ops or []) or 'taylor' in (ops or []):
        so = input("Series order (integer, default 6): ").strip()
        try:
            series_order = int(so) if so else 6
        except:
            series_order = 6

    results = ct.calculus_ops(E, ops=ops, variables=variables, var_values=var_values,
                              integral_limits=integral_limits, limit_point=limit_point,
                              ode_ivp=ode_ivp, series_order=series_order)
    ct.display_results(results, latex=True)

    if input("\nSave results to JSON? (y/N): ").lower().startswith('y'):
        fname = input("Filename (default calculus_results.json): ").strip() or "calculus_results.json"
        with open(fname, "w") as f:
            f.write(ct.to_json(results))
        print("Saved to", fname)
    print("Done.")

if __name__ == "__main__":
    run_interactive()
