

import sympy as sp
import json
from typing import Any, Dict, List, Optional, Tuple, Union

MatrixLike = Union[sp.Matrix, List[List[Union[int,float,str]]], str]

def parse_matrix_input(text: str) -> sp.Matrix:
    
    txt = text.strip()
    if txt.lower().startswith("matrix"):
        # try sympy parsing
        try:
            return sp.Matrix(eval(txt, {"Matrix": sp.Matrix, "sp": sp}))
        except Exception:
            pass
    
    if txt.startswith("[") and txt.endswith("]"):
        try:
            lst = eval(txt, {})
            return sp.Matrix(lst)
        except Exception:
            pass
    # row/col style
    rows = []
    sep_rows = [r.strip() for r in txt.replace("\n", ";").split(";") if r.strip()]
    for r in sep_rows:
        # split on commas or spaces
        parts = [p for p in r.replace(",", " ").split() if p]
        # convert each element to int/float/symbol
        row = []
        for p in parts:
            try:
                val = int(p)
            except:
                try:
                    val = float(p)
                except:
                    val = sp.sympify(p)
            row.append(val)
        rows.append(row)
    if not rows:
        raise ValueError("Couldn't parse matrix input.")
    return sp.Matrix(rows)


def _to_json_compatible(obj: Any) -> Any:
    """Convert SymPy objects to JSON-serializable Python objects."""
    if isinstance(obj, sp.Matrix):
        return [list(map(lambda x: float(x.evalf()) if x.is_real else str(x), row)) for row in obj.tolist()]
    if isinstance(obj, sp.Basic):
        # try numeric
        try:
            if obj.is_real:
                return float(obj.evalf())
        except Exception:
            pass
        return str(obj)
    if isinstance(obj, (list, tuple)):
        return [_to_json_compatible(x) for x in obj]
    return obj


class MatrixTool:
    DEFAULT_OPS = [
        'determinant','inverse','rank','trace','transpose',
        'eigenvals','eigenvects','rref','lu_decomposition',
        'solve','multiply','add','scalar_mul','adjugate','nullspace'
    ]

    def __init__(self, numeric: bool=False):
        """
        numeric: if True, return numeric approximations for eigenvals/eigenvects etc.
        """
        self.numeric = numeric

    def pretty(self, obj: Any) -> str:
        """Return pretty string for printing (uses sympy.pretty when possible)."""
        if isinstance(obj, sp.Matrix):
            return sp.pretty(obj)
        if isinstance(obj, dict):
            # pretty print small dicts
            return json.dumps({k: str(v) for k,v in obj.items()}, indent=2)
        if isinstance(obj, list):
            return "\n".join(self.pretty(x) for x in obj)
        if isinstance(obj, sp.Basic):
            return sp.pretty(obj)
        return str(obj)

    def matrix_ops(self, A: MatrixLike, ops: Optional[List[str]]=None,
                   b: Optional[MatrixLike]=None, B: Optional[MatrixLike]=None,
                   scalar: Optional[Union[int,float]]=None) -> Dict[str, Any]:
        M = A if isinstance(A, sp.Matrix) else parse_matrix_input(str(A))
        if ops is None:
            ops = self.DEFAULT_OPS[:]
        results: Dict[str, Any] = {}
        for op in ops:
            try:
                if op == 'determinant':
                    results['determinant'] = sp.simplify(M.det())
                elif op == 'inverse':
                    if M.shape[0]==M.shape[1] and M.det() != 0:
                        results['inverse'] = M.inv()
                    else:
                        results['inverse'] = None
                elif op == 'rank':
                    results['rank'] = M.rank()
                elif op == 'trace':
                    results['trace'] = M.trace()
                elif op == 'transpose':
                    results['transpose'] = M.T
                elif op == 'eigenvals':
                    ev = M.eigenvals()
                    if self.numeric:
                        ev = {str(k): float(k.evalf()) for k in ev}
                    results['eigenvals'] = ev
                elif op == 'eigenvects':
                    evs = M.eigenvects()
                    if self.numeric:
                        evs = [(
                            float(e[0].evalf()) if isinstance(e[0], sp.Basic) else e[0],
                            e[1],
                            [sp.Matrix(v).evalf() for v in e[2]]
                        ) for e in evs]
                    results['eigenvects'] = evs
                elif op == 'rref':
                    results['rref'] = M.rref()
                elif op == 'lu_decomposition':
                    results['lu_decomposition'] = M.LUdecomposition()
                elif op == 'solve':
                    if b is None:
                        results['solve'] = "Provide b (RHS)"
                    else:
                        Bmat = b if isinstance(b, sp.Matrix) else parse_matrix_input(str(b))
                        if M.shape[0] == M.shape[1] and M.det() != 0:
                            results['solve'] = M.inv() * Bmat
                        else:
                            try:
                                results['solve'] = M.LUsolve(Bmat)
                            except Exception as e:
                                results['solve'] = f"Could not solve: {e}"
                elif op == 'multiply':
                    if B is None:
                        results['multiply'] = "Provide B"
                    else:
                        Bmat = B if isinstance(B, sp.Matrix) else parse_matrix_input(str(B))
                        results['multiply'] = M * Bmat
                elif op == 'add':
                    if B is None:
                        results['add'] = "Provide B"
                    else:
                        Bmat = B if isinstance(B, sp.Matrix) else parse_matrix_input(str(B))
                        results['add'] = M + Bmat
                elif op == 'scalar_mul':
                    if scalar is None:
                        results['scalar_mul'] = "Provide scalar"
                    else:
                        results['scalar_mul'] = scalar * M
                elif op == 'adjugate':
                    results['adjugate'] = M.adjugate()
                elif op == 'nullspace':
                    results['nullspace'] = M.nullspace()
                else:
                    results[op] = f"Unknown op: {op}"
            except Exception as e:
                results[op] = f"Error: {e}"
        return results

    def display_results(self, results: Dict[str, Any], latex: bool=False):
        """Nicely print results to console. Optionally show LaTeX strings for matrices."""
        for k, v in results.items():
            print(f"\n--- {k} ---")
            if isinstance(v, sp.Matrix):
                print(self.pretty(v))
                if latex:
                    print("\nLaTeX:")
                    print(sp.latex(v))
            else:
                # pretty print sympy types & lists
                try:
                    print(self.pretty(v))
                except Exception:
                    print(str(v))

    def to_json(self, results: Dict[str, Any]) -> str:
        """Return JSON string with JSON-serializable values."""
        out = {k: _to_json_compatible(v) for k, v in results.items()}
        return json.dumps(out, indent=2)


def run_interactive():
    print("=== MatrixTool interactive ===")
    mt = MatrixTool()
    raw = input("Enter matrix A (e.g. [[1,2,3],[4,5,6],[7,8,9]] or '1 2 3;4 5 6;7 8 9'):\n")
    try:
        A = parse_matrix_input(raw)
    except Exception as e:
        print("Parse error:", e)
        return
    print("Matrix A parsed as:")
    print(sp.pretty(A))
    mt = MatrixTool(numeric=('y' in input("Use numeric approximations? (y/N): ").lower()))
    # choose operations
    print("\nAvailable ops: determinant, inverse, rank, trace, transpose, eigenvals, eigenvects, rref, lu_decomposition, solve, multiply, add, scalar_mul, adjugate, nullspace")
    ops_input = input("Ops (comma separated) or ENTER for defaults:\n").strip()
    ops = [o.strip() for o in ops_input.split(",")] if ops_input else None

    b = None; B = None; scalar = None
    if ops and ('solve' in ops or 'lu_solve' in ops):
        br = input("Enter RHS b (vector or column) for solve (or leave empty):\n").strip()
        if br:
            b = parse_matrix_input(br)
    if ops and ('multiply' in ops or 'add' in ops):
        Br = input("Enter other matrix B (or leave empty):\n").strip()
        if Br:
            B = parse_matrix_input(Br)
    if ops and ('scalar_mul' in ops):
        sr = input("Enter scalar (number): ").strip()
        try:
            scalar = float(sr) if '.' in sr else int(sr)
        except:
            scalar = sp.sympify(sr)

    results = mt.matrix_ops(A, ops=ops, b=b, B=B, scalar=scalar)
    mt.display_results(results, latex=True)

    save_json = input("\nSave results as JSON file? (y/N): ").lower().startswith('y')
    if save_json:
        fname = input("Filename (default results.json): ").strip() or "results.json"
        with open(fname, "w") as f:
            f.write(mt.to_json(results))
        print("Saved to", fname)
    print("Done.")

# If run as a script, start the interactive mode:
if __name__ == "__main__":
    run_interactive()
