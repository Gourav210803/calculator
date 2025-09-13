#!/usr/bin/env python3
"""
math_unify.py - unify all local calculator modules into one CLI + interactive frontend.

Usage examples:
    python math_unify.py                # interactive menu
    python math_unify.py basic "2+3*4"  # evaluate basic expression
    python math_unify.py advanced pow 2 8
    python math_unify.py trig sin 45 --deg
    python math_unify.py gui            # launch GUI if present (math_tool_gui.py)

Drop this file in the same folder as your modules (arithmetic.py, advance_arithmetic.py, trig.py, calculus.py, matrix.py, complex.py, calculator.py, etc.)
"""

import argparse
import importlib
import json
import os
import sys
from typing import Any

# Utility: try import module from local directory
def try_import(name: str):
    try:
        return importlib.import_module(name)
    except Exception:
        return None

# Try to import expected modules
mods = {
    'arithmetic': try_import('arithmetic'),
    'advance': try_import('advance_arithmetic') or try_import('advanced_arithmetic') or try_import('advance_arithmetic'),
    'trig': try_import('trig'),
    'calculus': try_import('calculus'),
    'matrix': try_import('matrix'),
    'complex': try_import('complex'),
    'calculator': try_import('calculator'),
    'math_tool': try_import('math_tool'),   # unified earlier version if exists
}

# Helper parse num fallback if module doesn't provide it
def parse_num_fallback(s: str):
    s = s.strip()
    try:
        if '/' in s and not any(c in s for c in 'ijIJ'):
            a,b = s.split('/')
            return int(a)/int(b)
    except Exception:
        pass
    s2 = s.replace('i','j').replace('I','j')
    try:
        return int(s2)
    except Exception:
        pass
    try:
        return float(s2)
    except Exception:
        pass
    try:
        return complex(s2)
    except Exception:
        pass
    raise ValueError(f"Can't parse number: {s!r}")

# pick parse_num from available modules if they expose it
parse_num = None
for mname in ('arithmetic','advance','math_tool','calculator'):
    mm = mods.get(mname)
    if mm and hasattr(mm, 'parse_num'):
        parse_num = getattr(mm, 'parse_num')
        break
if not parse_num:
    parse_num = parse_num_fallback

# small wrappers to call module features safely
def basic_eval(expr: str) -> Any:
    m = mods.get('arithmetic')
    if m and hasattr(m, 'BasicArithmetic'):
        try:
            inst = m.BasicArithmetic()
            return inst.eval(expr)
        except Exception:
            pass
    # try function style if provided
    if m and hasattr(m, 'safe_eval'):
        return m.safe_eval(expr)
    # fallback Python eval (limited)
    return parse_num_fallback(expr) if expr.replace('.','',1).isdigit() else eval(expr, {})

def advanced_call(op: str, args: list) -> Any:
    m = mods.get('advance')
    if not m:
        raise RuntimeError("Advanced module not found (advance_arithmetic.py)")
    # try class-based API if exists
    if hasattr(m, 'AdvancedArithmetic'):
        inst = m.AdvancedArithmetic()
        op = op.lower()
        if op == 'pow':
            return inst.pow(parse_num(args[0]), parse_num(args[1]))
        if op in ('mod_pow','modpow'):
            return inst.mod_pow(int(args[0]), int(args[1]), int(args[2]))
        if op == 'factorial':
            return inst.factorial(int(args[0]))
        if op == 'gamma':
            return inst.gamma(parse_num(args[0]))
        if op in ('root','nth_root','real_root'):
            x = parse_num(args[0])
            k = int(args[1]) if len(args)>1 else 2
            return inst.real_nth_root(x,k)
        if op in ('int_root','integer_nth_root'):
            return inst.integer_nth_root(int(args[0]), int(args[1]))
        if op in ('ncr','comb'):
            return inst.nCr(int(args[0]), int(args[1]))
        if op in ('npr','perm'):
            return inst.nPr(int(args[0]), int(args[1]))
        if op == 'ln':
            return inst.ln(parse_num(args[0]))
        if op == 'log10':
            return inst.log10(parse_num(args[0]))
        if op == 'log':
            base = parse_num(args[1]) if len(args)>1 else None
            return inst.log(parse_num(args[0]), base) if base is not None else inst.log(parse_num(args[0]))
        if op == 'exp':
            return inst.exp(parse_num(args[0]))
        if op == 'isprime':
            return inst.is_prime(int(args[0])) if hasattr(inst, 'is_prime') else inst.is_probable_prime(int(args[0]))
        if op == 'factorize':
            return inst.factorize(int(args[0]))
    # fallback: try module-level functions
    if hasattr(m, 'pow'):
        return getattr(m, 'pow')(*args)
    raise RuntimeError(f"Operation {op} not supported by advanced module")

def trig_call(op: str, arg: str, degrees=False):
    m = mods.get('trig')
    if m and hasattr(m, 'TrigTool'):
        inst = m.TrigTool()
        val = parse_num(arg)
        if op == 'sin': return inst.sin(val) if not degrees else inst.sin(val * math.pi/180)
        if op == 'cos': return inst.cos(val) if not degrees else inst.cos(val * math.pi/180)
        if op == 'tan': return inst.tan(val) if not degrees else inst.tan(val * math.pi/180)
    # math fallback
    import math
    v = parse_num(arg)
    if degrees: v = v * math.pi/180
    if op == 'sin': return math.sin(v)
    if op == 'cos': return math.cos(v)
    if op == 'tan': return math.tan(v)
    raise RuntimeError(f"Trig op {op} not supported")

def calculus_call(op: str, *args):
    m = mods.get('calculus')
    if not m:
        raise RuntimeError("calculus module not found (calculus.py or sympy is required)")
    # assume calculus module exposes CalculusTool class
    if hasattr(m, 'CalculusTool'):
        inst = m.CalculusTool()
        if op == 'diff':
            return inst.diff(args[0], args[1] if len(args)>1 else 'x')
        if op == 'integrate':
            return inst.integrate(args[0], args[1] if len(args)>1 else 'x')
        if op == 'limit':
            return inst.limit(args[0], args[1] if len(args)>1 else 'x', args[2] if len(args)>2 else 0)
        if op == 'series':
            return inst.series(args[0], args[1] if len(args)>1 else 'x', int(args[2]) if len(args)>2 else 6)
        if op == 'solve':
            return inst.solve(args[0], args[1] if len(args)>1 else None)
    raise RuntimeError("Calclus operations not supported by your calculus module")

def matrix_call(op: str, mat_text: str, *args):
    m = mods.get('matrix')
    if not m:
        raise RuntimeError("matrix module not found (matrix.py or sympy is required)")
    if hasattr(m, 'MatrixTool'):
        inst = m.MatrixTool()
        M = inst.parse(mat_text)
        if op == 'det': return inst.det(M)
        if op == 'inv': return inst.inv(M)
        if op == 'rref': return inst.rref(M)
        if op == 'eigen': return inst.eigen(M)
        if op == 'solve':
            b = args[0]
            # accept '1,2,3' or '1;2;3'
            bvec = [s.strip() for s in str(b).replace(';',',').split(',') if s.strip()]
            return inst.solve(M, bvec)
    raise RuntimeError(f"Matrix op {op} not supported")

# CLI
def main():
    parser = argparse.ArgumentParser(prog='math_unify', description='Unified math tools CLI')
    sub = parser.add_subparsers(dest='tool', help='tool to use')

    # basic
    p_basic = sub.add_parser('basic', help='basic arithmetic')
    p_basic.add_argument('expr', nargs='?', help='expression to evaluate')

    # advanced
    p_adv = sub.add_parser('advanced', help='advanced arithmetic')
    p_adv.add_argument('op', nargs='?', help='operation (pow, root, ln, log, exp, factorial, gamma, nCr, nPr, isprime, factorize)')
    p_adv.add_argument('args', nargs='*', help='operation arguments')

    # trig
    p_trig = sub.add_parser('trig', help='trigonometry')
    p_trig.add_argument('op', choices=['sin','cos','tan'], help='sin/cos/tan')
    p_trig.add_argument('value', help='value (number)')
    p_trig.add_argument('--deg', action='store_true', help='treat value as degrees')

    # calculus
    p_calc = sub.add_parser('calc', help='calculus (SymPy/calculus.py required)')
    p_calc.add_argument('op', choices=['diff','integrate','limit','series','solve'])
    p_calc.add_argument('args', nargs='*')

    # matrix
    p_mat = sub.add_parser('matrix', help='matrix ops (matrix.py required)')
    p_mat.add_argument('op', choices=['det','inv','rref','eigen','solve'])
    p_mat.add_argument('matrix', help="Matrix string like '1 2; 3 4' or python-list")
    p_mat.add_argument('--b', help="RHS for solve, e.g. '1,2'")

    # GUI launcher
    p_gui = sub.add_parser('gui', help='Launch GUI if available')

    # generic
    parser.add_argument('--json', action='store_true', help='Output JSON result')

    args = parser.parse_args()

    try:
        if not args.tool:
            # interactive menu fallback
            interactive_menu()
            return

        if args.tool == 'basic':
            if not args.expr:
                print("Provide expression or run without args for interactive mode")
                return
            res = basic_eval(args.expr)
            print(json.dumps(to_jsonable(res)) if args.json else res)
            return

        if args.tool == 'advanced':
            if not args.op:
                print("Provide op name (pow, root, ln, log, exp, factorial, gamma, nCr, nPr, isprime, factorize)")
                return
            res = advanced_call(args.op, args.args)
            print(json.dumps(to_jsonable(res)) if args.json else res)
            return

        if args.tool == 'trig':
            res = trig_call(args.op, args.value, degrees=args.deg)
            print(json.dumps(to_jsonable(res)) if args.json else res)
            return

        if args.tool == 'calc':
            res = calculus_call(args.op, *args.args)
            print(json.dumps(to_jsonable(str(res))) if args.json else res)
            return

        if args.tool == 'matrix':
            res = matrix_call(args.op, args.matrix, args.b)
            print(json.dumps(to_jsonable(str(res))) if args.json else res)
            return

        if args.tool == 'gui':
            # try to run GUI module (math_tool_gui.py expected)
            if os.path.exists('math_tool_gui.py'):
                print("Launching GUI... (close GUI to return here)")
                os.system(f'{sys.executable} math_tool_gui.py')
            else:
                print("math_tool_gui.py not found in current directory.")
            return

    except Exception as e:
        print("Error:", e)
        if os.environ.get('MATH_UNIFY_DEBUG'):
            import traceback; traceback.print_exc()

# Simple interactive menu (light)
def interactive_menu():
    print("Unified Math Tools - Interactive")
    print("Available tools: basic, advanced, trig, calc, matrix, gui, quit")
    while True:
        try:
            cmd = input("\nChoose tool> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nBye"); return
        if not cmd:
            continue
        if cmd in ('quit','exit'):
            print("Bye"); return
        if cmd == 'basic':
            expr = input("expr> ")
            try:
                print("=>", basic_eval(expr))
            except Exception as e:
                print("Error:", e)
        elif cmd == 'advanced':
            op_line = input("advanced cmd (e.g. root 64 3 or pow 2 8)> ")
            if not op_line: continue
            parts = op_line.split(); op = parts[0]; args = parts[1:]
            try:
                print("=>", advanced_call(op, args))
            except Exception as e:
                print("Error:", e)
        elif cmd == 'trig':
            parts = input("trig cmd (e.g. sin 45 deg)> ").split()
            if not parts: continue
            op = parts[0]; val = parts[1] if len(parts)>1 else '0'; deg = 'deg' in parts
            try:
                print("=>", trig_call(op, val, degrees=deg))
            except Exception as e:
                print("Error:", e)
        elif cmd == 'calc':
            op_line = input("calc op (e.g. diff 'x**2' x)> ")
            if not op_line: continue
            parts = op_line.split(); op = parts[0]; args = parts[1:]
            try:
                print("=>", calculus_call(op, *args))
            except Exception as e:
                print("Error:", e)
        elif cmd == 'matrix':
            op = input("matrix op (det/inv/rref/eigen/solve)> ")
            mat = input("matrix (1 2;3 4 or python list)> ")
            b = None
            if op == 'solve':
                b = input("RHS vector (1,2,... or 1;2;... )> ")
            try:
                print("=>", matrix_call(op, mat, b))
            except Exception as e:
                print("Error:", e)
        elif cmd == 'gui':
            if os.path.exists('math_tool_gui.py'):
                os.system(f'{sys.executable} math_tool_gui.py')
            else:
                print("math_tool_gui.py not found")
        else:
            print("Unknown tool; try: basic, advanced, trig, calc, matrix, gui, quit")

def to_jsonable(v: Any):
    if isinstance(v, complex):
        return {'real': v.real, 'imag': v.imag}
    if isinstance(v, (int,str,float,bool)) or v is None:
        return v
    try:
        return json.loads(json.dumps(v))
    except Exception:
        return str(v)

if __name__ == '__main__':
    main()
