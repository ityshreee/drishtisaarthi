"""DrishtiSaarthi answer engine: the model EXTRACTS a structure, this code CALCULATES the answer.
No model call is needed to compute a number, so answers are exact, free and fast.

Graph structure : {"type":"function","expr":"2*sin(x)","domain":[-6.28,6.28],"xlabel":..,"ylabel":..}
Circuit structure: {"type":"circuit","components":[{"id":"V1","kind":"battery","value":"9 V","nodes":["n0","n3"]},
                    {"id":"R1","kind":"resistor","value":"100 ohm","nodes":["n0","n1"]}, ...]}
Use:  solve(structure, {"op": "...", "args": {...}})  -> {"value": number|bool, "unit": str, "text": str}
      ROUTER_PROMPT tells the model how to turn a spoken question into such an op (one tiny text-only call)."""
import math, re
import numpy as np
import sympy as sp

x = sp.Symbol("x", real=True)
ALLOWED = {"sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "exp": sp.exp, "log": sp.log, "ln": sp.log,
           "sqrt": sp.sqrt, "abs": sp.Abs, "Abs": sp.Abs, "pi": sp.pi, "e": sp.E, "x": x}

def parse_expr(s):
    """Safely parse a model-written expression in x. Whitelist of characters and names, no eval of anything else."""
    s = str(s).strip().replace("^", "**").replace("π", "pi").replace("−", "-").replace("×", "*")
    s = re.sub(r"^\s*(y|f\(x\))\s*=\s*", "", s)
    if len(s) > 200 or not re.fullmatch(r"[0-9a-zA-Z_+\-*/().,\s]*", s) or "__" in s:
        raise ValueError("expression has disallowed characters")
    for name in re.findall(r"[A-Za-z_]+", s):
        if name not in ALLOWED:
            raise ValueError(f"unknown name {name!r}")
    s = re.sub(r"(\d)\s*([a-zA-Z(])", r"\1*\2", s)  # 2x -> 2*x
    return sp.sympify(s, locals=ALLOWED)

def _f(expr):
    return sp.lambdify(x, expr, "numpy")

def graph_op(st, op, args):
    expr = parse_expr(st["expr"]); f = _f(expr)
    lo, hi = (st.get("domain") or [-10, 10])
    xs = np.linspace(lo, hi, 20001); ys = np.array(f(xs), dtype=float) * np.ones_like(xs)
    if op == "value_at":
        return float(expr.subs(x, args["x"])), "y"
    if op in ("max_value", "min_value", "argmax", "argmin"):
        i = int(np.nanargmax(ys) if "max" in op else np.nanargmin(ys))
        return (float(ys[i]) if op.endswith("value") else float(xs[i])), "y" if op.endswith("value") else "x"
    if op == "y_intercept":
        return float(expr.subs(x, 0)), "y"
    if op == "x_intercepts":
        roots = []
        for a, b, ya, yb in zip(xs[:-1], xs[1:], ys[:-1], ys[1:]):
            if ya == 0: roots.append(float(a))
            elif ya * yb < 0: roots.append(float(sp.nsolve(expr, x, (a + b) / 2)))
        return sorted(set(round(r, 6) for r in roots)), "x"
    if op == "slope":
        at = args.get("x", (lo + hi) / 2)
        return float(sp.diff(expr, x).subs(x, at)), "y per x"
    if op == "period":
        p = sp.periodicity(expr, x)
        if p is None: raise ValueError("not periodic")
        return float(p), "x"
    if op == "opens_upward":
        d2 = sp.diff(expr, x, 2); mid = (lo + hi) / 2
        return bool(float(d2.subs(x, mid)) > 0), None
    raise ValueError(f"unknown graph op {op!r}")

def _val(v, kind=None):
    if isinstance(v, (int, float)): return float(v)
    t = str(v).lower().replace(",", "").replace("Ω", "").replace("ohms", "").replace("ohm", "").replace("volts", "").replace("volt", "").replace("v", "").replace("ma", "m").replace("a", "").strip()
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*([kmµu]?)", t)
    if not m: raise ValueError(f"cannot read value {v!r}")
    return float(m.group(1)) * {"": 1, "k": 1e3, "m": 1e-3, "µ": 1e-6, "u": 1e-6}[m.group(2)] if kind != "battery" or m.group(2) != "m" else float(m.group(1)) * 1e-3

def circuit_solve(st):
    """Nodal analysis for resistors + one ideal DC voltage source. Returns node voltages, source current."""
    comps = st["components"]; src = [c for c in comps if str(c["kind"]).lower() in ("battery", "source", "voltage_source", "cell")]
    if len(src) != 1: raise ValueError("need exactly one battery")
    src = src[0]; V = _val(src["value"], "battery"); pos, neg = src["nodes"]
    res = [c for c in comps if c is not src and str(c["kind"]).lower() in ("resistor", "r")]
    nodes = sorted({n for c in comps for n in c["nodes"]}); gnd = neg
    idx = {n: i for i, n in enumerate([n for n in nodes if n != gnd])}
    n = len(idx); G = np.zeros((n, n)); I = np.zeros(n)
    for c in res:
        a, b = c["nodes"]; g = 1.0 / _val(c["value"])
        for p, q in ((a, b), (b, a)):
            if p in idx:
                G[idx[p], idx[p]] += g
                if q in idx: G[idx[p], idx[q]] -= g
    # fix source node voltage: replace its row
    k = idx[pos]; G[k, :] = 0; G[k, k] = 1; I[k] = V
    Vn = np.linalg.solve(G, I); volt = {nd: (Vn[idx[nd]] if nd in idx else 0.0) for nd in nodes}
    cur = {c["id"]: abs(volt[c["nodes"][0]] - volt[c["nodes"][1]]) / _val(c["value"]) for c in res}
    total_I = sum(abs(volt[c["nodes"][0]] - volt[c["nodes"][1]]) / _val(c["value"]) for c in res if pos in c["nodes"])
    return V, volt, cur, total_I

def circuit_op(st, op, args):
    V, volt, cur, total_I = circuit_solve(st)
    byid = {c["id"].upper(): c for c in st["components"]}
    if op == "total_resistance": return V / total_I, "ohm"
    if op == "total_current": return total_I, "A"
    if op == "source_voltage": return V, "V"
    cid = str(args.get("id", "")).upper()
    if cid not in byid: raise ValueError(f"no component {cid!r}")
    c = byid[cid]
    if op == "current_through": return cur[c["id"]], "A"
    if op == "voltage_across": return abs(volt[c["nodes"][0]] - volt[c["nodes"][1]]), "V"
    if op == "power": return cur[c["id"]] * abs(volt[c["nodes"][0]] - volt[c["nodes"][1]]), "W"
    raise ValueError(f"unknown circuit op {op!r}")

def solve(structure, request):
    op, args = request["op"], request.get("args", {}) or {}
    fn = graph_op if structure.get("type") in ("function", "graph") else circuit_op
    val, unit = fn(structure, op, args)
    return {"op": op, "value": val, "unit": unit}

ROUTER_PROMPT = """You turn a student's question about a figure into ONE JSON operation. Reply with JSON only, no other text.
Graph ops: value_at (args: x), max_value, min_value, argmax (x where highest), argmin (x where lowest), y_intercept, x_intercepts,
           slope (args: x optional), period, opens_upward.
Circuit ops: total_resistance, total_current, source_voltage, current_through (args: id), voltage_across (args: id), power (args: id).
Example: {"op":"voltage_across","args":{"id":"R2"}}
If no op can answer the question, reply {"op":"none"}.
Figure kind: {kind}
Question: {question}"""

GRAPH_EXTRACT_PROMPT = ('Read this function graph and reply with JSON only: {"type":"function","title":str,"expr":a python-style expression in x '
    'using only + - * / ** sin cos exp log sqrt abs pi, "domain":[xmin,xmax] of the visible x axis,"xlabel":str,"ylabel":str,"ocr_clarity":0-1}. '
    "If you cannot read the equation, give the best expression that passes through points you can read. Never guess unreadable values.")
CIRCUIT_EXTRACT_PROMPT = ('Read this circuit and reply with JSON only. Label every junction (wire meeting point) n0, n1, n2, ... with n0 at the '
    'bottom-left. List each part with the two junctions it connects: {"type":"circuit","components":[{"id":"V1","kind":"battery","value":"9 V",'
    '"nodes":[positive_junction,negative_junction]},{"id":"R1","kind":"resistor","value":"100 ohm","nodes":["n0","n1"]}],"ocr_clarity":0-1}. '
    "Parallel resistors share the same two junctions. Never guess unreadable values.")