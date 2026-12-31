"""DrishtiSaarthi figure tutor API (add to your FastAPI app with two lines):
    from figure_api import router as figure_router
    app.include_router(figure_router)
Env vars: LLM_BASE_URL, LLM_API_KEY, VISION_MODEL  (any OpenAI-compatible provider, e.g. Gemini's)
Optional: APP_TOKEN (if set, requests need header X-App-Token), CHECKS=1 to use one extraction call instead of two.
Flow: photo -> model EXTRACTS a structure -> code validates + solves -> spoken answers. The model never does arithmetic."""
import base64, json, math, os, re, time
from collections import defaultdict, deque
import httpx, numpy as np
from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel
import drishti_engine as E

router = APIRouter()
LIMITS = {"analyze": (20, 3600), "ask": (200, 3600)}   # requests per IP per window
_hits = defaultdict(deque)

def guard(request: Request, kind: str):
    tok = os.environ.get("APP_TOKEN")
    if tok and request.headers.get("x-app-token") != tok:
        raise HTTPException(401, "access code needed")
    n, win = LIMITS[kind]; ip = request.client.host if request.client else "?"; q = _hits[(kind, ip)]; now = time.time()
    while q and now - q[0] > win: q.popleft()
    if len(q) >= n: raise HTTPException(429, "too many requests, please try again later")
    q.append(now)

def llm(content, temperature=0.0, max_tokens=2000, timeout=None):
    base = os.environ["LLM_BASE_URL"].strip().rstrip("/"); model = os.environ["VISION_MODEL"].strip()
    keys = [k.strip() for k in os.environ["LLM_API_KEY"].split(",") if k.strip()]   # several keys allowed, comma separated
    timeout = timeout or float(os.environ.get("LLM_TIMEOUT", "150")); effort = os.environ.get("REASONING_EFFORT", "").strip()
    body = {"model": model, "messages": [{"role": "user", "content": content}], "temperature": temperature, "max_tokens": max_tokens}
    if effort: body["reasoning_effort"] = effort      # optional, e.g. low; only set if your provider supports it
    for k in range(4):
        key = keys[k % len(keys)]
        r = httpx.post(base + "/chat/completions", headers={"Authorization": f"Bearer {key}"}, timeout=timeout, json=body)
        if r.status_code in (429, 500, 502, 503) and k < 3:
            time.sleep(2 ** k * 3); continue
        if r.status_code >= 400:
            print("LLM ERROR", r.status_code, r.text[:600], flush=True)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"] or ""

def first_json(text):
    text = re.sub(r"```(?:json)?", "", text or "")
    i = text.find("{")
    if i < 0: raise ValueError("no JSON")
    depth = 0
    for j in range(i, len(text)):
        depth += text[j] == "{"; depth -= text[j] == "}"
        if depth == 0: return json.loads(text[i:j + 1])
    raise ValueError("unterminated JSON")

EXTRACT_PROMPT = ("First decide whether this image is a FUNCTION GRAPH or a CIRCUIT diagram, then follow ONE of these instructions.\n"
                  "GRAPH: " + E.GRAPH_EXTRACT_PROMPT + "\nCIRCUIT: " + E.CIRCUIT_EXTRACT_PROMPT +
                  "\nIf it is neither, reply {\"type\":\"unknown\"}.")

def validate(st):
    """Return list of problems (empty = structurally valid and solvable)."""
    p = []
    try:
        if st.get("type") in ("function", "graph"):
            lo, hi = st["domain"]; assert float(lo) < float(hi)
            f = E._f(E.parse_expr(st["expr"])); xs = np.linspace(float(lo), float(hi), 400)
            ys = np.array(f(xs), dtype=float) * np.ones_like(xs)
            if np.mean(np.isfinite(ys)) < 0.9: p.append("expression is undefined over much of the domain")
        elif st.get("type") == "circuit":
            for c in st["components"]:
                assert len(c["nodes"]) == 2 and c["id"] and c["kind"]
            V, volt, cur, tot = E.circuit_solve(st)
            if not (math.isfinite(tot) and tot > 0): p.append("circuit does not carry current")
        else: p.append("not a graph or circuit")
    except Exception as e:
        p.append(f"could not read the structure ({type(e).__name__}: {e})")
    return p

def agreement(a, b):
    """Self-consistency of two independent readings: 1.0 same, lower if they disagree. Not a calibrated probability."""
    try:
        if a.get("type") != b.get("type"): return 0.3
        if a["type"] in ("function", "graph"):
            lo, hi = map(float, a["domain"]); xs = np.linspace(lo, hi, 60)
            ya = np.array(E._f(E.parse_expr(a["expr"]))(xs), float) * np.ones_like(xs); yb = np.array(E._f(E.parse_expr(b["expr"]))(xs), float) * np.ones_like(xs)
            d = np.sqrt(np.nanmean((ya - yb) ** 2)) / (np.nanmax(np.abs(ya)) + 1e-9)
        else:
            Va, _, _, Ia = E.circuit_solve(a); Vb, _, _, Ib = E.circuit_solve(b)
            d = max(abs(Va / Ia - Vb / Ib) / (Va / Ia), abs(Va - Vb) / Va)
        return 1.0 if d < 0.02 else 0.75 if d < 0.1 else 0.4
    except Exception:
        return 0.5

def fmt(v):
    if isinstance(v, bool): return str(v)
    s = f"{float(v):.4g}"
    return s

def describe(st):
    """Code-written description (no model text): returns (summary en, summary hi, samples, keypoints)."""
    if st["type"] in ("function", "graph"):
        expr = E.parse_expr(st["expr"]); f = E._f(expr); lo, hi = map(float, st["domain"])
        xs = np.linspace(lo, hi, 200); ys = np.array(f(xs), float) * np.ones_like(xs)
        samples = [[round(float(a), 5), round(float(b), 5)] for a, b in zip(xs, ys)]
        kp = []
        for i in range(1, len(xs) - 1):
            if ys[i] > ys[i - 1] and ys[i] >= ys[i + 1]: kp.append(dict(kind="max", x=float(xs[i]), y=float(ys[i])))
            if ys[i] < ys[i - 1] and ys[i] <= ys[i + 1]: kp.append(dict(kind="min", x=float(xs[i]), y=float(ys[i])))
        for r in E.graph_op(st, "x_intercepts", {})[0]: kp.append(dict(kind="x_axis", x=float(r), y=0.0))
        kp.append(dict(kind="y_axis", x=0.0, y=float(expr.subs(E.x, 0)))) if lo <= 0 <= hi else None
        kp.sort(key=lambda k: k["x"])
        en = f"Function graph, y = {st['expr']}, for x from {fmt(lo)} to {fmt(hi)}. Highest value {fmt(ys.max())}, lowest value {fmt(ys.min())}."
        hi_ = f"फ़ंक्शन ग्राफ़, y = {st['expr']}, x {fmt(lo)} से {fmt(hi)} तक। सबसे ऊँचा मान {fmt(ys.max())}, सबसे नीचा मान {fmt(ys.min())}।"
        return en, hi_, samples, kp
    V, volt, cur, tot = E.circuit_solve(st)
    parts = ", ".join(f"{c['id']} {c['value']}" for c in st["components"] if str(c["kind"]).lower() != "battery")
    try:
        te = topology_answer(st, "en").split(". ")[0].rstrip(".") + "."; th = topology_answer(st, "hi").split("।")[0] + "।"
    except Exception: te = th = ""
    en = f"Circuit with a {fmt(V)} volt battery and {parts}. {te} Total resistance {fmt(V / tot)} ohms, total current {fmt(tot)} amperes."
    hi_ = f"{fmt(V)} वोल्ट की बैटरी वाला सर्किट: {parts}। {th} कुल प्रतिरोध {fmt(V / tot)} ओम, कुल धारा {fmt(tot)} एम्पियर।"
    return en, hi_, [], []

@router.post("/api/figure/analyze")
def analyze(request: Request, file: UploadFile = File(...)):
    guard(request, "analyze")
    data = file.file.read()
    if len(data) > 5_000_000: raise HTTPException(413, "image too large (max 5 MB)")
    mime = file.content_type if (file.content_type or "").startswith("image/") else "image/png"
    content = [{"type": "text", "text": EXTRACT_PROMPT}, {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode(data).decode()}"}}]
    notes = []
    from concurrent.futures import ThreadPoolExecutor
    two = os.environ.get("CHECKS", "2") != "1"
    pool = ThreadPoolExecutor(2); f1 = pool.submit(llm, content, 0.0); f2 = pool.submit(llm, content, 0.5) if two else None
    try: s1 = first_json(f1.result())
    except Exception as e:
        print("ANALYZE ERROR", type(e).__name__, e, flush=True)
        return {"ok": False, "error": f"I could not read this figure ({type(e).__name__}). Try again, or use a clearer, straighter photo."}
    probs = validate(s1)
    if probs: return {"ok": False, "error": "I could not read this figure reliably.", "problems": probs, "structure": s1}
    factor = 0.8
    if two:
        try:
            s2 = first_json(f2.result()); factor = agreement(s1, s2) if not validate(s2) else 0.5
            if factor < 1: notes.append("A second reading of the figure did not fully agree with the first.")
        except Exception: factor, _ = 0.5, notes.append("A second reading could not be completed.")
    clarity = min(max(float(s1.get("ocr_clarity", 0.8) or 0.8), 0.0), 1.0)
    conf = round(clarity * factor, 2); level = "high" if conf >= 0.75 else "medium" if conf >= 0.5 else "low"
    en, hi_, samples, kp = describe(s1)
    return {"ok": True, "kind": "graph" if s1["type"] in ("function", "graph") else "circuit", "structure": s1, "confidence": conf,
            "level": level, "notes": notes, "summary": {"en": en, "hi": hi_}, "samples": samples, "keypoints": kp}

# ---------------- questions ----------------
def rule_route(kind, q):
    ql = q.lower()
    if kind == "graph":
        m = re.search(r"(?:at|when|for)\s+x\s*(?:=|is|equals)?\s*(-?\d+(?:\.\d+)?)", ql)
        if m: return {"op": "value_at", "args": {"x": float(m.group(1))}}
        if "slope" in ql or "gradient" in ql: return {"op": "slope"}
        if "y-axis" in ql or "y axis" in ql or "y-intercept" in ql: return {"op": "y_intercept"}
        if "x-axis" in ql or "x axis" in ql or "x-intercept" in ql or "root" in ql or "zero" in ql: return {"op": "x_intercepts"}
        if "upward" in ql: return {"op": "opens_upward"}
        if "period" in ql: return {"op": "period"}
        if re.search(r"(where|which x|x value|at what x).*(peak|highest|maximum|max|top)", ql) or "peak" in ql and "where" in ql: return {"op": "argmax"}
        if re.search(r"(where|which x|x value|at what x).*(lowest|minimum|min|bottom)", ql): return {"op": "argmin"}
        if "highest" in ql or "maximum" in ql or "peak" in ql: return {"op": "max_value"}
        if "lowest" in ql or "minimum" in ql: return {"op": "min_value"}
    else:
        m = re.search(r"\bR(?:esistor)?\s*(\d+)\b", q, re.I); cid = {"id": "R" + m.group(1)} if m else {}
        if "total resistance" in ql or "equivalent resistance" in ql: return {"op": "total_resistance"}
        if "total current" in ql or "current from the battery" in ql: return {"op": "total_current"}
        if cid and "current" in ql: return {"op": "current_through", "args": cid}
        if cid and "voltage" in ql: return {"op": "voltage_across", "args": cid}
        if cid and "power" in ql: return {"op": "power", "args": cid}
    return None

UNITS = {"en": {"ohm": "ohms", "A": "amperes", "V": "volts", "W": "watts", None: "", "x": "", "y": "", "y per x": ""},
         "hi": {"ohm": "ओम", "A": "एम्पियर", "V": "वोल्ट", "W": "वाट", None: "", "x": "", "y": "", "y per x": ""}}
SAY = {"en": {"value_at": "At that x, y is {v}.", "max_value": "The highest value is {v}.", "min_value": "The lowest value is {v}.",
              "argmax": "The highest point is at x equals {v}.", "argmin": "The lowest point is at x equals {v}.", "y_intercept": "The curve crosses the y-axis at {v}.",
              "x_intercepts": "The curve crosses the x-axis at x equals {v}.", "slope": "The slope is {v}.", "period": "The period is {v}.",
              "total_resistance": "The total resistance is {v} {u}.", "total_current": "The total current is {v} {u}.", "source_voltage": "The battery is {v} {u}.",
              "current_through": "The current is {v} {u}.", "voltage_across": "The voltage is {v} {u}.", "power": "The power is {v} {u}."},
       "hi": {"value_at": "उस x पर y का मान {v} है।", "max_value": "सबसे ऊँचा मान {v} है।", "min_value": "सबसे नीचा मान {v} है।",
              "argmax": "सबसे ऊँचा बिंदु x बराबर {v} पर है।", "argmin": "सबसे नीचा बिंदु x बराबर {v} पर है।", "y_intercept": "वक्र y-अक्ष को {v} पर काटता है।",
              "x_intercepts": "वक्र x-अक्ष को x बराबर {v} पर काटता है।", "slope": "ढलान {v} है।", "period": "आवर्तकाल {v} है।",
              "total_resistance": "कुल प्रतिरोध {v} {u} है।", "total_current": "कुल धारा {v} {u} है।", "source_voltage": "बैटरी {v} {u} की है।",
              "current_through": "धारा {v} {u} है।", "voltage_across": "वोल्टेज {v} {u} है।", "power": "शक्ति {v} {u} है।"}}
DECLINE = {"en": "I can't answer that from this figure. Please ask a teacher to check.", "hi": "मैं इस आकृति से इसका उत्तर नहीं दे सकता। कृपया शिक्षक से पूछें।"}

HELP_C = {"en": "You can ask: total resistance, total current, current through R1, voltage across R2, power in R1, or whether the parts are in series or parallel.",
          "hi": "आप पूछ सकते हैं: कुल प्रतिरोध, कुल धारा, R1 में धारा, R2 पर वोल्टेज, R1 में शक्ति, या भाग श्रेणी में हैं या समानांतर।"}
HELP = {"en": "You can ask: highest value, lowest value, y at x equals 2, where is the peak, x intercepts, y intercept, slope, or period.",
        "hi": "आप पूछ सकते हैं: सबसे ऊँचा मान, सबसे नीचा मान, x बराबर 2 पर y, सबसे ऊँचा बिंदु कहाँ है, x अक्ष, y अक्ष, ढलान, या आवर्तकाल।"}

def facts(st):
    """Values computed by code, given to the model so it explains rather than calculates."""
    en, _, _, kp = describe(st)
    out = {"summary": en}
    if st["type"] in ("function", "graph"):
        for op in ("max_value", "min_value", "x_intercepts", "y_intercept", "period", "opens_upward"):
            try: out[op] = E.solve(st, {"op": op})["value"]
            except Exception: pass
        out["key_points"] = [{"kind": k["kind"], "x": round(k["x"], 3), "y": round(k["y"], 3)} for k in kp]
        try: out["derivative"] = str(E.parse_expr(st["expr"]).diff(E.x))
        except Exception: pass
    else:
        V, volt, cur, tot = E.circuit_solve(st)
        out.update(battery_volts=V, total_current=tot, total_resistance=V / tot, voltage_by_part=volt, current_by_part=cur)
    return out

def numbers(text):
    return [abs(float(n)) for n in re.findall(r"\d+(?:\.\d+)?", text)]

def grounded(answer, source):
    """Every number in the answer must match one in the facts or question (0, 1, 2, 90, 180, 360 are allowed)."""
    known = numbers(source) + [0, 1, 2, 90, 180, 360, math.pi, 2 * math.pi]
    return all(any(abs(n - k) <= max(0.01, 0.005 * k) for k in known) for n in numbers(answer))

def ai_answer(st, q, lang):
    """Model-written explanation. None if it declines, fails, or uses a number we cannot trace."""
    try:
        source = json.dumps({"structure": st, "facts": facts(st)}, default=float)
        prompt = ("You are a patient STEM tutor for a blind student. Answer the question about this figure in "
                  + ("Hindi" if lang == "hi" else "simple English") +
                  ", in at most 3 short sentences, with no markdown. Explain the reason, using ideas from school maths or physics. "
                  "Take every number from the data below; do not calculate new numbers. "
                  "Never say 'as you can see' or refer to colours. If the question is unrelated to the figure or the data "
                  "is not enough, reply with only NONE.\nDATA: " + source + "\nQUESTION: " + q[:300])
        for _ in range(1):
            a = llm(prompt, 0.2, 2000, timeout=35).strip().replace("**", "^").replace("`", "")
            if not a or a.upper().startswith("NONE"): return None
            if grounded(a, source + " " + q): return a
    except Exception as e:
        print("EXPLAIN ERROR", type(e).__name__, e, flush=True)
    return None

CONCEPT = r"\b(why|explain|meaning|mean|means|happens?|if|difference|compare|describe|understand)\b|\bhow (?!much|many)|क्यों|कैसे|समझा|अगर|मतलब"


def topology_answer(st, lang):
    """Explain series/parallel and how total resistance was computed, from the netlist (no model)."""
    Rs = [c for c in st["components"] if str(c["kind"]).lower() != "battery"]
    if not Rs: return None
    V, volt, cur, tot = E.circuit_solve(st); R = V / tot
    pairs = {tuple(sorted(map(str, c["nodes"]))) for c in Rs}
    names = " and ".join(c["id"] for c in Rs); vals = [E.circuit_op(st, "power", {"id": c["id"]}) for c in Rs][:0]
    nums = [float(re.findall(r"[\d.]+", str(c["value"]))[0]) for c in Rs]
    if len(pairs) == 1 and len(Rs) > 1:
        kind = "parallel"; calc = "1/R = " + " + ".join(f"1/{fmt(n)}" for n in nums) + f", so R = {fmt(R)} ohms"
    else:
        deg = {}
        for c in Rs:
            for n in c["nodes"]: deg[str(n)] = deg.get(str(n), 0) + 1
        chain = len(Rs) > 1 and all(c["nodes"] and True for c in Rs) and sorted(deg.values()).count(1) >= 0
        shared = [n for n, d in deg.items() if d >= 3]
        if not shared and abs(sum(nums) - R) < 0.01 * R:
            kind = "series"; calc = " + ".join(fmt(n) for n in nums) + f" = {fmt(R)} ohms"
        else:
            kind = "mixed"; calc = f"the circuit equations were solved, giving {fmt(R)} ohms"
    if lang == "hi":
        w = {"series": "श्रेणी क्रम में", "parallel": "समानांतर क्रम में", "mixed": "श्रेणी और समानांतर के मिश्रण में"}[kind]
        return f"{names} {w} हैं। कुल प्रतिरोध: {calc}।"
    w = {"series": "in series, so the resistances add", "parallel": "in parallel, so the reciprocals add", "mixed": "in a mix of series and parallel"}[kind]
    return f"{names} are {w}. Total resistance: {calc}."

class Ask(BaseModel):
    structure: dict
    question: str
    lang: str = "en"

@router.post("/api/figure/ask")
def ask(request: Request, body: Ask):
    guard(request, "ask")
    lang = "hi" if body.lang == "hi" else "en"; st = body.structure
    kind = "graph" if st.get("type") in ("function", "graph") else "circuit"
    if validate(st): return {"ok": False, "declined": True, "answer": DECLINE[lang]}
    def explain_or_decline():
        a = ai_answer(st, body.question, lang)
        note = "AI की व्याख्या: " if lang == "hi" else "AI explanation: "
        return {"ok": True, "declined": a is None, "via": "ai", "answer": note + a if a else DECLINE[lang] + " " + (HELP_C if kind == "circuit" else HELP)[lang]}
    if kind == "circuit" and re.search(r"series|parallel|श्रेणी|समानांतर|calculat|(how|why|explain|कैसे|क्यों).*(resist|total|प्रतिरोध)|(resist|total|प्रतिरोध).*(why|how|क्यों|कैसे)", body.question, re.I):
        try:
            t = topology_answer(st, lang)
            if t: return {"ok": True, "declined": False, "via": "code", "answer": t}
        except Exception as e: print("TOPOLOGY ERROR", type(e).__name__, e, flush=True)
    if re.search(CONCEPT, body.question, re.I): return explain_or_decline()
    req = rule_route(kind, body.question); via = "rules"
    if req is None:
        try:
            req = first_json(llm(E.ROUTER_PROMPT.replace("{kind}", kind).replace("{question}", body.question[:300]), 0.0, 300)); via = "model"
        except Exception: req = {"op": "none"}
    if req.get("op") in (None, "none"): return explain_or_decline()
    try: r = E.solve(st, req)
    except Exception: return {"ok": True, "declined": True, "answer": DECLINE[lang] + " " + (HELP_C if kind == "circuit" else HELP)[lang], "via": via}
    v = r["value"]
    if isinstance(v, bool): text = ({"en": "Yes, it opens upward.", "hi": "हाँ, यह ऊपर की ओर खुलता है।"} if v else {"en": "No, it opens downward.", "hi": "नहीं, यह नीचे की ओर खुलता है।"})[lang]
    elif isinstance(v, list):
        text = SAY[lang]["x_intercepts"].format(v=", ".join(fmt(a) for a in v)) if v else ({"en": "The curve does not cross the x-axis here.", "hi": "वक्र यहाँ x-अक्ष को नहीं काटता।"})[lang]
    else: text = SAY[lang][r["op"]].format(v=fmt(v), u=UNITS[lang].get(r["unit"], ""))
    return {"ok": True, "declined": False, "answer": text.replace("  ", " ").strip(), "value": v, "unit": r["unit"], "op": r["op"], "via": via}

@router.get("/figure")
def page():
    return FileResponse(os.path.join(os.path.dirname(__file__), "static", "figure.html"))