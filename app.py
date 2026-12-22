"""DrishtiSaarthi backend: figure -> scene graph -> checks -> teacher review."""
import base64, json, os, re
import httpx, sympy as sp
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="DrishtiSaarthi")
REVIEWS: list = []  # in-memory teacher queue (swap for a DB in production)
MODEL = os.getenv("VISION_MODEL", "claude-sonnet-5-5")
PROMPT = ("Convert this STEM figure to JSON only. Function graph: {\"type\":\"function\",\"title\":str,"
          "\"expr\":python-style expr in x,\"xlabel\":str,\"ylabel\":str,\"domain\":[min,max],"
          "\"points\":[[x,y],...]}. Circuit: {\"type\":\"circuit\",\"title\":str,\"components\":"
          "[{\"id\":\"R1\",\"kind\":\"resistor\",\"value\":\"10 ohm\"}],\"path\":[ids in series order]}. "
          "Add \"ocr_clarity\": 0-1 for how legible the figure was. Never guess unreadable values.")

@app.get("/api/health")
def health():
    return {"ok": True, "live_model": bool(os.getenv("ANTHROPIC_API_KEY"))}

@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)):
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        return {"error": "no_api_key", "message": "Live mode needs ANTHROPIC_API_KEY. Demo figures still work."}
    img = base64.b64encode(await file.read()).decode()
    body = {"model": MODEL, "max_tokens": 1200, "messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": file.content_type or "image/png", "data": img}},
        {"type": "text", "text": PROMPT}]}]}
    async with httpx.AsyncClient(timeout=60) as c:
        r = await c.post("https://api.anthropic.com/v1/messages", json=body,
                         headers={"x-api-key": key, "anthropic-version": "2023-06-01"})
    if r.status_code != 200:
        return {"error": "model_error", "message": r.text[:200]}
    text = r.json()["content"][0]["text"]
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0)) if m else {"error": "unparseable", "message": "Could not read the figure."}

@app.post("/api/verify")
def verify(g: dict):
    """Consistency check: does the extracted expression reproduce the extracted points?"""
    clarity = float(g.get("ocr_clarity", 0.9))
    if g.get("type") != "function":
        ok = bool(g.get("components")) and bool(g.get("path"))
        return {"confidence": round(clarity * (0.85 if ok else 0.4), 2), "note": "Structure present" if ok else "Missing path"}
    try:
        x = sp.symbols("x")
        f = sp.lambdify(x, sp.sympify(g["expr"].replace("^", "**")), "math")
        errs = [abs(f(px) - py) / max(1.0, abs(py)) for px, py in g["points"]]
        worst = max(errs)
    except Exception as e:
        return {"confidence": 0.2, "note": f"Expression could not be checked: {e}"}
    fit = max(0.0, 1 - worst * 5)
    return {"confidence": round(clarity * fit, 2), "worst_error": round(worst, 4),
            "note": "Curve matches extracted points" if fit > 0.8 else "Curve and points disagree"}

@app.post("/api/review")
def add_review(item: dict):
    REVIEWS.append(item); return {"queued": len(REVIEWS)}

@app.get("/api/review")
def list_reviews():
    return REVIEWS

@app.get("/")
def home():
    return FileResponse("static/index.html")

app.mount("/static", StaticFiles(directory="static"), name="static")
