"""Sentiment service for general YouTube comments (trained model + trained Hinglish detector).

Run with run_service.bat. Works with a two-class model (Negative/Positive, e.g. model_yt) or a
three-class model (Negative/Neutral/Positive, e.g. model_yt3): the class names are read from the model's config.json.

  GET  /health                         -> {"ok": true, ...}
  POST /predict  {"texts": [...]}      -> per-text label + probabilities
  POST /predict_batch {"texts": [...]} -> {"results":[{"label","confidence","prob_positive", ...}]}
  POST /analyze  {"comments": [...]}   -> overall counts
Skipped comments have label Skipped, confidence 0.0, and a reason. Neutral and low-confidence
comments are excluded from directional aggregate counts.
Requests need the header  X-API-Key: <SENTIMENT_API_KEY>  (SENTIMENT_API_KEY).

Uses INT8 stored weights and NumPy FP32 computation, no PyTorch runtime.
"""
import argparse, hmac, json, os, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ["OPENBLAS_NUM_THREADS"] = os.getenv("MODEL_THREADS", "1")
os.environ["OMP_NUM_THREADS"] = os.getenv("MODEL_THREADS", "1")
from lite_runtime import BertLite

from hinglish_detector import available as hinglish_available, flags as hinglish_flags, threshold as hinglish_threshold
from preprocess import clean_text, non_latin_ratio

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "model"))
ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8200)), help="Render sets PORT automatically")
ap.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"), help="use 0.0.0.0 on Render")
ap.add_argument("--max_len", type=int, default=128, help="must match training (--max_len)")
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--threshold", type=float, default=None, help="two-class models only: Positive if prob_positive >= this (default: the value saved in <model>/threshold.json, else 0.5)")
args = ap.parse_args()
if args.threshold is None:
    try:
        args.threshold = float(json.load(open(os.path.join(args.model, "threshold.json")))["positive_threshold"])
    except Exception:
        args.threshold = 0.5

KEY = os.environ.get("SENTIMENT_API_KEY", "")
if os.getenv("REQUIRE_SENTIMENT_API_KEY") == "1" and len(KEY.strip()) < 32:
    raise SystemExit("Set SENTIMENT_API_KEY to a private random secret (at least 32 characters).")
MAX_ITEMS, MAX_BODY = 500, 2_000_000
dev = "cpu"
model = BertLite(args.model)
QUANTIZED = True  # INT8 stored weights; FP32 matrix operations
lock = threading.Lock()
request_lock = threading.Lock()
LABELS = model.labels
POS_I, NEG_I = LABELS.index("Positive"), LABELS.index("Negative")
NEU_I = LABELS.index("Neutral") if "Neutral" in LABELS else None
THREE = NEU_I is not None
SKIP_LABEL = "Skipped"
MIN_CONFIDENCE = float(os.getenv("MIN_SENTIMENT_CONFIDENCE", "0.75"))

print(f"hinglish_detector={'on threshold=' + str(hinglish_threshold()) if hinglish_available() else 'OFF (hinglish_model.joblib not found)'}", flush=True)
print(f"model={args.model} classes={LABELS} device={dev} int8={QUANTIZED} "
      f"{'decision=most likely class' if THREE else f'threshold={args.threshold}'} key_required={bool(KEY)}", flush=True)


def probs(cleaned):
    out = [None] * len(cleaned)
    reasons = [None] * len(cleaned)
    idx = []
    for i, t in enumerate(cleaned):
        if not any(c.isalpha() for c in t) or len(t) < 3:
            reasons[i] = "too_short"
        elif non_latin_ratio(t) > 0.3:
            reasons[i] = "non_english"
        else:
            idx.append(i)
    if not hinglish_available():
        raise RuntimeError("Hinglish model missing; refusing unfiltered predictions")
    if idx:
        hf = hinglish_flags([cleaned[i] for i in idx])
        for i, flag in zip(idx, hf):
            if flag: reasons[i] = "hinglish"
        idx = [i for i in idx if reasons[i] is None]
    # Tokenize once, sort by actual token length to reduce padding, and restore order.
    encoded = {i: model.tokenizer.encode(cleaned[i], args.max_len) for i in idx}
    idx.sort(key=lambda i: len(encoded[i]))
    for s in range(0, len(idx), args.batch):
        chunk = idx[s:s + args.batch]
        with lock:
            p = model.probabilities_ids([encoded[i] for i in chunk]).tolist()
        for i, v in zip(chunk, p):
            out[i] = v
    return out, reasons


def label(v):
    if v is None:
        return None
    if THREE:
        return LABELS[max(range(len(v)), key=v.__getitem__)]
    return "Positive" if v[POS_I] >= args.threshold else "Negative"


def confidence(v):
    return max(v) if THREE else max(v[POS_I], 1 - v[POS_I])


def extra(v):
    """Probabilities to send along with the label."""
    d = {"prob_positive": None if v is None else round(v[POS_I], 4)}
    if THREE:
        d["prob_neutral"] = None if v is None else round(v[NEU_I], 4)
        d["prob_negative"] = None if v is None else round(v[NEG_I], 4)
    return d


def predict(texts):
    return predict_batch(texts)


def predict_batch(texts):
    cleaned = [clean_text(t) for t in texts]
    vectors, reasons = probs(cleaned)
    out = []
    for v, reason, text in zip(vectors, reasons, cleaned):
        if v is None:
            out.append({"label": "Skipped", "confidence": 0.0, "reason": reason, "cleaned_text": text, **extra(None)})
        else:
            lab = label(v)
            conf = v[LABELS.index(lab)]
            reason = "neutral" if lab == "Neutral" else "uncertain" if conf < MIN_CONFIDENCE else None
            out.append({"label": lab, "confidence": round(conf, 4), "reason": reason, "cleaned_text": text, **extra(v)})
    return out


def pct(pos, neg):
    return round(100 * pos / (pos + neg), 1) if pos + neg else None


def analyze(comments):
    from collections import Counter
    rows = predict_batch(comments)
    removed = Counter(r["reason"] for r in rows if r["reason"])
    pos = sum(r["label"] == "Positive" and not r["reason"] for r in rows)
    neg = sum(r["label"] == "Negative" and not r["reason"] for r in rows)
    return {"overall": {"received": len(rows), "positive": pos, "negative": neg, "scored": pos + neg,
                        "removed": len(rows)-pos-neg, "removed_by_reason": dict(removed), "positive_pct": pct(pos, neg)}}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def authed(self):
        return not KEY or hmac.compare_digest(self.headers.get("X-API-Key", ""), KEY)

    def do_GET(self):
        if self.path == "/health":
            return self.send(200, {"ok": True, "model": args.model, "classes": LABELS, "device": dev,
                                   "int8": QUANTIZED, "runtime": "numpy-int8-weights-fp32-compute", "pipeline_version": 2, "hinglish_detector": hinglish_available(), "min_confidence": MIN_CONFIDENCE, "threshold": None if THREE else args.threshold})
        self.send(404, {"error": "Not found"})

    def do_POST(self):
        if not self.authed():
            return self.send(401, {"error": "Bad or missing X-API-Key"})
        try:
            n = int(self.headers.get("Content-Length", 0))
            if n < 0 or n > MAX_BODY:
                return self.send(413, {"error": "Body too large"})
            data = json.loads(self.rfile.read(n) or b"{}")
            field = "texts" if self.path in ("/predict", "/predict_batch") else "comments" if self.path == "/analyze" else None
            if field is None:
                return self.send(404, {"error": "Not found"})
            items = data.get(field)
            if not isinstance(items, list) or len(items) > MAX_ITEMS or not all(isinstance(x, str) for x in items):
                return self.send(400, {"error": f"'{field}' must be a list of up to {MAX_ITEMS} strings"})
            if not request_lock.acquire(timeout=30):
                return self.send(503, {"error": "Model busy; retry shortly"})
            started = time.monotonic()
            try:
                if self.path == "/predict_batch":
                    self.send(200, {"results": predict_batch(items)})
                else:
                    self.send(200, {"results": predict(items)} if field == "texts" else analyze(items))
            finally:
                print(f"inference route={self.path} items={len(items)} seconds={time.monotonic()-started:.2f}", flush=True)
                request_lock.release()
        except Exception as e:                      # never crash the server on a bad request
            print("error:", repr(e), flush=True)
            self.send(500, {"error": "Internal error"})


class BoundedServer(ThreadingHTTPServer):
    daemon_threads = True
    slots = threading.BoundedSemaphore(6)
    def get_request(self):
        sock, addr = super().get_request(); sock.settimeout(20); return sock, addr
    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            try: request.sendall(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            finally: self.shutdown_request(request)
            return
        try: super().process_request(request, client_address)
        except BaseException: self.slots.release(); raise
    def process_request_thread(self, request, client_address):
        try: super().process_request_thread(request, client_address)
        finally: self.slots.release()

if __name__ == "__main__":
    print(f"Sentiment service on http://{args.host}:{args.port}", flush=True)
    BoundedServer((args.host, args.port), H).serve_forever()
