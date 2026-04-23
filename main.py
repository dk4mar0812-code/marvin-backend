"""
Marvin Voice Command Backend
FastAPI server that accepts audio from ESP32, runs Edge Impulse model, returns classification.
"""

import asyncio
import json
import os
import socket
import struct
import subprocess
import tempfile
import threading
import time
import wave
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# ─── CONFIG ──────────────────────────────────────
_default_model = Path(__file__).parent / "model.eim"
MODEL_PATH = Path(os.environ.get("MODEL_PATH", str(_default_model)))
SOCKET_PATH = "/tmp/marvin_runner.sock"
SAMPLE_RATE = 16000          # Hz  – must match model
WINDOW_SAMPLES = 16000       # 1 second window (model input_features_count)
CONFIDENCE_THRESHOLD = float(os.environ.get("CONFIDENCE_THRESHOLD", "0.6"))

LABELS = ["Clock", "Forecast", "Greet", "Hello", "Noise", "Off", "Stop", "Unknown", "Weather"]

# ─── EIM RUNNER ──────────────────────────────────
class EIMRunner:
    """Manages the Edge Impulse .eim subprocess and communicates via UNIX socket."""

    def __init__(self, model_path: Path, socket_path: str):
        self.model_path = model_path
        self.socket_path = socket_path
        self.process: subprocess.Popen | None = None
        self.lock = threading.Lock()
        self._started = False

    def start(self):
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")

        # Ensure executable
        self.model_path.chmod(0o755)

        # Remove stale socket
        if os.path.exists(self.socket_path):
            os.remove(self.socket_path)

        print(f"[EIM] Starting model: {self.model_path}")
        self.process = subprocess.Popen(
            [str(self.model_path), self.socket_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )

        # Wait for socket to appear (up to 10 s)
        for _ in range(100):
            if os.path.exists(self.socket_path):
                break
            time.sleep(0.1)
        else:
            raise RuntimeError("EIM model did not create socket in time")

        print("[EIM] Model ready on socket:", self.socket_path)
        self._started = True

    def stop(self):
        if self.process:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self._started = False

    def classify(self, audio_samples: np.ndarray) -> dict:
        """Send 16000 float32 samples → get classification dict.
        
        EIM socket protocol:
          1. Client sends {"id":1, "hello":1}
          2. Server replies with model info
          3. Client sends {"id":2, "classify": [...16000 floats...]}
          4. Server replies with classification result
        """
        if not self._started:
            raise RuntimeError("EIM runner not started")

        # Pad / trim to exactly WINDOW_SAMPLES
        samples = audio_samples.astype(np.float32)
        if len(samples) > WINDOW_SAMPLES:
            samples = samples[:WINDOW_SAMPLES]
        elif len(samples) < WINDOW_SAMPLES:
            samples = np.pad(samples, (0, WINDOW_SAMPLES - len(samples)))

        features = samples.tolist()

        with self.lock:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.connect(self.socket_path)
            sock.settimeout(15)

            try:
                # Step 1: handshake
                sock.sendall(json.dumps({"id": 1, "hello": 1}).encode() + b"\n")
                hello = _recv_json(sock)
                if not hello.get("success"):
                    raise RuntimeError(f"EIM hello failed: {hello}")

                # Step 2: classify
                sock.sendall(json.dumps({"id": 2, "classify": features}).encode() + b"\n")
                result = _recv_json(sock)
                return result
            finally:
                sock.close()


def _recv_json(sock: socket.socket) -> dict:
    """Read a newline-terminated JSON message from socket."""
    buf = b""
    while b"\n" not in buf:
        chunk = sock.recv(4096)
        if not chunk:
            break
        buf += chunk
    return json.loads(buf.split(b"\n")[0])


# ─── APP LIFECYCLE ────────────────────────────────
runner = EIMRunner(MODEL_PATH, SOCKET_PATH)

@asynccontextmanager
async def lifespan(app: FastAPI):
    runner.start()
    yield
    runner.stop()

app = FastAPI(
    title="Marvin Voice Command API",
    description="Edge Impulse voice model inference for ESP32 Marvin device",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── HELPERS ─────────────────────────────────────
def wav_bytes_to_samples(wav_bytes: bytes) -> np.ndarray:
    """Decode WAV bytes → float32 numpy array normalised to [-1, 1]."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        f.write(wav_bytes)
        tmp_path = f.name
    try:
        with wave.open(tmp_path, "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)

        if sampwidth == 2:
            dtype = np.int16
            max_val = 32768.0
        elif sampwidth == 4:
            dtype = np.int32
            max_val = 2147483648.0
        else:
            raise ValueError(f"Unsupported sample width: {sampwidth}")

        samples = np.frombuffer(raw, dtype=dtype).astype(np.float32) / max_val

        # Mix down to mono
        if n_channels > 1:
            samples = samples.reshape(-1, n_channels).mean(axis=1)

        return samples
    finally:
        os.unlink(tmp_path)


def raw_pcm_to_samples(data: bytes, bits: int = 16) -> np.ndarray:
    """Decode raw PCM bytes (signed int16 or int32) → float32 [-1,1]."""
    if bits == 16:
        samples = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
    elif bits == 32:
        samples = np.frombuffer(data, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported bit depth: {bits}")
    return samples


def build_response(eim_result: dict, audio_duration_s: float) -> dict:
    """Parse EIM result into a clean API response."""
    classification = eim_result.get("result", {}).get("classification", {})

    if not classification:
        raise HTTPException(500, "Empty classification from model")

    # Find best label
    best_label = max(classification, key=classification.get)
    best_score = classification[best_label]

    # Filter noise/unknown at low confidence
    is_valid = (
        best_label not in ("Noise", "Unknown")
        and best_score >= CONFIDENCE_THRESHOLD
    )

    return {
        "command": best_label if is_valid else None,
        "confidence": round(best_score, 4),
        "all_scores": {k: round(v, 4) for k, v in classification.items()},
        "valid": is_valid,
        "audio_duration_s": round(audio_duration_s, 3),
        "threshold": CONFIDENCE_THRESHOLD,
    }


# ─── ROUTES ──────────────────────────────────────
@app.get("/")
def root():
    return {
        "service": "Marvin Voice Command API",
        "status": "running",
        "model": str(MODEL_PATH),
        "labels": LABELS,
        "sample_rate": SAMPLE_RATE,
        "endpoints": ["/classify/wav", "/classify/raw", "/health"],
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": runner._started}


@app.post("/classify/wav")
async def classify_wav(file: UploadFile = File(...)):
    """
    Accept a WAV file and return voice command classification.
    
    ESP32 should record 1 second of 16kHz mono PCM and send as WAV.
    Returns JSON with detected command and confidence scores.
    """
    contents = await file.read()
    if len(contents) < 44:  # WAV header minimum
        raise HTTPException(400, "File too small to be a valid WAV")

    try:
        samples = wav_bytes_to_samples(contents)
    except Exception as e:
        raise HTTPException(400, f"Failed to decode WAV: {e}")

    audio_duration_s = len(samples) / SAMPLE_RATE

    try:
        result = runner.classify(samples)
    except Exception as e:
        raise HTTPException(500, f"Inference failed: {e}")

    return JSONResponse(build_response(result, audio_duration_s))


@app.post("/classify/raw")
async def classify_raw(
    file: UploadFile = File(...),
    bits: int = 16,
):
    """
    Accept raw PCM audio bytes (no WAV header) and return classification.
    
    Query params:
      bits: 16 or 32 (default 16)
    
    ESP32 sends raw int16 samples at 16kHz, 1 second = 32000 bytes.
    This is the PREFERRED endpoint for ESP32 (simpler, less memory).
    """
    contents = await file.read()
    if len(contents) < 100:
        raise HTTPException(400, "Audio data too short")

    try:
        samples = raw_pcm_to_samples(contents, bits=bits)
    except Exception as e:
        raise HTTPException(400, f"Failed to decode PCM: {e}")

    audio_duration_s = len(samples) / SAMPLE_RATE

    try:
        result = runner.classify(samples)
    except Exception as e:
        raise HTTPException(500, f"Inference failed: {e}")

    return JSONResponse(build_response(result, audio_duration_s))
