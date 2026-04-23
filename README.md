# Marvin Voice Command Backend

FastAPI backend that runs your Edge Impulse `.eim` model and exposes a REST API for the ESP32 Marvin device.

## Model Info
- **Project**: Marvin Commands
- **Labels**: Clock, Forecast, Greet, Hello, Noise, Off, Stop, Unknown, Weather
- **Input**: 1 second of 16kHz mono audio (16000 samples)
- **Engine**: TensorFlow Lite (continuous mode)

---

## Project Structure

```
marvin-backend/
├── main.py            ← FastAPI app + EIM runner
├── requirements.txt
├── Dockerfile         ← For Docker-based Render deploy
├── render.yaml        ← Render config (if using native Python runtime)
├── model.eim          ← Your trained model (YOU MUST ADD THIS)
└── README.md
```

---

## Local Setup & Testing

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Put your model in the folder
```bash
cp /path/to/marvin-commands-linux-x86_64-v6-impulse-_1.eim ./model.eim
chmod +x model.eim
```

### 3. Run the server
```bash
uvicorn main:app --reload --port 8000
```

### 4. Test with curl
```bash
# Health check
curl http://localhost:8000/health

# Test with a WAV file (record 1 second with arecord or Audacity)
curl -X POST http://localhost:8000/classify/wav \
     -F "file=@test_audio.wav"

# Test with raw PCM (int16, 16kHz, mono)
curl -X POST http://localhost:8000/classify/raw \
     -F "file=@test_audio.raw"
```

### 5. Example response
```json
{
  "command": "Hello",
  "confidence": 0.9123,
  "all_scores": {
    "Clock": 0.001,
    "Forecast": 0.002,
    "Greet": 0.012,
    "Hello": 0.912,
    "Noise": 0.030,
    "Off": 0.001,
    "Stop": 0.015,
    "Unknown": 0.020,
    "Weather": 0.007
  },
  "valid": true,
  "audio_duration_s": 1.0,
  "threshold": 0.6
}
```
If `valid` is `false`, `command` will be `null` (noise or low confidence).

---

## Deploying to Render

### Method A – Docker (Recommended)

1. Create a GitHub repo and push this folder:
   ```bash
   git init
   git add .
   git commit -m "init marvin backend"
   git remote add origin https://github.com/YOUR_USER/marvin-backend.git
   git push -u origin main
   ```

2. Go to [render.com](https://render.com) → **New** → **Web Service**

3. Connect your GitHub repo

4. Set these options:
   | Field | Value |
   |---|---|
   | Runtime | **Docker** |
   | Branch | main |
   | Instance Type | Starter (free) |

5. Click **Create Web Service**

6. Wait ~3 minutes for build. You'll get a URL like:
   ```
   https://marvin-voice-api.onrender.com
   ```

### Method B – Native Python (no Docker)

Use `render.yaml` already included. Same steps but choose **Python** runtime.  
⚠️ The `.eim` binary requires Linux x86_64 — Render's Python runtime IS Linux x86_64 so this works.

---

## Environment Variables (optional)

| Variable | Default | Description |
|---|---|---|
| `MODEL_PATH` | `./model.eim` | Path to the .eim file |
| `CONFIDENCE_THRESHOLD` | `0.6` | Min confidence to return a valid command |

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/` | API info |
| GET | `/health` | Health check |
| POST | `/classify/wav` | Send WAV file, get command |
| POST | `/classify/raw` | Send raw PCM bytes, get command |

### `/classify/raw` (preferred for ESP32)
- **Content-Type**: `multipart/form-data`
- **Field name**: `file`
- **Format**: Raw signed int16 PCM, 16kHz, mono
- **Size**: 32000 bytes = 1 second
- **Optional query param**: `?bits=16` (default) or `?bits=32`

---

## ESP32 Integration

The ESP32 should:
1. Record 1 second of audio at 16kHz when touch is detected
2. POST the raw PCM bytes to `/classify/raw`
3. Parse the JSON response and display `command` on the OLED
4. Play OK/Bye sound based on the command

See the ESP32 code changes section for the full updated sketch.

---

## Troubleshooting

**Model not starting**: Make sure `model.eim` has execute permission (`chmod +x model.eim`)

**`valid: false` always**: Lower `CONFIDENCE_THRESHOLD` env var to `0.4`

**Slow response on Render free tier**: Free tier spins down after inactivity. First request may take 30–50 seconds. Use the paid Starter plan ($7/mo) for always-on.

**ESP32 can't reach backend**: Make sure your ESP32 is on WiFi and the Render URL is correct. Test with a phone browser first.
