# PMC Image Classification API

## Overview

A Node.js / Express REST API that accepts an **image URL**, downloads the image, runs it through a Teachable Machine TensorFlow model, and returns a ranked classification result.

**Categories:** `Disaster` · `Drainage` · `MSEDCL` · `Garbage` · `Roads` · `StreetLights` · `Water Supply`

---

## Base URL

```
http://localhost:3000
```

---

## Endpoints

### 1. `POST /predict`

Classify an image from a public URL.

#### Request

| Field      | Location | Type   | Required | Description                        |
|------------|----------|--------|----------|------------------------------------|
| `imageUrl` | Body     | string | ✅ Yes   | Publicly accessible URL of the image |

**Content-Type:** `application/json`

#### Example Request

```bash
curl -X POST http://localhost:3000/predict \
  -H "Content-Type: application/json" \
  -d '{"imageUrl": "https://example.com/road_pothole.jpg"}'
```

#### Example Response

```json
{
  "topPrediction": {
    "label": "Roads",
    "confidence": 94.37
  },
  "allPredictions": [
    { "label": "Roads",        "confidence": 94.37 },
    { "label": "Garbage",      "confidence":  2.11 },
    { "label": "Drainage",     "confidence":  1.43 },
    { "label": "Disaster",     "confidence":  0.91 },
    { "label": "MSEDCL",       "confidence":  0.72 },
    { "label": "StreetLights", "confidence":  0.31 },
    { "label": "Water Supply", "confidence":  0.15 }
  ]
}
```

#### Response Fields

| Field                        | Type    | Description                                      |
|------------------------------|---------|--------------------------------------------------|
| `topPrediction.label`        | string  | The most confident class                         |
| `topPrediction.confidence`   | number  | Confidence percentage (0–100, 2 decimal places)  |
| `allPredictions`             | array   | All classes sorted by confidence, highest first  |

#### Error Responses

| Status | Meaning                                         |
|--------|-------------------------------------------------|
| `400`  | `imageUrl` is missing, invalid, or unreachable  |
| `503`  | Model is still loading — retry in a moment      |
| `500`  | Internal inference error                        |

---

### 2. `GET /health`

Check if the server and model are ready.

#### Example Request

```bash
curl http://localhost:3000/health
```

#### Example Response

```json
{
  "status": "ok",
  "modelLoaded": true,
  "classes": ["Disaster","Drainage","MSEDCL","Garbage","Roads","StreetLights","Water Supply"]
}
```

---

## JavaScript / Fetch Example

```js
const response = await fetch("http://localhost:3000/predict", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ imageUrl: "https://example.com/image.jpg" })
});

const data = await response.json();
console.log("Top class:", data.topPrediction.label);
console.log("Confidence:", data.topPrediction.confidence + "%");
```

## Python / requests Example

```python
import requests

resp = requests.post(
    "http://localhost:3000/predict",
    json={"imageUrl": "https://example.com/image.jpg"}
)
data = resp.json()
print(data["topPrediction"])
```

---

## Running the Server

```bash
# Install dependencies (first time only)
npm install

# Start server
npm start

# Or with auto-reload during development
npm run dev
```

The server starts on **port 3000** by default.  
Set the `PORT` environment variable to override: `PORT=8080 npm start`

---

## Notes

- The image URL must be **publicly accessible** (no auth).
- Supports common formats: JPEG, PNG, GIF, BMP, TIFF.
- Images are resized to **224×224** internally before inference.
- CORS is open to **all origins** — no API keys required.
