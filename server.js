"use strict";

const express = require("express");
const cors = require("cors");
const axios = require("axios");
const tf = require("@tensorflow/tfjs");
const Jimp = require("jimp");
const path = require("path");
const fs = require("fs");

// Use the CPU backend (pure JS, no native build required)
require("@tensorflow/tfjs-backend-cpu");

const app = express();
const PORT = 4005;

// ── Allow ALL CORS origins ───────────────────────────────────────────────────
app.use(cors());

// ── Parse JSON bodies ────────────────────────────────────────────────────────
app.use(express.json());

// ── Model config ─────────────────────────────────────────────────────────────
const MODEL_DIR = path.join(__dirname, "model");
const METADATA_JSON = path.join(MODEL_DIR, "metadata.json");
const IMAGE_SIZE = 224; // Teachable Machine default

let model = null;
let labels = [];

// ── Load weights.bin as a custom IOHandler so we can read from the filesystem
function buildFileIOHandler(modelDir) {
  return {
    load: async function () {
      const modelJsonPath = path.join(modelDir, "model.json");
      const modelJson = JSON.parse(fs.readFileSync(modelJsonPath, "utf-8"));

      const weightSpecs = modelJson.weightsManifest.flatMap((g) => g.weights);
      const weightPaths = modelJson.weightsManifest.flatMap((g) =>
        g.paths.map((p) => path.join(modelDir, p))
      );

      const weightBuffers = weightPaths.map((p) => fs.readFileSync(p).buffer);

      return {
        modelTopology: modelJson.modelTopology,
        weightSpecs,
        weightData: weightBuffers[0],
        format: modelJson.format,
        generatedBy: modelJson.generatedBy,
        convertedBy: modelJson.convertedBy,
      };
    },
  };
}

// ── Load model + labels at startup ───────────────────────────────────────────
async function loadModel() {
  console.log("⏳ Loading TensorFlow model...");
  await tf.ready();
  model = await tf.loadLayersModel(buildFileIOHandler(MODEL_DIR));
  // Warm-up pass to JIT-compile the graph
  const dummy = tf.zeros([1, IMAGE_SIZE, IMAGE_SIZE, 3]);
  model.predict(dummy).dispose();
  dummy.dispose();

  const meta = JSON.parse(fs.readFileSync(METADATA_JSON, "utf-8"));
  labels = meta.labels;
  console.log(`✅ Model loaded. Classes: ${labels.join(", ")}`);
}

// ── Helper: download image bytes from URL ────────────────────────────────────
async function downloadImageBuffer(url) {
  const response = await axios.get(url, {
    responseType: "arraybuffer",
    timeout: 15000,
  });
  return Buffer.from(response.data);
}

// ── Helper: preprocess image → [1, 224, 224, 3] tensor, normalised 0–1 ───────
async function imageToTensor(buffer) {
  const image = await Jimp.read(buffer);
  image.resize(IMAGE_SIZE, IMAGE_SIZE);

  const pixelData = new Float32Array(IMAGE_SIZE * IMAGE_SIZE * 3);
  let idx = 0;
  image.scan(0, 0, IMAGE_SIZE, IMAGE_SIZE, function (x, y, offset) {
    pixelData[idx++] = this.bitmap.data[offset + 0] / 255;
    pixelData[idx++] = this.bitmap.data[offset + 1] / 255;
    pixelData[idx++] = this.bitmap.data[offset + 2] / 255;
  });

  return tf.tensor4d(pixelData, [1, IMAGE_SIZE, IMAGE_SIZE, 3]);
}

// ── POST /predict ─────────────────────────────────────────────────────────────
// Body: { "imageUrl": "https://..." }
app.post("/predict", async (req, res) => {
  if (!model) {
    return res
      .status(503)
      .json({ error: "Model not loaded yet. Try again in a moment." });
  }

  const { imageUrl } = req.body;
  if (!imageUrl || typeof imageUrl !== "string") {
    return res
      .status(400)
      .json({ error: "Missing or invalid 'imageUrl' in request body." });
  }

  let tensor;
  try {
    const buffer = await downloadImageBuffer(imageUrl);
    tensor = await imageToTensor(buffer);
  } catch (err) {
    return res
      .status(400)
      .json({ error: `Failed to fetch/process image: ${err.message}` });
  }

  let predictions;
  try {
    const output = model.predict(tensor);
    const probabilities = await output.data();
    tf.dispose([tensor, output]);

    predictions = labels.map((label, i) => ({
      label,
      confidence: parseFloat((probabilities[i] * 100).toFixed(2)),
    }));
    predictions.sort((a, b) => b.confidence - a.confidence);
  } catch (err) {
    tf.dispose(tensor);
    return res.status(500).json({ error: `Inference failed: ${err.message}` });
  }

  res.json({
    topPrediction: predictions[0],
    allPredictions: predictions,
  });
});

// ── GET /health ───────────────────────────────────────────────────────────────
app.get("/health", (req, res) => {
  res.json({
    status: "ok",
    modelLoaded: model !== null,
    classes: labels,
  });
});

// ── Serve static frontend (index.html) at "/" ─────────────────────────────────
app.use(express.static(__dirname));

// ── Start ─────────────────────────────────────────────────────────────────────
loadModel()
  .then(() => {
    app.listen(PORT, () => {
      console.log(`🚀 Server running at http://localhost:${PORT}`);
    });
  })
  .catch((err) => {
    console.error("❌ Failed to load model:", err);
    process.exit(1);
  });
