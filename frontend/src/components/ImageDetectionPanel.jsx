import { AlertCircle, Eye, Image as ImageIcon, Loader2, UploadCloud } from "lucide-react";
import { useEffect, useState } from "react";
import { ApiError, detectImage } from "../api/client";

const ALLOWED_EXTS = new Set(["jpg", "jpeg", "png", "webp"]);

function PipelineResultCard({ title, subtitle, modelStatus, result, error, loading, onRun, hasFile }) {
  const [showHeatmap, setShowHeatmap] = useState(true);
  const available = Boolean(modelStatus?.available);
  const gradcam = result?.explanation?.gradcam_overlay_base64;
  const forensics = result?.explanation?.forensic_signals;

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
      <div className="flex items-start justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-white">{title}</h3>
          <p className="text-xs text-slate-400">{subtitle}</p>
        </div>
        <button
          type="button"
          onClick={onRun}
          disabled={!hasFile || loading}
          className="inline-flex items-center gap-1.5 rounded-lg bg-sky-600 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-sky-500 disabled:opacity-40"
        >
          {loading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : null}
          {loading ? "Running..." : "Analyze"}
        </button>
      </div>

      {!available && (
        <div className="flex items-start gap-2 rounded-lg border border-amber-500/30 bg-amber-500/10 p-2.5 text-xs text-amber-200">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
          <span>
            <strong>Detection Unavailable:</strong>{" "}
            {modelStatus?.reason || "Trained PyTorch model weights not found."}
          </span>
        </div>
      )}

      {error && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-2.5 text-xs text-rose-200">
          <span className="font-mono font-semibold">[{error.code}]</span> {error.message}
        </div>
      )}

      {result && (
        <div className="space-y-3 rounded-lg border border-slate-800 bg-slate-950/70 p-3">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-[11px] uppercase tracking-wider text-slate-400">Prediction</p>
              <p
                className={`text-lg font-bold ${
                  result.prediction === "REAL" || result.prediction === "AUTHENTIC"
                    ? "text-emerald-400"
                    : "text-rose-400"
                }`}
              >
                {result.prediction}
              </p>
            </div>
            <div className="text-right">
              <p className="text-[11px] uppercase tracking-wider text-slate-400">Confidence</p>
              <p className="font-mono text-lg font-bold text-white">
                {result.confidence.toFixed(2)}%
              </p>
            </div>
          </div>

          <p className="text-xs text-slate-300">{result.explanation?.summary}</p>

          {forensics && (
            <div className="grid grid-cols-3 gap-2 rounded-md border border-slate-800 bg-slate-900/70 p-2 text-[11px]">
              <div>
                <span className="text-slate-400">EXIF Present</span>
                <p className="font-mono text-slate-200">
                  {forensics.exif_metadata_present ? "Yes" : "No"}
                </p>
              </div>
              <div>
                <span className="text-slate-400">Software Tag</span>
                <p className="truncate font-mono text-slate-200">
                  {forensics.exif_software_tag || "None"}
                </p>
              </div>
              <div>
                <span className="text-slate-400">HF Residual</span>
                <p className="font-mono text-slate-200">
                  {forensics.high_frequency_residual_mean}
                </p>
              </div>
            </div>
          )}

          {gradcam && (
            <div className="space-y-2">
              <button
                type="button"
                onClick={() => setShowHeatmap((v) => !v)}
                className="inline-flex items-center gap-1.5 text-xs font-medium text-sky-400 hover:text-sky-300"
              >
                <Eye className="h-3.5 w-3.5" />
                {showHeatmap ? "Hide Grad-CAM Attribution" : "Show Grad-CAM Attribution"}
              </button>
              {showHeatmap && (
                <img
                  src={gradcam}
                  alt="Grad-CAM attribution overlay"
                  className="h-44 w-44 rounded-lg border border-slate-800 object-cover"
                />
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export default function ImageDetectionPanel({ models, onAnalyzed }) {
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [fileError, setFileError] = useState(null);

  const [aiState, setAiState] = useState({ loading: false, result: null, error: null });
  const [manipState, setManipState] = useState({ loading: false, result: null, error: null });

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  function handleFileSelect(selected) {
    setFileError(null);
    setAiState({ loading: false, result: null, error: null });
    setManipState({ loading: false, result: null, error: null });

    if (!selected) return;
    const ext = selected.name.split(".").pop()?.toLowerCase() || "";
    if (!ALLOWED_EXTS.has(ext)) {
      setFile(null);
      setPreviewUrl(null);
      setFileError("Unsupported file format. Please upload JPG, JPEG, PNG, or WEBP.");
      return;
    }

    setFile(selected);
    setPreviewUrl(URL.createObjectURL(selected));
  }

  async function runPipeline(pipeline) {
    if (!file) return;
    const setter = pipeline === "manipulated" ? setManipState : setAiState;
    setter({ loading: true, result: null, error: null });

    try {
      const data = await detectImage(pipeline, file);
      setter({ loading: false, result: data, error: null });
      onAnalyzed?.();
    } catch (err) {
      if (err instanceof ApiError) {
        setter({
          loading: false,
          result: null,
          error: { code: err.code, message: err.message }
        });
      } else {
        setter({
          loading: false,
          result: null,
          error: { code: "UNKNOWN_ERROR", message: "Unexpected error analyzing image." }
        });
      }
    }
  }

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 lg:col-span-5 space-y-4">
        <h2 className="flex items-center gap-2 text-base font-semibold text-white">
          <ImageIcon className="h-4 w-4 text-sky-400" />
          Image Forensics Upload
        </h2>

        <label className="flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-700 bg-slate-950/60 p-6 text-center transition hover:border-sky-500/60">
          <UploadCloud className="h-8 w-8 text-slate-400" />
          <span className="mt-2 text-sm font-medium text-slate-200">
            Click to upload or drop an image
          </span>
          <span className="mt-1 text-xs text-slate-500">
            Supported: JPG, JPEG, PNG, WEBP (max 10 MB)
          </span>
          <input
            type="file"
            accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp"
            className="hidden"
            onChange={(e) => handleFileSelect(e.target.files?.[0] || null)}
          />
        </label>

        {fileError && (
          <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-200">
            {fileError}
          </div>
        )}

        {previewUrl && file && (
          <div className="space-y-2 rounded-lg border border-slate-800 bg-slate-950/70 p-3">
            <img
              src={previewUrl}
              alt="Uploaded preview"
              className="max-h-64 w-full rounded-md object-contain"
            />
            <div className="flex justify-between text-xs text-slate-400">
              <span className="truncate font-mono">{file.name}</span>
              <span>{(file.size / 1024).toFixed(1)} KB</span>
            </div>
          </div>
        )}
      </div>

      <div className="space-y-4 lg:col-span-7">
        <PipelineResultCard
          title="1. AI-Generated Image Detection (CIFAKE Pipeline)"
          subtitle="Detects REAL vs AI_GENERATED synthesis artifacts."
          modelStatus={models?.image_ai_pytorch}
          result={aiState.result}
          error={aiState.error}
          loading={aiState.loading}
          hasFile={Boolean(file)}
          onRun={() => runPipeline("ai_generated")}
        />

        <PipelineResultCard
          title="2. Image Manipulation Detection (Separate Tampering Pipeline)"
          subtitle="Detects AUTHENTIC vs MANIPULATED splicing or tampering."
          modelStatus={models?.image_manipulation_pytorch}
          result={manipState.result}
          error={manipState.error}
          loading={manipState.loading}
          hasFile={Boolean(file)}
          onRun={() => runPipeline("manipulated")}
        />
      </div>
    </div>
  );
}
