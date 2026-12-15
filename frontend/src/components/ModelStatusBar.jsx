import { AlertTriangle, CheckCircle2, RefreshCw } from "lucide-react";

const MODEL_LABELS = {
  tfidf: "Text TF-IDF",
  bert: "Text BERT",
  image_ai_pytorch: "Image AI-Gen (PyTorch)",
  image_manipulation_pytorch: "Image Manipulation (PyTorch)"
};

export default function ModelStatusBar({ health, loading, error, onRefresh }) {
  const models = health?.models || {};

  return (
    <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Live Model Readiness
          </h2>
          {error ? (
            <p className="mt-1 text-sm text-rose-400">{error}</p>
          ) : (
            <p className="mt-0.5 text-xs text-slate-400">
              Database:{" "}
              <span
                className={
                  health?.database === "ok"
                    ? "font-medium text-emerald-400"
                    : "font-medium text-amber-400"
                }
              >
                {health?.database === "ok" ? "Connected (SQLite)" : "Checking..."}
              </span>
            </p>
          )}
        </div>

        <button
          type="button"
          onClick={onRefresh}
          disabled={loading}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-slate-700 disabled:opacity-50"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
          Refresh Status
        </button>
      </div>

      <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-4">
        {Object.entries(MODEL_LABELS).map(([key, label]) => {
          const info = models[key];
          const available = Boolean(info?.available);

          return (
            <div
              key={key}
              className={`flex items-center justify-between rounded-lg border px-3 py-2 text-xs ${
                available
                  ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-200"
                  : "border-amber-500/30 bg-amber-500/10 text-amber-200"
              }`}
              title={info?.reason || "Status unknown"}
            >
              <span className="font-medium">{label}</span>
              <span className="inline-flex items-center gap-1 font-mono text-[11px]">
                {available ? (
                  <>
                    <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                    Ready
                  </>
                ) : (
                  <>
                    <AlertTriangle className="h-3.5 w-3.5 text-amber-400" />
                    Unavailable
                  </>
                )}
              </span>
            </div>
          );
        })}
      </div>
    </section>
  );
}
