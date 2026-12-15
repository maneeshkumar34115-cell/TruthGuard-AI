import { AlertCircle, CheckCircle2, FileText, Loader2, ShieldAlert } from "lucide-react";
import { useMemo, useState } from "react";
import { ApiError, detectText } from "../api/client";

function HighlightedText({ text, influentialWords }) {
  const parts = useMemo(() => {
    if (!text || !influentialWords?.length) return [{ text, match: null }];
    const map = new Map();
    for (const item of influentialWords) {
      map.set(item.word.toLowerCase(), item);
    }
    const tokens = text.split(/(\b[A-Za-z0-9]+\b)/g);
    return tokens.map((tok) => ({
      text: tok,
      match: map.get(tok.toLowerCase()) || null
    }));
  }, [text, influentialWords]);

  return (
    <p className="whitespace-pre-wrap rounded-lg border border-slate-800 bg-slate-950/70 p-3 text-sm leading-relaxed text-slate-200">
      {parts.map((part, idx) => {
        if (!part.match) return <span key={idx}>{part.text}</span>;
        const isFake = part.match.direction === "FAKE";
        return (
          <mark
            key={idx}
            title={`${part.match.direction} influence: ${part.match.weight}`}
            className={`rounded px-1 py-0.5 font-medium ${
              isFake
                ? "bg-rose-500/25 text-rose-200 ring-1 ring-rose-500/40"
                : "bg-emerald-500/25 text-emerald-200 ring-1 ring-emerald-500/40"
            }`}
          >
            {part.text}
          </mark>
        );
      })}
    </p>
  );
}

export default function TextDetectionPanel({ models, onAnalyzed }) {
  const [headline, setHeadline] = useState("");
  const [article, setArticle] = useState("");
  const [modelType, setModelType] = useState("tfidf");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);

  const selectedModelStatus = models?.[modelType];
  const isModelReady = Boolean(selectedModelStatus?.available);

  async function handleSubmit(e) {
    e.preventDefault();
    setError(null);
    setResult(null);

    const combinedLen = (headline.trim() + " " + article.trim()).trim().length;
    if (combinedLen < 20) {
      setError({
        code: "VALIDATION_ERROR",
        message: "Please enter at least 20 characters across the headline and article."
      });
      return;
    }

    setLoading(true);
    try {
      const data = await detectText({ headline, article, modelType });
      setResult(data);
      onAnalyzed?.();
    } catch (err) {
      if (err instanceof ApiError) {
        setError({ code: err.code, message: err.message });
      } else {
        setError({ code: "UNKNOWN_ERROR", message: "Unexpected error analyzing text." });
      }
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      <form
        onSubmit={handleSubmit}
        className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/70 p-5 lg:col-span-6"
      >
        <div className="flex items-center justify-between">
          <h2 className="flex items-center gap-2 text-base font-semibold text-white">
            <FileText className="h-4 w-4 text-sky-400" />
            Text Fake News Detection
          </h2>
          <select
            value={modelType}
            onChange={(e) => setModelType(e.target.value)}
            className="rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 focus:border-sky-500 focus:outline-none"
          >
            <option value="tfidf">TF-IDF + Logistic Regression</option>
            <option value="bert">BERT Transformer</option>
          </select>
        </div>

        {!isModelReady && (
          <div className="flex items-start gap-2.5 rounded-lg border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-amber-200">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
            <div>
              <p className="font-semibold">Detection Unavailable ({modelType.toUpperCase()})</p>
              <p className="mt-0.5 text-amber-200/80">
                {selectedModelStatus?.reason ||
                  "Trained model weights were not found. Train the model first; TruthGuard AI will not fabricate predictions."}
              </p>
            </div>
          </div>
        )}

        <div>
          <label className="mb-1.5 block text-xs font-medium text-slate-300">
            News Headline
          </label>
          <input
            type="text"
            value={headline}
            onChange={(e) => setHeadline(e.target.value)}
            maxLength={300}
            placeholder="e.g., Central bank announces updated quarterly policy guidance..."
            className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 placeholder-slate-500 focus:border-sky-500 focus:outline-none"
          />
        </div>

        <div>
          <label className="mb-1.5 block text-xs font-medium text-slate-300">
            Full News Article
          </label>
          <textarea
            rows={8}
            value={article}
            onChange={(e) => setArticle(e.target.value)}
            maxLength={20000}
            placeholder="Paste the complete news article text here..."
            className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 placeholder-slate-500 focus:border-sky-500 focus:outline-none"
          />
          <div className="mt-1 flex justify-between text-[11px] text-slate-500">
            <span>Minimum 20 characters combined</span>
            <span>{article.length} / 20000</span>
          </div>
        </div>

        <button
          type="submit"
          disabled={loading}
          className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-sky-600 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-sky-500 disabled:opacity-50"
        >
          {loading ? (
            <>
              <Loader2 className="h-4 w-4 animate-spin" />
              Analyzing Text...
            </>
          ) : (
            "Analyze News Text"
          )}
        </button>

        {error && (
          <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-200">
            <span className="font-mono font-semibold">[{error.code}]</span> {error.message}
          </div>
        )}
      </form>

      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 lg:col-span-6">
        <h3 className="text-sm font-semibold text-slate-200">Analysis Result &amp; Explainability</h3>

        {!result ? (
          <div className="mt-8 flex flex-col items-center justify-center rounded-lg border border-dashed border-slate-800 py-16 text-center text-xs text-slate-500">
            Submit a headline or article to view the REAL/FAKE verdict, confidence score, and
            influential words.
          </div>
        ) : (
          <div className="mt-4 space-y-5">
            <div className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-950/70 p-4">
              <div className="flex items-center gap-3">
                {result.prediction === "FAKE" ? (
                  <ShieldAlert className="h-8 w-8 text-rose-400" />
                ) : (
                  <CheckCircle2 className="h-8 w-8 text-emerald-400" />
                )}
                <div>
                  <p className="text-xs uppercase tracking-wider text-slate-400">Prediction</p>
                  <p
                    className={`text-2xl font-bold ${
                      result.prediction === "FAKE" ? "text-rose-400" : "text-emerald-400"
                    }`}
                  >
                    {result.prediction}
                  </p>
                </div>
              </div>
              <div className="text-right">
                <p className="text-xs uppercase tracking-wider text-slate-400">Confidence</p>
                <p className="font-mono text-2xl font-bold text-white">
                  {result.confidence.toFixed(2)}%
                </p>
              </div>
            </div>

            <div>
              <div className="mb-1 flex justify-between text-xs text-slate-400">
                <span>REAL: {result.probabilities?.REAL?.toFixed(2)}%</span>
                <span>FAKE: {result.probabilities?.FAKE?.toFixed(2)}%</span>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
                <div
                  className={`h-full transition-all ${
                    result.prediction === "FAKE" ? "bg-rose-500" : "bg-emerald-500"
                  }`}
                  style={{ width: `${Math.min(100, Math.max(0, result.confidence))}%` }}
                />
              </div>
              <p className="mt-2 text-xs text-slate-300">{result.explanation_summary}</p>
            </div>

            <div>
              <h4 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
                Top Influential Words
              </h4>
              <div className="flex flex-wrap gap-1.5">
                {result.influential_words?.map((item, idx) => (
                  <span
                    key={`${item.word}-${idx}`}
                    className={`inline-flex items-center gap-1 rounded-md px-2 py-1 font-mono text-[11px] ${
                      item.direction === "FAKE"
                        ? "border border-rose-500/30 bg-rose-500/15 text-rose-200"
                        : "border border-emerald-500/30 bg-emerald-500/15 text-emerald-200"
                    }`}
                  >
                    {item.word}
                    <span className="opacity-70">({item.weight})</span>
                  </span>
                ))}
              </div>
            </div>

            <div>
              <h4 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
                Highlighted Input
              </h4>
              <HighlightedText
                text={[headline, article].filter(Boolean).join("\n\n")}
                influentialWords={result.influential_words}
              />
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
