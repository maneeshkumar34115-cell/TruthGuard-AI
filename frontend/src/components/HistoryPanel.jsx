import { History, Trash2 } from "lucide-react";

function PredictionBadge({ prediction }) {
  const isPositive = prediction === "REAL" || prediction === "AUTHENTIC";
  return (
    <span
      className={`inline-flex items-center rounded-md px-2 py-0.5 text-[11px] font-semibold ${
        isPositive
          ? "bg-emerald-500/15 text-emerald-300 ring-1 ring-emerald-500/30"
          : "bg-rose-500/15 text-rose-300 ring-1 ring-rose-500/30"
      }`}
    >
      {prediction}
    </span>
  );
}

function formatTimestamp(isoString) {
  return new Date(isoString).toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit"
  });
}

export default function HistoryPanel({ items, modality, onModalityChange, onDelete, loading }) {
  return (
    <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 sm:p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 className="flex items-center gap-2 text-base font-semibold text-white">
          <History className="h-4 w-4 text-sky-400" />
          Verification History (SQLite)
        </h2>

        <select
          value={modality}
          onChange={(e) => onModalityChange(e.target.value)}
          className="rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 focus:border-sky-500 focus:outline-none"
        >
          <option value="">All Modalities</option>
          <option value="text">Text Detection</option>
          <option value="image_ai_generated">Image AI-Generated</option>
          <option value="image_manipulated">Image Manipulation</option>
        </select>
      </div>

      {loading ? (
        <p className="text-xs text-slate-400">Loading history...</p>
      ) : !items?.length ? (
        <p className="rounded-lg border border-dashed border-slate-800 py-8 text-center text-xs text-slate-500">
          No verification records stored yet.
        </p>
      ) : (
        <>
          {/* Mobile card layout (< 768px) */}
          <div className="space-y-3 md:hidden">
            {items.map((item) => (
              <article
                key={item.id}
                className="rounded-lg border border-slate-800 bg-slate-950/60 p-3.5 space-y-2.5"
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <PredictionBadge prediction={item.prediction} />
                    <span className="font-mono text-xs font-semibold text-slate-100">
                      {Number(item.confidence).toFixed(2)}%
                    </span>
                  </div>
                  <button
                    type="button"
                    onClick={() => onDelete(item.id)}
                    className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs text-slate-400 hover:bg-rose-500/20 hover:text-rose-300"
                    title="Delete record"
                    aria-label={`Delete record ${item.input_preview}`}
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                    <span>Delete</span>
                  </button>
                </div>

                <p className="line-clamp-2 break-words text-xs text-slate-200">
                  {item.input_preview}
                </p>

                <div className="flex flex-wrap items-center justify-between gap-2 pt-1 text-[11px] text-slate-400">
                  <div className="flex flex-wrap items-center gap-1.5 font-mono">
                    <span className="rounded bg-slate-800 px-1.5 py-0.5 text-slate-300">
                      {item.modality}
                    </span>
                    <span>{item.model_key}</span>
                  </div>
                  <time dateTime={item.created_at}>{formatTimestamp(item.created_at)}</time>
                </div>
              </article>
            ))}
          </div>

          {/* Responsive tablet & desktop table (>= 768px, no horizontal overflow at 862px) */}
          <div className="hidden md:block">
            <table className="w-full table-fixed text-left text-xs">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr>
                  <th className="w-[18%] py-2 pr-3">Modality</th>
                  <th className="w-[31%] py-2 pr-3">Input</th>
                  <th className="hidden lg:table-cell lg:w-[14%] py-2 pr-3">Model</th>
                  <th className="w-[15%] py-2 pr-3">Prediction</th>
                  <th className="w-[11%] py-2 pr-3">Confidence</th>
                  <th className="w-[17%] lg:w-[14%] py-2 pr-3">Timestamp</th>
                  <th className="w-[8%] lg:w-[7%] py-2 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {items.map((item) => (
                  <tr key={item.id} className="hover:bg-slate-800/30">
                    <td className="py-2.5 pr-3 align-top">
                      <span className="block truncate font-mono text-slate-300" title={item.modality}>
                        {item.modality}
                      </span>
                      <span className="mt-0.5 block truncate font-mono text-[11px] text-slate-500 lg:hidden">
                        {item.model_key}
                      </span>
                    </td>
                    <td className="py-2.5 pr-3 align-top text-slate-200">
                      <span className="block truncate" title={item.input_preview}>
                        {item.input_preview}
                      </span>
                    </td>
                    <td className="hidden lg:table-cell py-2.5 pr-3 align-top font-mono text-slate-400">
                      <span className="block truncate" title={item.model_key}>
                        {item.model_key}
                      </span>
                    </td>
                    <td className="py-2.5 pr-3 align-top">
                      <PredictionBadge prediction={item.prediction} />
                    </td>
                    <td className="py-2.5 pr-3 align-top font-mono text-slate-200">
                      {Number(item.confidence).toFixed(2)}%
                    </td>
                    <td className="py-2.5 pr-3 align-top text-slate-400">
                      <time dateTime={item.created_at}>{formatTimestamp(item.created_at)}</time>
                    </td>
                    <td className="py-2.5 text-right align-top">
                      <button
                        type="button"
                        onClick={() => onDelete(item.id)}
                        className="inline-flex items-center rounded p-1 text-slate-400 hover:bg-rose-500/20 hover:text-rose-300"
                        title="Delete record"
                        aria-label={`Delete record ${item.input_preview}`}
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </section>
  );
}
