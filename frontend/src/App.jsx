import { ShieldCheck } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { deleteHistoryItem, fetchHealth, fetchHistory } from "./api/client";
import HistoryPanel from "./components/HistoryPanel";
import ImageDetectionPanel from "./components/ImageDetectionPanel";
import ModelStatusBar from "./components/ModelStatusBar";
import TextDetectionPanel from "./components/TextDetectionPanel";

export default function App() {
  const [activeTab, setActiveTab] = useState("text");
  const [health, setHealth] = useState(null);
  const [healthLoading, setHealthLoading] = useState(false);
  const [healthError, setHealthError] = useState(null);

  const [historyItems, setHistoryItems] = useState([]);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [modalityFilter, setModalityFilter] = useState("");

  const loadHealth = useCallback(async () => {
    setHealthLoading(true);
    setHealthError(null);
    try {
      const data = await fetchHealth();
      setHealth(data);
    } catch (err) {
      setHealthError(err.message || "Failed to connect to backend.");
    } finally {
      setHealthLoading(false);
    }
  }, []);

  const loadHistory = useCallback(async () => {
    setHistoryLoading(true);
    try {
      const data = await fetchHistory({ modality: modalityFilter });
      setHistoryItems(data.items || []);
    } catch {
      setHistoryItems([]);
    } finally {
      setHistoryLoading(false);
    }
  }, [modalityFilter]);

  useEffect(() => {
    loadHealth();
  }, [loadHealth]);

  useEffect(() => {
    loadHistory();
  }, [loadHistory]);

  async function handleDeleteHistory(id) {
    try {
      await deleteHistoryItem(id);
      await loadHistory();
    } catch {
      // Ignore transient errors
    }
  }

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="border-b border-slate-800 bg-slate-900/80 backdrop-blur">
        <div className="mx-auto flex max-w-6xl flex-col gap-3 px-4 py-4 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-sky-600/20 ring-1 ring-sky-500/40">
              <ShieldCheck className="h-5 w-5 text-sky-400" />
            </div>
            <div>
              <h1 className="text-lg font-bold tracking-tight text-white">TruthGuard AI</h1>
              <p className="text-xs text-slate-400">
                Fake News &amp; Image Forensics Verification Suite
              </p>
            </div>
          </div>

          <nav className="grid w-full grid-cols-3 gap-1 rounded-lg border border-slate-800 bg-slate-950 p-1 sm:flex sm:w-auto sm:gap-1.5">
            {[
              { id: "text", label: "Text Detection" },
              { id: "image", label: "Image Forensics" },
              { id: "history", label: "History" }
            ].map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveTab(tab.id)}
                className={`rounded-md px-2 py-1.5 text-center text-xs font-medium transition sm:px-3 ${
                  activeTab === tab.id
                    ? "bg-sky-600 text-white"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                {tab.label}
              </button>
            ))}
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-6xl space-y-6 px-4 py-6">
        <ModelStatusBar
          health={health}
          loading={healthLoading}
          error={healthError}
          onRefresh={loadHealth}
        />

        {activeTab === "text" && (
          <TextDetectionPanel models={health?.models} onAnalyzed={loadHistory} />
        )}
        {activeTab === "image" && (
          <ImageDetectionPanel models={health?.models} onAnalyzed={loadHistory} />
        )}
        {activeTab === "history" && (
          <HistoryPanel
            items={historyItems}
            modality={modalityFilter}
            onModalityChange={setModalityFilter}
            onDelete={handleDeleteHistory}
            loading={historyLoading}
          />
        )}
      </main>
    </div>
  );
}
