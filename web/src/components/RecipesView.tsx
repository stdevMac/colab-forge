import { useCallback, useEffect, useState } from "react";
import {
  type SerializedRecipeSpec,
  type SessionRecord,
  fetchRecipes,
  startServiceSession,
  stopSession,
} from "../api";
import { ColdStartProgress, isSessionWaking } from "./ColdStartProgress";
import type { GenAiSubTab } from "./GenAiStudio";
import {
  AudioWaveIcon,
  EyeIcon,
  FlameIcon,
  ImageIcon,
  LayersIcon,
  MessageIcon,
  MicIcon,
  MusicIcon,
  PlayIcon,
  RefreshIcon,
  StopIcon,
  VideoIcon,
} from "./Icons";
import type { StudioTab } from "./TopBar";

interface RecipesViewProps {
  sessions: SessionRecord[];
  onRefresh: () => Promise<void>;
  onNavigate: (tab: StudioTab, opts?: { genAiTab?: GenAiSubTab }) => void;
}

function recipeIcon(capability: string) {
  switch (capability) {
    case "training":
      return <FlameIcon size={18} />;
    case "image":
      return <ImageIcon size={18} />;
    case "music":
      return <MusicIcon size={18} />;
    case "video":
      return <VideoIcon size={18} />;
    case "vision":
      return <EyeIcon size={18} />;
    case "tts":
      return <AudioWaveIcon size={18} />;
    case "stt":
      return <MicIcon size={18} />;
    case "llm":
      return <MessageIcon size={18} />;
    default:
      return <LayersIcon size={18} />;
  }
}

function recipeTone(capability: string): string {
  switch (capability) {
    case "training":
      return "tone-indigo";
    case "image":
      return "tone-cyan";
    case "music":
      return "tone-violet";
    case "video":
      return "tone-amber";
    case "vision":
      return "tone-cyan";
    case "tts":
      return "tone-emerald";
    case "stt":
      return "tone-amber";
    case "llm":
      return "tone-violet";
    default:
      return "tone-indigo";
  }
}

function recipeFormulaHint(capability: string): string | null {
  switch (capability) {
    case "llm":
      return "LFM2.5 · Inkling-2-Mini · Qwen3 · Abliterated";
    case "image":
      return "Z-Image-Turbo · FLUX.1-schnell · SDXL-Turbo";
    case "video":
      return "LTX-Video · Wan 2.1 1.3B · Wan 2.2 5B TI2V";
    case "vision":
      return "Qwen-VL · LFM2-VL · Inkling · Abliterated";
    case "music":
      return "MusicGen Small · Medium · Melody";
    case "tts":
      return "Kokoro-82M · Ungated · 24 kHz WAV";
    case "stt":
      return "Faster-Whisper · Ungated · Auto-lang";
    default:
      return null;
  }
}

export function RecipesView({ sessions, onRefresh, onNavigate }: RecipesViewProps) {
  const [recipes, setRecipes] = useState<SerializedRecipeSpec[]>([]);
  const [loading, setLoading] = useState(true);
  const [filter, setFilter] = useState<"all" | "job" | "service">("all");
  const [busyId, setBusyId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const list = await fetchRecipes();
      setRecipes(list);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const filtered = recipes.filter((r) => (filter === "all" ? true : r.kind === filter));

  async function handleWarm(recipeId: string) {
    setBusyId(recipeId);
    setError(null);
    try {
      await startServiceSession(recipeId);
      await onRefresh();
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyId(null);
    }
  }

  async function handleStop(sessionName: string, recipeId: string) {
    setBusyId(recipeId);
    setError(null);
    try {
      await stopSession(sessionName);
      await onRefresh();
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyId(null);
    }
  }

  function openInStudio(recipe: SerializedRecipeSpec) {
    if (recipe.kind === "job") {
      onNavigate("training");
      return;
    }
    const map: Record<string, GenAiSubTab> = {
      image: "image",
      music: "music",
      video: "video",
      vision: "vision",
      tts: "tts",
      stt: "stt",
      llm: "chat",
    };
    onNavigate("genai", { genAiTab: map[recipe.capability] ?? "image" });
  }

  return (
    <div className="view-stack">
      <div className="view-toolbar">
        <div>
          <h2 className="view-title">Recipes &amp; GPU Catalog</h2>
          <p className="card-sub">
            Built-in workloads plus any custom YAML recipes from{" "}
            <code>~/.config/colab-forge/recipes/</code>.
          </p>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <div className="segmented" role="tablist" aria-label="Recipe filter">
            {(
              [
                ["all", `All (${recipes.length})`],
                ["job", "Training"],
                ["service", "Services"],
              ] as const
            ).map(([val, label]) => (
              <button
                key={val}
                type="button"
                className={filter === val ? "active" : ""}
                onClick={() => setFilter(val)}
              >
                {label}
              </button>
            ))}
          </div>
          <button
            type="button"
            className="btn btn-sm"
            disabled={loading}
            onClick={() => void load()}
          >
            <RefreshIcon size={14} />
            <span>Refresh</span>
          </button>
        </div>
      </div>

      {error && <div className="banner error">{error}</div>}

      {loading && recipes.length === 0 ? (
        <div className="recipe-grid">
          {[1, 2, 3, 4].map((k) => (
            <div className="card skeleton-card" key={k}>
              <div className="skeleton-line w-40" />
              <div className="skeleton-line w-80" />
              <div className="skeleton-line w-60" />
            </div>
          ))}
        </div>
      ) : (
        <div className="recipe-grid">
          {filtered.map((recipe) => {
            const activeSession = sessions.find(
              (s) => s.recipeId === recipe.id && s.status !== "stopped" && s.status !== "error",
            );
            const busy = busyId === recipe.id;

            return (
              <article
                className={`card recipe-card ${activeSession ? "is-warm" : ""}`}
                key={recipe.id}
              >
                <div className="recipe-card-top">
                  <div className={`launch-icon ${recipeTone(recipe.capability)}`}>
                    {recipeIcon(recipe.capability)}
                  </div>
                  <div className="recipe-card-head">
                    <div className="recipe-card-name-row">
                      <h3 className="card-title">{recipe.name}</h3>
                      <span className={`badge ${activeSession ? "ok" : ""}`}>
                        {activeSession
                          ? `Warm · ${activeSession.gpu}`
                          : recipe.kind === "job"
                            ? "Job"
                            : "Cold"}
                      </span>
                    </div>
                    <code className="recipe-id">{recipe.id}</code>
                  </div>
                </div>

                <p className="recipe-desc">{recipe.description}</p>

                <div className="recipe-specs">
                  <div className="spec-row">
                    <span className="spec-label">GPUs</span>
                    <div className="gpu-chip-row">
                      {recipe.gpuPreferences.map((g) => (
                        <span className="gpu-tag sm" key={g}>
                          {g}
                        </span>
                      ))}
                    </div>
                  </div>
                  <div className="spec-row">
                    <span className="spec-label">Est. Cost</span>
                    <span className="mono-dim">
                      {recipe.estCuPerHrRange.min.toFixed(2)}–
                      {recipe.estCuPerHrRange.max.toFixed(2)} CU/hr · ≥{recipe.minVramGb} GB VRAM
                    </span>
                  </div>
                  <div className="spec-row">
                    <span className="spec-label">Auto-Stop</span>
                    <span className="mono-dim">
                      {recipe.defaultIdleTimeoutSec <= 0
                        ? "Immediate on finish"
                        : `${Math.round(recipe.defaultIdleTimeoutSec / 60)}m idle`}
                    </span>
                  </div>
                  {recipeFormulaHint(recipe.capability) && (
                    <div className="spec-row">
                      <span className="spec-label">Models</span>
                      <span className="mono-dim">{recipeFormulaHint(recipe.capability)}</span>
                    </div>
                  )}
                </div>

                {(busy || isSessionWaking(activeSession)) && (
                  <ColdStartProgress
                    recipeId={recipe.id}
                    session={activeSession}
                    isRequestActive={busy}
                    compact
                  />
                )}

                <div className="recipe-card-footer">
                  <button type="button" className="btn btn-sm" onClick={() => openInStudio(recipe)}>
                    Open in Studio
                  </button>

                  {recipe.kind === "service" &&
                    (activeSession ? (
                      <button
                        type="button"
                        className="btn btn-danger btn-sm"
                        disabled={busy}
                        onClick={() => void handleStop(activeSession.name, recipe.id)}
                      >
                        <StopIcon size={12} />
                        <span>{busy ? "Stopping…" : "Stop GPU"}</span>
                      </button>
                    ) : (
                      <button
                        type="button"
                        className="btn btn-primary btn-sm"
                        disabled={busy}
                        onClick={() => void handleWarm(recipe.id)}
                      >
                        <PlayIcon size={12} />
                        <span>{busy ? "Waking GPU…" : "Warm GPU"}</span>
                      </button>
                    ))}
                </div>
              </article>
            );
          })}
        </div>
      )}
    </div>
  );
}
