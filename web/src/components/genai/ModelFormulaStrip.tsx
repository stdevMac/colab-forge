import { memo } from "react";
import type { ModelFormulaOption } from "./ModelCatalog";

export const ModelFormulaStrip = memo(function ModelFormulaStrip({
  model,
  customRepoId,
}: {
  model: ModelFormulaOption;
  customRepoId?: string;
}) {
  const repoId = customRepoId !== undefined ? customRepoId : model.id;
  return (
    <div className="model-formula-strip" data-testid="model-formula-strip">
      <span className={`formula-pill ${model.gating === "gated" ? "gated" : "ok"}`}>
        {model.gating === "gated" ? "Needs HF_TOKEN" : "Ungated"}
      </span>
      {model.abliterated && <span className="formula-pill abliterated">Abliterated</span>}
      <span className="formula-meta">
        {model.gpu} · {model.vram} · {model.formula}
      </span>
      {repoId && (
        <code className="formula-repo" title={repoId}>
          {repoId}
        </code>
      )}
    </div>
  );
});
