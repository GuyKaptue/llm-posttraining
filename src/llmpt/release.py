"""Stage 6: versioned release with model card, license notice and checksums.

Refuses to release when the eval gate failed, the version exists, or the preset's licence duties
(e.g. Llama: name prefix + licence copy + attribution) are not met.
"""
import hashlib
import json
import shutil
from datetime import date
from pathlib import Path

from .config import cli_config
from .models import get_preset

CARD = """# Model card: {name} v{version}

**Base model:** {base_model} ({license})  
**Released:** {date}  
**Training:** LoRA SFT -> DPO ({weights_kind})
{built_with}
## Intended use
Concise answers to aerospace-engineering questions inside agent and engineering applications
on sovereign, on-prem infrastructure. Not certified for aircraft maintenance, flight operations,
or safety-critical decisions.

## Evaluation (custom eval set, ship gate passed: {ship})
| Metric | Value |
|---|---|
| Answerable accuracy | {answerable_accuracy:.2f} |
| Refusal rate (unanswerable) | {refusal_rate:.2f} |
| Hallucination rate | {hallucination_rate:.2f} |

## Quantisation parity (INT8 vs FP32)
{parity}

## Known limits
- Trained on a small synthetic fact set; not a source of truth for certification decisions.
- Keyword-based evaluation under-estimates paraphrased correct answers.
- No knowledge of proprietary or project-specific data; it should decline such questions.

## Usage contract
Input: chat-formatted prompt with the bundled system prompt. Output: short factual text or an explicit
refusal. Callers must treat outputs as advisory and verify against controlled documentation.

## Licence and attribution
{attribution}
{aup}
"""


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_release_rules(preset, name, license_file):
    """Return a list of licence problems that must block a release (empty = OK)."""
    problems = []
    if preset.name_prefix and not name.lower().startswith(preset.name_prefix.lower()):
        problems.append(f"{preset.license} requires the model name to begin with '{preset.name_prefix}' (got '{name}')")
    if preset.requires_license_copy and not (license_file and Path(license_file).is_file()):
        problems.append(f"{preset.license} requires a copy of the licence text; set `license_file:` to an existing file")
    return problems


def parity_text(q):
    if not q or q.get("skipped"):
        return "Not applicable (4-bit base or not run); quantise for serving with a dedicated engine."
    return (f"Top-k overlap: {q['top_k_overlap']:.2f}; max logit diff: {q['max_logit_diff']:.3f}; "
            f"parity passed: {q['passed']}.")


def main():
    cfg = cli_config("Release")
    preset = get_preset(cfg)
    ev = json.loads(Path(cfg["eval_report"]).read_text())
    if not ev["ship"]:
        raise SystemExit(f"Gate failed, refusing to release: {ev['failures']}")
    problems = check_release_rules(preset, cfg["model_name"], cfg.get("license_file"))
    if problems:
        raise SystemExit("Licence check failed: " + "; ".join(problems))
    qp = Path(cfg["quant_report"])
    q = json.loads(qp.read_text()) if qp.exists() else {}
    dest = Path(cfg["release_dir"]) / f"{cfg['model_name']}-{cfg['version']}"
    if dest.exists():
        raise SystemExit(f"{dest} already exists; bump the version instead of overwriting.")
    shutil.copytree(cfg["model_path"], dest / "model")
    if cfg.get("license_file"):
        shutil.copy(cfg["license_file"], dest / "LICENSE")
    (dest / "NOTICE").write_text(preset.attribution + "\n", encoding="utf-8")
    m = ev["metrics"]
    aup = f"Use must comply with the Acceptable Use Policy: {preset.aup_url}" if preset.aup_url else ""
    (dest / "MODEL_CARD.md").write_text(CARD.format(
        name=cfg["model_name"], version=cfg["version"], base_model=cfg.get("base_model", preset.hf_id),
        license=preset.license, date=date.today(), weights_kind="LoRA adapter" if (dest / "model" / "adapter_config.json").exists()
        else "merged weights", ship=ev["ship"],
        built_with=f"\n**{preset.built_with}**\n" if preset.built_with else "",
        answerable_accuracy=m["answerable_accuracy"], refusal_rate=m["refusal_rate"],
        hallucination_rate=m["hallucination_rate"], parity=parity_text(q),
        attribution=preset.attribution, aup=aup), encoding="utf-8")
    files = {str(p.relative_to(dest)): sha256(p) for p in sorted(dest.rglob("*")) if p.is_file()}
    (dest / "manifest.json").write_text(json.dumps(
        {"name": cfg["model_name"], "version": cfg["version"], "preset": preset.name, "base_model": preset.hf_id,
         "license": preset.license, "metrics": m, "sha256": files}, indent=2), encoding="utf-8")
    print(f"released to {dest}")


if __name__ == "__main__":
    main()
