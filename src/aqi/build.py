"""python -m src.aqi.build   -> re-runs everything: metrics.json, the saved model, test predictions, and the README results block."""

from __future__ import annotations

import warnings

from src.aqi import data as D, external, pipeline as P, report


def main() -> None:
    warnings.filterwarnings("ignore")
    frame, prep_report = P.prepare(D.load_raw())
    result = P.run(frame)
    ext = external.run(frame, {int(h): v["params_aqi_only_model"] for h, v in result.metrics["by_horizon"].items()})
    metrics = report.assemble(result, prep_report, ext)
    report.write_artifacts(result, metrics)
    readme = report.ROOT / "README.md"
    changed = report.update_readme(readme, metrics) if readme.exists() else False
    t = metrics["test"]
    print(f"XGBoost MAE {t['xgboost']['mae']:.2f} vs persistence {t['persistence']['mae']:.2f} "
          f"(skill {100 * t['xgboost']['skill_vs_persistence']:+.1f}%); README {'updated' if changed else 'already current'}.")


if __name__ == "__main__":
    main()
