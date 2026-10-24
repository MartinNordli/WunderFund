"""List available analysis packages in the train image."""
import importlib, os
for m in ["numpy", "scipy", "sklearn", "lightgbm", "xgboost", "pandas", "pyarrow", "torch", "catboost", "polars"]:
    try:
        mod = importlib.import_module(m); print(m, getattr(mod, "__version__", "?"))
    except Exception as e:
        print(m, "MISSING", type(e).__name__)
print("cpus", os.cpu_count(), "affinity", len(os.sched_getaffinity(0)))
