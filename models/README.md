# Month Model Architecture Registry

This folder keeps only the production modeling recipes and month-specific scripts.
It intentionally does not store trained checkpoints, score arrays, plots, or old R&D outputs.

All existing Aug/Sep/Oct/Nov/Dec checkpoints were removed because the next production rebuild
will add leakage-safe lagged target-block history features. Models must be retrained before use.

See `model_architecture_registry.yaml` for the frozen architecture/policy families.
