# TLS project (ANN course)
- Code: src/, scripts/, tests/. Config: config.yaml
- Outputs to check numbers against: results/ (JSON, CSV), artifacts/ (label_map.json, feature_order.json, ppi_config.json)
- Notes: docs/. Current state and source-of-truth files: docs/status.md. Training run order: docs/training_commands.md.
- docs/ann_fix_prompts.md is ARCHIVED (old random-split run; its numbers are invalid): do not use it as a task list.
- Never open venv/, data/, models/. Load data or models only by running code.
- Every number in project_report.md must come from code output or a file in results/.
- Read docs/status.md and docs/demo_design.md first. Demo code goes in demo/.
