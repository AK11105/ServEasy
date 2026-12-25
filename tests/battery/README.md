# Real-artifact battery

Not part of the pytest run (nothing here is named `test_*`, and it needs heavy libraries). It trains about 110 tiny
**real** models, deploys each through the real CLI, serves them with the real server, and compares every answer with
what the original object predicts. The weights do not matter; how they are packed inside the file does.

Covers sklearn (30+ estimators, protocols 0/2/5, joblib, compressed, odd names), xgboost / lightgbm / catboost (pickle and
native files), statsmodels, torch (traced, scripted, full pickle, state_dict), ONNX, Keras, TF SavedModel, Hugging Face,
sentence-transformers, user-written classes, bundles, hostile pickles and broken files.

```
# a scratch venv with: serveasy (or run from the repo with SE_SRC), scikit-learn, xgboost, lightgbm, catboost,
# skl2onnx, onnx, onnxruntime, statsmodels, torch, tensorflow-cpu, keras, transformers, sentence-transformers, safetensors
export SE_SRC=<repo root>                      # test the working tree instead of the installed wheel
python tests/battery/zoo.py <zoo dir>          # build the artifacts + manifest.json (ZOO_ONLY=fn1,fn2 for a subset)
python tests/battery/run_battery.py <zoo dir> <work dir> <python> [id|id|id]   # deploy, serve, compare
python tests/battery/edge_cli.py ...           # odd names, parallel deploys, sample-input forms
python tests/battery/stress_server.py ...      # malformed bodies, auth, 200 concurrent predicts, jobs
```

Known, expected non-matches: `hf_gpt2_generate` (the HF pipeline samples by default, so two runs differ) and the
deliberately unreadable artifacts, which must be refused or scaffolded and never deployed as working.
