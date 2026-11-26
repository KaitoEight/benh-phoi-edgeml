# PulmoLab web

Static web app. Serve `dist` over HTTP; WebAssembly runs in a dedicated browser Worker. Images are never uploaded. Session history is in memory only (30 records). No medical decisions, calibrated probabilities or Grad-CAM claims.

```powershell
python -m http.server 8091 --bind 127.0.0.1 --directory dist
```

Uses existing Edge Impulse WASM baseline, not the untrained Colab candidate. Evaluation figures come from `transfer_learning/runs/validated_v1/baseline_wasm.json` in the parent project. Browser canvas resize differs from PIL BOX in baseline evaluation; results on individual images may differ. WASM vendor artifacts are retained unchanged.
