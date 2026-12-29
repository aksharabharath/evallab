# EvalLab product site

Static product landing page for EvalLab with a local-only JSON report viewer modal.

Users can open **Inspect report**, upload an EvalLab `report.json`, robustness report, or CI result, and view metrics/calibration/warnings in the browser. Nothing is uploaded to a server.

Deploy with Vercel from this directory:

```bash
vercel deploy --prod --yes --project evallab
```
