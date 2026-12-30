# Forecasting consultancy demo

How much should a bakery produce or a shop reorder? This demo compares forecasts using synthetic sales data and tracks waste, inventory and costs. A separate example covers demand lost to stockouts.

I tried this as a hobby project. Codex and Google Antigravity wrote much of the simulation and forecasting code.

Use Python 3.12 and install `requirements.txt`, or `requirements.lock.txt` for the recorded environment.

```sh
python run_demo.py --case all
```

Full runs fit several models and write local results. To rebuild the executed notebooks, run `python build_notebooks.py --case all`, followed by `python validate_project.py`.

All businesses, observations and financial effects are simulated. The notebooks in Git have their outputs cleared. MIT licensed.
