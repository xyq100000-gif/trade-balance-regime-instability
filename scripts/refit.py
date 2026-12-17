"""Independent state-space interface and ledger. Called by verify.py --refit."""

from __future__ import annotations

from statistics import mean, median

import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
from threadpoolctl import threadpool_limits

from verify import H, Z, close, parse, point_audit, require


def state_space(y):
    model = SARIMAX(y, order=(0, 1, 2), seasonal_order=(0, 0, 1, 12), trend="n")
    fit = model.fit(method="lbfgs", maxiter=200, disp=False, cov_type="none")
    require(fit.mle_retvals["converged"], "Independent refit failed")
    result = fit.get_prediction(start=len(y), end=len(y)+11)
    return result.predicted_mean, np.sqrt(result.var_pred_mean)


def check_models(audit):
    # Rebuild the information set with a keyed map, retaining either the
    # first observation of each month or the last value available at issue.
    histories = {"first_only": {}, "ledger": {}}
    predictions = {}
    with threadpool_limits(limits=1):
        for origin, batch in audit.tables.items():
            for k, value in batch.items():
                histories["first_only"].setdefault(k, value)
                histories["ledger"][k] = value
            if origin < parse("2005-01"):
                continue
            for version, history in histories.items():
                x = np.asarray([history[k] for k in sorted(history)]) / 1000
                forecast, se = state_space(x)
                predictions[origin, version] = dict(sarima=forecast, se=se,
                                                    median6=[median(x[-6:])] * 12)
                if version == "ledger":
                    for h in H:
                        row = audit.paths[origin, h]
                        close(row["sarima"], forecast[h-1], "State-space mean", 2e-4)
                        close(row["sarima_se"], se[h-1], "State-space uncertainty", 2e-4)

    for r in audit.read("training_vintages"):
        hs = H if r["horizon"] == "all" else (int(r["horizon"]),)
        pairs = [(t, h) for t in audit.eval for h in hs]
        values = {}
        for source in histories:
            values[source] = [predictions[t-h, source][r["model"]][h-1] for t, h in pairs]
            errors = [v - audit.y[t] for v, (t, _) in zip(values[source], pairs)]
            close(r[source + "_mae"], mean(map(abs, errors)), "Refit MAE", 2e-4)
            close(r[source + "_rmse"], mean(e*e for e in errors)**0.5, "Refit RMSE", 2e-4)
        change = mean(abs(a-b) for a, b in zip(values["first_only"], values["ledger"]))
        close(r["mean_abs_forecast_change"], change, "Revision effect", 2e-4)

    for r in audit.read("deadlines"):
        pred = predictions[parse(r["latest_issue"]), "ledger"][r["model"]][int(r["horizon"])-1]
        close(r["history"], pred, "Deadline point", 2e-4)

    origin = parse("2024-12")
    fixed = predictions[origin, "ledger"]
    case = audit.read("case_2025")
    for i, r in enumerate(case):
        y = origin + i + 1
        require(parse(r["target"]) == y, "Wrong 2025 target")
        close(r["first"], audit.y[y], "First report")
        close(r["seasonal"], audit.tables[origin][y-12] / 1000, "Seasonal case")
        center, se = fixed["sarima"][i], fixed["se"][i]
        close(r["sarima"], center, "Fixed path", 2e-4)
        close(r["gaussian_lo"], center - Z * se, "Fixed path lower", 4e-4)
        close(r["gaussian_hi"], center + Z * se, "Fixed path upper", 4e-4)
        for key in ("2602", "2606", "2610"):
            vantage = parse("20" + key[:2] + "-" + key[2:])
            close(r["ft900_" + key], audit.tables[vantage][y] / 1000, "Archive vintage")
    for r in audit.read("case_2025_scores"):
        truth = r["outcome"]
        errors = [float(x[r["model"]]) - float(x[truth]) for x in case]
        point_audit(r, errors)
        if r["model"] == "sarima":
            hits = sum(float(x["gaussian_lo"]) <= float(x[truth]) <= float(x["gaussian_hi"])
                       for x in case)
            close(r["gaussian_hits"], hits, "Case coverage")
    print(f"Verified {len(predictions)} state-space refits, stale origins and the 2025 path.")
