"""Run trusted local notebook 36 through training and package its frozen estimators."""

import json
import shutil
from pathlib import Path


def export():
    cells = json.loads(Path("notebooks/36_tamagawa_pairing.ipynb").read_text())["cells"]
    ns = {"display": lambda *args: None}
    for i in (1, 3, 5, 7):
        exec("".join(cells[i]["source"]).split("predictions=[]")[0], ns)
    import joblib

    root = Path("artifacts/tamagawa")
    root.mkdir(exist_ok=True)
    for name in "local36 comparisons".split():
        ns[name].write_parquet(root / (name + ".parquet"))
    for category in ("escape", "recent", "water"):
        shutil.copyfile(src := Path(f"data/raw/{category}24_202201_20261230.zip"), root / src.name)
    names = (
        "fixed direct tactics tactics_choice places constant flow split old_escape chosen "
        "prev line stretch legacy last attack ms_bundle route model experts35 resets known"
    ).split()
    bundle = {k: ns[k] for k in names}
    verify(ns, bundle)
    joblib.dump(bundle, root / "bundle.joblib", compress=2)


def verify(ns, bundle):
    import numpy as np
    import polars as pl

    from boatrace_predictor.paper.tamagawa_models import predict

    history = {
        k: ns[k] for k in "recent player es rates ms thermal_stats stats33 stats36 motor35".split()
    }
    root = ns["out"]
    expected = pl.read_csv(root / "decision.csv")
    for x, part in [(ns["frame"](ns["test"]), "JanNov"), (ns["decframe"], "Dec")]:
        outputs = predict(bundle, x, history)
        np.testing.assert_allclose(np.load(root / f"{part}.npy"), outputs["A"][0])
        old = (
            x[::6]
            .select("race_id")
            .join(expected, on="race_id", maintain_order="left", validate="1:1")
        )
        for name, col in zip("ABC", ["base", "switch", "prior35"], strict=True):
            np.testing.assert_array_equal(outputs[name][1], old[col].to_numpy())


if __name__ == "__main__":
    export()
