"""Run with ``pytest benchmarks/tests`` from the repository root (not part of the package tests)."""

import argparse
import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
import adapters  # noqa: E402
import data  # noqa: E402
import run  # noqa: E402

# the repository's pytest config turns warnings into errors; competitors emit their own
pytestmark = pytest.mark.filterwarnings("ignore")


def rows_of(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def render_report(tmp_path, monkeypatch, mutate=None, include_gpu=True):
    """Render the report from copied results after ``mutate(name, frame)`` edits."""
    pytest.importorskip("pandas")
    import pandas as pd

    source = Path(__file__).parents[1] / "results"
    results = tmp_path / "benchmarks" / "results"
    results.mkdir(parents=True)
    names = ["calibration", "downstream", "robustness", "scaling"]
    if include_gpu:
        names.append("scaling-gpu")
    for name in names:
        frame = pd.read_csv(source / f"{name}.csv")
        if mutate is not None:
            mutate(name, frame)
        frame.to_csv(results / f"{name}.csv", index=False)
    monkeypatch.setattr(run, "HERE", tmp_path / "benchmarks")
    monkeypatch.setattr(run.plots, "draw_all", lambda *_: None)
    out = tmp_path / "benchmark.md"
    run.report(argparse.Namespace(out=out))
    return out.read_text()


def test_temperature_scaling_recovers_oracle_temperature():
    z, y, _ = data.simulate("over", 4, 1, 200_000, 0, jitter=0.0)
    m = adapters.Fiducio(4)
    m.fit(z, y)
    assert m.m.temperature == pytest.approx(2.5, rel=0.05)


@pytest.mark.parametrize("name", [n for n in adapters.ADAPTERS if not n.startswith("fiducio")])
def test_adapter_runs(name):
    cls = adapters.ADAPTERS[name][0]
    pytest.importorskip({"none": "torch"}.get(cls.lib, cls.lib.replace("-", "_")))
    z, y, _ = data.simulate("over", 4, 2, 1000, 0)
    m = cls(4)
    m.fit(z, y)
    p = m.predict(z)
    assert p.shape == z.shape and bool(((p.sum(1) - 1).abs() < 1e-4).all())


def test_child_records_device(capsys):
    run.child(argparse.Namespace(method="fiducio TS", n=1000, reps=1, threads=1, device="cpu"))
    row = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert {"fit_s", "transform_s", "peak_rss_mb"} <= row.keys()
    assert "peak_vram_mb" not in row  # VRAM is only meaningful on a CUDA run


def test_child_measures_the_requested_voxel_count(capsys):
    """``--sizes`` may not be a multiple of the 5000-voxel case size."""
    run.child(argparse.Namespace(method="identity", n=2500, reps=1, threads=1, device="cpu"))
    row = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert row["n"] == 2500


def test_figure_titles_report_the_run_parameters(monkeypatch, tmp_path):
    pytest.importorskip("pandas")
    import pandas as pd
    import plots

    titles = []
    monkeypatch.setattr(plots.plt.Figure, "suptitle", lambda self, text, **_: titles.append(text))
    calibration = pd.DataFrame(
        [
            dict(scenario=scenario, C=4, seed=seed, method=method, lib=lib, nll=1.0, ece=0.1)
            for scenario in data.SCENARIOS
            for seed in (0, 1)
            for method, lib in (("oracle", "none"), ("fiducio TS", "fiducio"))
        ]
    )
    plots.calibration(calibration, "light", tmp_path / "calibration.png")
    scaling = pd.DataFrame(
        [
            dict(
                method="fiducio TS",
                lib="fiducio",
                n=n,
                threads=2,
                status="ok",
                fit_s=1.0,
                peak_rss_mb=400.0,
            )
            for n in (100_000, 1_000_000)
        ]
    )
    plots.scaling(scaling, "light", tmp_path / "scaling.png")
    assert "over 2 seeds" in titles[0]
    assert "2 threads" in titles[1]


def test_sync_only_waits_for_cuda_work(monkeypatch):
    calls = []
    monkeypatch.setattr(run.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(run.torch.cuda, "synchronize", lambda: calls.append(True))
    run._sync("cpu")
    assert calls == []
    run._sync("cuda")
    assert calls == [True]


def test_gpu_scaling_plot_renders_both_themes(tmp_path):
    import plots

    rows = rows_of(Path(__file__).parents[1] / "results/scaling-gpu.csv")
    for mode in ("light", "dark"):
        path = tmp_path / f"scaling-gpu-{mode}.png"
        plots.scaling_gpu(rows, mode, path)
        assert path.stat().st_size > 10_000


def test_gpu_scaling_plot_removes_stale_image_when_all_rows_fail(tmp_path):
    import plots

    path = tmp_path / "scaling-gpu-light.png"
    path.write_bytes(b"stale")
    plots.scaling_gpu([{"device": "cuda", "status": "error"}], "light", path)
    assert not path.exists()


def test_scaling_plots_remove_stale_images_when_all_rows_fail(tmp_path):
    pytest.importorskip("pandas")
    import pandas as pd
    import plots

    failed = pd.DataFrame(
        [
            dict(method="fiducio TS", lib="fiducio", n=100_000, status="timeout"),
            dict(method="fiducio TS", lib="fiducio", n=1_000_000, status="error"),
        ]
    )
    scaling_path = tmp_path / "scaling-light.png"
    tradeoff_path = tmp_path / "tradeoff-light.png"
    scaling_path.write_bytes(b"stale")
    tradeoff_path.write_bytes(b"stale")
    plots.scaling(failed, "light", scaling_path)
    plots.tradeoff(failed, "light", tradeoff_path)
    assert not scaling_path.exists()
    assert not tradeoff_path.exists()


def test_report_renders_scaling_failures_without_graphs(tmp_path, monkeypatch):
    import shutil

    pytest.importorskip("pandas")
    source = Path(__file__).parents[1] / "results"
    results = tmp_path / "benchmarks" / "results"
    results.mkdir(parents=True)
    for name in ("calibration.csv", "downstream.csv", "robustness.csv"):
        shutil.copyfile(source / name, results / name)
    with (source / "scaling.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    fields = ["n", "method", "lib", "reps", "device", "status", "error"]
    failed_rows = [
        {
            "n": row["n"],
            "method": row["method"],
            "lib": row["lib"],
            "reps": row["reps"],
            "device": row.get("device", "cpu"),
            "status": "timeout" if i % 2 else "error",
            "error": "" if i % 2 else "boom",
        }
        for i, row in enumerate(rows)
    ]
    with (results / "scaling.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(failed_rows)

    monkeypatch.setattr(run, "HERE", tmp_path / "benchmarks")

    def draw_scaling(ok, sc, out_dir):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        run.plots.scaling(sc, "light", out_dir / "scaling-light.png")
        run.plots.tradeoff(sc, "light", out_dir / "tradeoff-light.png")

    monkeypatch.setattr(run.plots, "draw_all", draw_scaling)
    out = tmp_path / "benchmark.md"
    run.report(argparse.Namespace(out=out))
    report = out.read_text()
    assert "No successful scaling rows; graphs omitted." in report
    assert "tradeoff-light.png" not in report
    assert "scaling-light.png" not in report
    assert "timeout" in report and "error" in report

    with (results / "scaling.csv").open("w", newline="") as f:
        csv.DictWriter(f, fieldnames=fields).writeheader()
    empty_out = tmp_path / "benchmark-empty.md"
    run.report(argparse.Namespace(out=empty_out))
    assert "No successful scaling rows; graphs omitted." in empty_out.read_text()


def test_report_omits_gpu_graph_when_cuda_rows_fail(tmp_path, monkeypatch):
    import shutil

    pytest.importorskip("pandas")
    source = Path(__file__).parents[1] / "results"
    results = tmp_path / "benchmarks" / "results"
    results.mkdir(parents=True)
    for name in ("calibration.csv", "scaling.csv", "downstream.csv", "robustness.csv"):
        shutil.copyfile(source / name, results / name)
    with (source / "scaling-gpu.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        if row["device"] == "cuda":
            row["status"] = "error"
    with (results / "scaling-gpu.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

    monkeypatch.setattr(run, "HERE", tmp_path / "benchmarks")
    monkeypatch.setattr(run.plots, "draw_all", lambda *_: None)
    out = tmp_path / "benchmark.md"
    run.report(argparse.Namespace(out=out))
    report = out.read_text()
    assert "No successful CUDA rows; graph omitted." in report
    assert "scaling-gpu-light.png" not in report


def test_report_header_reports_logical_cpus_axis_threads_and_commit(tmp_path, monkeypatch):
    def mutate(name, frame):
        frame["logical_cpus"] = 11
        frame["threads"] = 3 if name.startswith("scaling") else 7
        frame["git_sha"] = "abcdef1234567890"

    report = render_report(tmp_path, monkeypatch, mutate)
    assert "11 logical CPUs" in report
    assert "24 cores" not in report
    assert "torch threads per axis: calibration 7, downstream 7, robustness 7, scaling 3" in report
    assert "scaling (GPU) 3" in report
    assert "source commit `abcdef1`" in report


def test_report_scaling_prose_mentions_failures_and_conditions_memory(tmp_path, monkeypatch):
    def mutate(name, frame):
        if name != "scaling":
            return
        mask = (frame.n == frame.n.max()) & (frame.method == "dirichletcal DC")
        frame.loc[mask, "status"] = "timeout"
        for column in ("fit_s", "transform_s", "peak_rss_mb"):
            frame.loc[mask, column] = float("nan")

    report = render_report(tmp_path, monkeypatch, mutate, include_gpu=False)
    assert "Failed at 1,000,000 voxels: dirichletcal DC (timeout)." in report
    assert "far below dirichletcal" not in report
    assert "At 1,000,000 voxels Fiducio's calibrators take" in report


def test_report_scaling_prose_ignores_unlabelled_identity_success(tmp_path, monkeypatch):
    def mutate(name, frame):
        if name != "scaling":
            return
        mask = (frame.n == frame.n.max()) & (frame.method != "identity")
        frame.loc[mask, "status"] = "error"
        for column in ("fit_s", "transform_s", "peak_rss_mb"):
            frame.loc[mask, column] = float("nan")

    report = render_report(tmp_path / "partial", monkeypatch, mutate, include_gpu=False)
    assert "At 100,000 voxels Fiducio's calibrators take" in report
    assert "At 1,000,000 voxels " not in report

    def only_largest(name, frame):
        if name != "scaling":
            return
        frame.drop(frame.index[frame.n != frame.n.max()], inplace=True)
        mask = frame.method != "identity"
        frame.loc[mask, "status"] = "error"
        for column in ("fit_s", "transform_s", "peak_rss_mb"):
            frame.loc[mask, column] = float("nan")

    report = render_report(tmp_path / "identity", monkeypatch, only_largest, include_gpu=False)
    assert "No successful scaling rows; graphs omitted." in report
    assert "At 1,000,000 voxels" not in report


def test_report_scaling_prose_single_successful_method(tmp_path, monkeypatch):
    def mutate(name, frame):
        if name != "scaling":
            return
        mask = (
            (frame.n == frame.n.max())
            & (frame.method != "fiducio VS")
            & (frame.method != "identity")
        )
        frame.loc[mask, "status"] = "error"
        for column in ("fit_s", "transform_s", "peak_rss_mb"):
            frame.loc[mask, column] = float("nan")

    report = render_report(tmp_path, monkeypatch, mutate, include_gpu=False)
    assert "Fiducio's vector scaling takes" in report
    sentence = next(
        line for line in report.splitlines() if "Fiducio's vector scaling takes" in line
    )
    assert "–" not in sentence
    assert "Failed at 1,000,000 voxels:" in report


def test_report_scaling_alt_text_uses_actual_sizes(tmp_path, monkeypatch):
    def mutate(name, frame):
        if name != "scaling":
            return
        frame.drop(frame.index[frame.n != frame.n.min()], inplace=True)
        frame["n"] = 2000

    report = render_report(tmp_path, monkeypatch, mutate, include_gpu=False)
    assert "Fit time against peak memory at 2,000 voxels" in report
    assert "Fit time and peak memory at 2,000 voxels" in report
    assert "one million" not in report


def test_report_gpu_section_states_vram_tradeoff(tmp_path, monkeypatch):
    report = render_report(tmp_path, monkeypatch)
    assert "MB VRAM against" in report
    assert "faster fit uses more GPU memory" in report


def test_tradeoff_plot_labels_every_point_without_overlap(tmp_path, monkeypatch):
    pytest.importorskip("pandas")
    import pandas as pd
    import plots

    frame = pd.read_csv(Path(__file__).parents[1] / "results/scaling.csv")
    frame = frame[(frame.status == "ok") & (frame.method != "identity")]
    figs = []
    monkeypatch.setattr(plots.plt, "close", lambda fig=None: figs.append(fig))
    path = tmp_path / "tradeoff-light.png"
    plots.tradeoff(frame, "light", path)
    assert path.stat().st_size > 10_000
    fig = figs[-1]
    ax = fig.axes[0]
    labels = [text.get_text() for text in ax.texts]
    assert sorted(labels) == ["DC", "DC", "MS", "MS", "TS", "TS", "TS", "VS", "VS"]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [text.get_window_extent(renderer) for text in ax.texts]
    for i, box in enumerate(boxes):
        for other in boxes[i + 1 :]:
            assert not box.overlaps(other)
    assert {text.get_text() for text in fig.legends[-1].get_texts()} == {
        "fiducio",
        "netcal",
        "torch-uncertainty",
        "dirichletcal",
    }


def test_clean_traceback_sanitizes_local_paths(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    monkeypatch.setattr(run, "HERE", repo / "benchmarks")
    monkeypatch.setattr(run.sys, "prefix", str(tmp_path / "env"))
    monkeypatch.setattr(run.sys, "base_prefix", str(tmp_path / "python"))
    text = (
        f'File "{repo}/benchmarks/run.py", line 1\n'
        f'File "{tmp_path / "env"}/lib/x.py", line 2\n'
        f'File "{tmp_path / "python"}/lib/y.py", line 3\n'
        f'File "{Path.home()}/z.py", line 4\n'
    )
    assert run._clean_traceback(text) == (
        'File "<repo>/benchmarks/run.py", line 1\n'
        'File "<env>/lib/x.py", line 2\n'
        'File "<python>/lib/y.py", line 3\n'
        'File "~/z.py", line 4\n'
    )


def test_downstream_rows_parseable(tmp_path):
    out = tmp_path / "downstream.csv"
    run.downstream(argparse.Namespace(seeds=1, cases=1, out=out))
    rows = rows_of(out)
    assert rows
    assert {"scenario", "seed", "method", "ece", "dice", "argmax_changed"} <= rows[0].keys()
    assert {r["method"] for r in rows} == set(adapters.DOWNSTREAM_ADAPTERS)
    assert all(r["method"] for r in rows)


def test_robustness_rows_parseable(tmp_path):
    out = tmp_path / "robustness.csv"
    methods = ["identity", "fiducio TS"]
    run.robustness(
        argparse.Namespace(seeds=1, cases=["saturated"], methods=methods, timeout=120, out=out)
    )
    rows = rows_of(out)
    assert len(rows) == len(methods)
    assert {r["method"] for r in rows} == set(methods)
    assert all(r["status"] in {"ok", "timeout", "oom", "error"} for r in rows)


@pytest.mark.parametrize(
    "name",
    [n for n in adapters.ROBUSTNESS_ADAPTERS if not n.startswith(("fiducio", "identity"))],
)
def test_robustness_competitor_rows(name, tmp_path):
    cls = adapters.ROBUSTNESS_ADAPTERS[name][0]
    pytest.importorskip({"none": "torch"}.get(cls.lib, cls.lib.replace("-", "_")))
    out = tmp_path / "robustness.csv"
    run.robustness(
        argparse.Namespace(seeds=1, cases=["float32"], methods=[name], timeout=120, out=out)
    )
    rows = rows_of(out)
    assert len(rows) == 1 and rows[0]["method"] == name
    assert rows[0]["status"] in {"ok", "timeout", "oom", "error"}
