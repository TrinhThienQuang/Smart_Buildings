#!/usr/bin/env python3
"""Build the frozen v2 / original-plant submission selected by validation 07."""
from __future__ import annotations

import json

from build_mlp_notebooks import ROOT, build_submission_notebook

MODEL_SHA = "d0bad8cba9b48b8b3bda305975d375e1927abeaee8852a4a1196a633371678c6"


def build_notebook():
    notebook = build_submission_notebook()
    notebook["cells"][0]["source"] = [
        "# 08 — MLP v2 với Plant gốc\n",
        "\n",
        "Ứng viên sau validation đủ 10 kịch bản, giữ nguyên model v4 và đổi Plant về PID gốc.\n",
        "Holdout mean: MLP + Plant gốc 0.058385; PID gốc 0.059071; MLP + Plant nâng cấp 0.066916.\n",
        "Đây là lựa chọn trên validation; điểm public mới cần chờ Kaggle chấm.\n",
        "\n",
        "Input: **Smart Buildings Competition** + **output exp-quang-mlp Version 4**.\n",
        "**Accelerator None; Internet Off.** Giữ nguyên submission v2 đã có public 0.06927 để đối chiếu.\n",
    ]
    source = "".join(notebook["cells"][1]["source"])
    source = source.replace(
        "EXPECTED_MODEL_SHA256: str | None = None",
        f'EXPECTED_MODEL_SHA256: str | None = "{MODEL_SHA}"',
    ).replace(
        "USE_UPGRADED_PLANT: bool = True           # Bật Sensor Band + Worst Zone + Tắt bơm khi không sưởi",
        "USE_UPGRADED_PLANT: bool = False  # Same frozen MLP v2; original PID plant, selected by holdout-10",
    )
    notebook["cells"][1]["source"] = source.splitlines(keepends=True)
    return notebook


if __name__ == "__main__":
    notebook = build_notebook()
    path = ROOT / "notebooks/mlp/08_submission_mlp_v2_original_plant.ipynb"
    path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    script = "\n\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code")
    (ROOT / "notebooks/mlp/08_submission_browser_cell.py").write_text(script, encoding="utf-8")
    print(path)
