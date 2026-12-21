"""Credits for the Visuelle 2.0 data, required by its CC BY-NC-SA 4.0 licence.

Shared by the full app (app/streamlit_app.py) and the deployed demo (copied there by
build_demo.py), so the wording is identical everywhere. No dependency on purpose.
"""

DATA_AUTHORS = "Geri Skenderi, Christian Joppi, Matteo Denitto, Berniero Scarpa and Marco Cristani"
DATA_REPO = "https://github.com/HumaticsLAB/visuelle2.0-code"
DATA_PAGE = "https://humaticslab.github.io/forecasting/visuelle"
PAPER = "https://arxiv.org/abs/2204.06972"
LICENCE = "https://creativecommons.org/licenses/by-nc-sa/4.0/"


def attribution(compact: bool = False) -> str:
    """Credit required by the CC BY-NC-SA 4.0 licence: authors, source, licence, changes."""
    if compact:
        return (
            f"**Data:** [Visuelle 2.0]({DATA_PAGE}) by {DATA_AUTHORS} "
            f"([HumaticsLAB repository]({DATA_REPO}) · [paper]({PAPER})), "
            f"licensed under [CC BY-NC-SA 4.0]({LICENCE})."
        )
    return (
        f"**Data source:** [Visuelle 2.0]({DATA_PAGE})  \n"
        f"**Authors:** {DATA_AUTHORS}  \n"
        f"**Repository:** [HumaticsLAB/visuelle2.0-code]({DATA_REPO})  \n"
        "**Paper:** [The Multi-Modal Universe of Fast-Fashion: "
        f"The Visuelle 2.0 Benchmark]({PAPER}) (CVPR Workshops 2022)  \n"
        f"**Licence:** [CC BY-NC-SA 4.0]({LICENCE}), non-commercial use  \n"
        "**Changes made here:** weekly sales added up over shops per product, returns set to 0, "
        "photos resized in the online demo; forecasts and intervals computed by this project "
        "and shared under the same licence."
    )
