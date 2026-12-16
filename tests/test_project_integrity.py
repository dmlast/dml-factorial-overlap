"""Offline acceptance checks for the English working paper, visual media, notebooks, and empirical artifacts."""

import json
from pathlib import Path
import re
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


class ProjectIntegrityTests(unittest.TestCase):
    def test_english_paper_inputs_and_figures_exist(self):
        en_dir = ROOT / "paper/en"
        main = (en_dir / "main.tex").read_text()
        all_tex = main + "\n" + "\n".join(
            p.read_text() for p in (en_dir / "sections").glob("*.tex")
        )
        inputs = re.findall(r"\\input\{([^}]+)\}", all_tex)
        self.assertGreaterEqual(len(inputs), 10)
        for name in inputs:
            rel = name if name.endswith(".tex") else name + ".tex"
            self.assertTrue((en_dir / rel).is_file(), f"Missing English TeX input: {rel}")

        figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", all_tex)
        self.assertGreaterEqual(len(figs), 8)
        for fig in figs:
            self.assertTrue((ROOT / "figures" / fig).is_file(), f"Missing figure: {fig}")

    def test_english_citations_resolve_and_dois_unique(self):
        bib = (ROOT / "paper/references.bib").read_text()
        keys = re.findall(r"@\w+\{([^,]+),", bib)
        self.assertEqual(len(keys), len(set(keys)), "Duplicate keys in references.bib")
        dois = [d.lower() for d in re.findall(r"doi\s*=\s*\{([^}]+)\}", bib)]
        self.assertEqual(len(dois), len(set(dois)), "Duplicate DOIs in references.bib")
        tex = "\n".join(p.read_text() for p in (ROOT / "paper/en").rglob("*.tex"))
        cited = {
            key.strip()
            for group in re.findall(r"\\cite\w*\{([^}]+)\}", tex)
            for key in group.split(",")
        }
        self.assertFalse(cited - set(keys), f"Missing English citations: {cited - set(keys)}")

    def test_english_paper_pdf_exists(self):
        pdf = ROOT / "paper/dml_factorial_overlap.pdf"
        self.assertTrue(pdf.is_file())
        self.assertGreater(pdf.stat().st_size, 100_000)

    def test_ablation_and_ari_est_propensity_artifacts(self):
        ablation_path = ROOT / "tables/overlap_ablation_summary.csv"
        ari_est_path = ROOT / "tables/ari_estimated_propensity.csv"
        self.assertTrue(ablation_path.is_file())
        self.assertTrue(ari_est_path.is_file())

        ablation = pd.read_csv(ablation_path)
        sub = ablation[
            (ablation.propensity_learner == "logistic_c1")
            & (ablation.n == 1000)
            & (ablation.contrast == "interaction")
        ].set_index("method")
        self.assertLess(
            sub.loc["corrected_overlap", "rmse"],
            sub.loc["naive_overlap", "rmse"],
        )

    def test_github_visual_media_exist(self):
        media = ROOT / "figures/media"
        expected = [
            "pipeline_diagram.png",
            "weak_overlap_collapse.gif",
            "orthogonality_correction.gif",
            "collider_vs_dml.gif",
            "honest_cddf_split.gif",
        ]
        for fname in expected:
            fpath = media / fname
            self.assertTrue(fpath.is_file(), f"Missing visual asset: {fname}")
            self.assertGreater(fpath.stat().st_size, 50_000)

    def test_illustrated_english_notebooks_executed(self):
        expected = [
            "01_methodology_and_orthogonality.ipynb",
            "02_monte_carlo_and_honest_cddf.ipynb",
            "03_clinical_ist_and_epidemic_ari.ipynb",
        ]
        for fname in expected:
            nb_path = ROOT / "notebooks" / fname
            self.assertTrue(nb_path.is_file(), f"Missing notebook: {fname}")
            nb = json.loads(nb_path.read_text())
            self.assertEqual(nb.get("nbformat"), 4)
            n_plots = 0
            for cell in nb["cells"]:
                if cell["cell_type"] == "code":
                    self.assertIsNotNone(cell.get("execution_count"), f"Unexecuted cell in {fname}")
                    for out in cell.get("outputs", []):
                        self.assertNotEqual(out.get("output_type"), "error", f"Error output in {fname}")
                        if "image/png" in out.get("data", {}):
                            n_plots += 1
            self.assertGreaterEqual(n_plots, 4, f"Expected >= 4 inline PNG plots in {fname}")


if __name__ == "__main__":
    unittest.main()
