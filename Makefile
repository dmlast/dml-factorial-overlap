PYTHON ?= python3
MPLCONFIGDIR ?= /tmp/matplotlib

.PHONY: test paper figures visuals notebooks ablation verify clean-tex

test:
	$(PYTHON) -m unittest discover -s tests -v

figures:
	MPLCONFIGDIR=$(MPLCONFIGDIR) $(PYTHON) scripts/make_en_figures.py
	$(PYTHON) scripts/build_en_paper_assets.py

visuals:
	MPLCONFIGDIR=$(MPLCONFIGDIR) $(PYTHON) scripts/make_github_visuals.py

notebooks:
	MPLCONFIGDIR=$(MPLCONFIGDIR) $(PYTHON) scripts/build_en_notebooks.py

paper:
	mkdir -p output/pdf
	latexmk -cd -pdf -interaction=nonstopmode -halt-on-error paper/en/main.tex
	cp paper/en/main.pdf paper/dml_factorial_overlap.pdf
	cp paper/en/main.pdf output/pdf/dml_factorial_overlap.pdf

ablation:
	$(PYTHON) scripts/run_overlap_ablation.py --jobs 4 --overwrite

verify:
	OMP_NUM_THREADS=1 $(PYTHON) scripts/verify_reproduction.py

clean-tex:
	find paper -type f \( -name '*.aux' -o -name '*.bbl' -o -name '*.blg' -o -name '*.fdb_latexmk' -o -name '*.fls' -o -name '*.log' -o -name '*.out' -o -name '*.toc' -o -name '*.xdv' \) -delete
