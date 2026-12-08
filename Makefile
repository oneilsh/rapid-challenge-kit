.PHONY: help setup deps test check-runs-dir derive derive-holdout baseline score scratch smoke summary

# On the Workbench VM (pull-only clone): make setup RUNS_DIR=..., make deps, make smoke.
# Locally: make test. See README.md and docs/workflow.md.
REPO_ROOT     := $(patsubst %/,%,$(dir $(abspath $(lastword $(MAKEFILE_LIST)))))
WORKSPACE_ENV := $(REPO_ROOT)/.workspace_env
NB            := $(REPO_ROOT)/challenges/wearables/notebooks
CUTOFF        ?= 2023-10-01
CDR           ?=
RUNS_DIR      ?=
# Extra notebook parameters for any stage, e.g. PARAMS='-p max_tb=2'.
PARAMS        ?=
# Every stage: source the env (WORKSPACE_CDR, GOOGLE_CLOUD_PROJECT, RUNS_DIR), then run a
# notebook as a recorded stage in its own run folder (kit/notebooks.py).
ENV = . $(WORKSPACE_ENV) && cd $(REPO_ROOT)
RUN = $(ENV) && python3 -m kit.notebooks $(PARAMS)
# The CDR dataset name (the part after the dot), in the recipe's shell.
DS  = $${WORKSPACE_CDR\#\#*.}
need = $(if $($(1)),,$(error $(1)=<name> is required: $(2)))

default: help

help:
	@echo "On the Workbench VM:"
	@echo "  make setup RUNS_DIR=~/workspace/<bucket>/rapid  - .workspace_env; make this clone pull-only"
	@echo "  make deps                       - pip install --user the VM's dependencies and this repo"
	@echo "  make smoke                      - the whole pipeline on 50 persons; prints SMOKE PASS/FAIL"
	@echo "  make derive VERSION=<v>         - train tables -> RUNS_DIR/challenge/derived/<cdr>/<v>"
	@echo "  make derive-holdout VERSION=<h> TRAIN=<v> - holdout -> RUNS_DIR/organizer/derived/<cdr>/<h>"
	@echo "  make baseline TRAIN=<v>         - fit the baseline submission -> RUNS_DIR/teams/baseline/<v>/model"
	@echo "  make score HOLDOUT=<h>          - run + validate + score the baseline (clean clone only)"
	@echo "  make scratch                    - copy the notebooks to RUNS_DIR/scratch/<time>/ for JupyterLab"
	@echo "  make summary STAGE=<stage>      - reprint the latest run's key lines (derive, baseline, score, smoke-score, ...)"
	@echo "Locally:"
	@echo "  make test                       - unit tests (no BigQuery)"

setup:
	cd $(REPO_ROOT) && python3 -m kit.setup_workspace --out $(WORKSPACE_ENV) $(if $(CDR),--cdr=$(CDR)) $(if $(RUNS_DIR),--runs-dir=$(RUNS_DIR))
	git -C $(REPO_ROOT) remote set-url --push origin DISABLED
	printf '#!/bin/sh\necho "This Workbench clone is pull-only: make changes locally and push from there." >&2\nexit 1\n' > $(REPO_ROOT)/.git/hooks/pre-commit
	chmod +x $(REPO_ROOT)/.git/hooks/pre-commit
	@echo "Setup done. This clone is pull-only."

deps:
	python3 -m pip install --user --upgrade "pandas>=2.2" "grpcio>=1.83" google-cloud-bigquery google-api-core google-cloud-core db-dtypes pyarrow scikit-learn jupytext papermill ipykernel
	python3 -m pip install --user -e $(REPO_ROOT)

test:
	uv run pytest -q

# The folder RUNS_DIR sits in must exist (the bucket mount): otherwise outputs would go to
# a local folder that dies with the VM.
check-runs-dir:
	@$(ENV) && test -d "$$(dirname "$$RUNS_DIR")" || { echo "RUNS_DIR's parent folder is missing (bucket not mounted?): run make setup RUNS_DIR=..." >&2; exit 1; }

derive: check-runs-dir
	$(call need,VERSION,make derive VERSION=poc-YYYYMMDD)
	$(RUN) --stage derive --notebook $(NB)/01_derive.py -p side=train -p version=$(VERSION) -p cutoff=$(CUTOFF)

derive-holdout: check-runs-dir
	$(call need,VERSION,make derive-holdout VERSION=<name> TRAIN=<train version>)
	$(call need,TRAIN,make derive-holdout VERSION=<name> TRAIN=<train version>)
	$(RUN) --stage derive --notebook $(NB)/01_derive.py -p side=holdout -p version=$(VERSION) -p train_version=$(TRAIN) -p cutoff=$(CUTOFF)

baseline: check-runs-dir
	$(call need,TRAIN,make baseline TRAIN=<train version>)
	$(RUN) --stage baseline --notebook $(NB)/02_baseline_submission.py -p mode=train -p derived=$$RUNS_DIR/challenge/derived/$(DS)/$(TRAIN) -p model_dir=$$RUNS_DIR/teams/baseline/$(TRAIN)/model

score: check-runs-dir
	$(call need,HOLDOUT,make score HOLDOUT=<holdout version>)
	$(RUN) --stage score --require-clean --notebook $(NB)/03_score.py -p holdout=$$RUNS_DIR/organizer/derived/$(DS)/$(HOLDOUT)

scratch: check-runs-dir
	@$(ENV) && d="$$RUNS_DIR/scratch/$$(date +%Y%m%d-%H%M%S)" && mkdir -p "$$d" && cp $(NB)/*.py "$$d"/ && echo "Scratch notebooks in $$d: open them in JupyterLab (right-click, Open With, Notebook)."

# The latest run of a stage: its folder and key lines.
summary: check-runs-dir
	$(call need,STAGE,make summary STAGE=derive (or baseline, score, smoke-score, ...))
	@$(ENV) && f=$$(ls -1d "$$RUNS_DIR"/runs/$(STAGE)/*/ 2>/dev/null | sort | tail -1) && test -n "$$f" && echo "$$f" && cat "$$f/summary.md"

# The whole pipeline on the lowest 50 diagnosed persons with Fitbit data, in RUNS_DIR/smoke/.
smoke: check-runs-dir
	@$(ENV) && ts=$$(date +%Y%m%d-%H%M%S) && S="$$RUNS_DIR/smoke" && ds=$(DS) && \
	run() { st=$$1; shift; python3 -m kit.notebooks --stage smoke-$$st "$$@" || { echo "SMOKE FAIL: $$st (see the [run] folder above)"; exit 1; }; } && \
	run derive --notebook $(NB)/01_derive.py -p side=train -p version=smoke-$$ts -p limit_persons=50 -p runs_dir="$$S" -p cutoff=$(CUTOFF) && \
	run derive-holdout --notebook $(NB)/01_derive.py -p side=holdout -p version=smoke-$$ts-holdout -p train_version=smoke-$$ts -p limit_persons=50 -p runs_dir="$$S" -p cutoff=$(CUTOFF) && \
	run baseline --notebook $(NB)/02_baseline_submission.py -p mode=train -p derived="$$S/challenge/derived/$$ds/smoke-$$ts" -p model_dir="$$S/teams/baseline/smoke-$$ts/model" && \
	run score --notebook $(NB)/03_score.py -p holdout="$$S/organizer/derived/$$ds/smoke-$$ts-holdout" -p model_dir="$$S/teams/baseline/smoke-$$ts/model" && \
	echo "SMOKE PASS"
