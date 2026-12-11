# Source for CPU analyses that need scikit-learn (E19 B_METHOD=boosting|forest):  source infer/env_analysis.sh
# Same module stack as infer/env.sh, but the analysis venv ($WORK/venvs/analysis: scikit-learn 1.8.0, joblib,
# threadpoolctl, cloudpickle from the wheelhouse; numpy/pandas/scipy from the scipy-stack module), so the
# vLLM venv is never changed. Built 9 Dec:  source infer/env.sh; deactivate; python -m venv $WORK/venvs/analysis;
#   source $WORK/venvs/analysis/bin/activate; pip install --no-index scikit-learn
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
deactivate
source "$WORK/venvs/analysis/bin/activate"
