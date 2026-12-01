set -e
cd /scratch/haobin4/metaself; source infer/env.sh >/dev/null 2>&1
( python -W ignore -m real.rubric_placebo > logs/n7/placebo_if.log 2>&1
  RUBRIC_DATASET=healthbench python -W ignore -m real.rubric_placebo > logs/n7/placebo_hb.log 2>&1
  python -W ignore -m real.rubric_control > logs/n7/control_if.log 2>&1
  RUBRIC_DATASET=healthbench python -W ignore -m real.rubric_control > logs/n7/control_hb.log 2>&1 ) &
( python -W ignore -m real.rubric_accuracy > logs/n7/acc_if.log 2>&1
  RUBRIC_DATASET=healthbench python -W ignore -m real.rubric_accuracy > logs/n7/acc_hb.log 2>&1 ) &
SECOND_CLEAN=1 python -W ignore -m real.rubric_mixture > logs/n7/mix_if_clean.log 2>&1 &
RUBRIC_DATASET=healthbench python -W ignore -m real.rubric_mixture > logs/n7/mix_hb.log 2>&1 &
wait
python -W ignore -m real.natural_scatter > logs/n7/scatter.log 2>&1
echo ALLDONE
