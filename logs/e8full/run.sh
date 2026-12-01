set -e
cd /scratch/haobin4/metaself; source infer/env.sh >/dev/null 2>&1
export SAMEPAIR_TAG=samepair3
python -W ignore -m analysis.samepair > logs/e8full/samepair.log 2>&1
python -W ignore -m analysis.samepair_slopes > logs/e8full/slopes.log 2>&1 &
python -W ignore -m analysis.samepair_accuracy > logs/e8full/accuracy.log 2>&1 &
python -W ignore -m analysis.samepair_yang > logs/e8full/yang.log 2>&1 &
python -W ignore logs/e8full/fix_slopes_pw.py > logs/e8full/fix_slopes.log 2>&1 &
wait
echo ALLDONE
