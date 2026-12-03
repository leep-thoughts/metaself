#!/bin/bash
cd /scratch/haobin4/metaself; source infer/env.sh >/dev/null 2>&1
SAMEPAIR_SOURCE=ifeval python -W ignore -m analysis.samepair > logs/n1/pairwise.log 2>&1 &
SECOND_CLEAN=1 MIX_PROMPTS=ifeval_pairwise python -W ignore -m analysis.rubric_mixture > logs/n1/rubric.log 2>&1 &
wait
echo ALLDONE
