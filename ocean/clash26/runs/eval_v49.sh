#!/bin/bash
# N6 evaluation on the pod (after training): h2h with OpenMP, N4/N5/N6 on the same seeds.
cd /workspace/v45
B=/workspace/v45/base; O=/workspace/eval_v49; mkdir -p $O
N6=$(ls -t /workspace/v45/checkpoints/clash26/v49_N6/*.bin | head -1)
cp "$N6" $B/N6_final_v46.bin; N6=$B/N6_final_v46.bin
gcc -O3 -march=native -ffast-math -fopenmp -w -DPUFFER_CLASH26 -Iocean/clash26 -Isrc \
  -Iraylib-5.5_linux_amd64/include deploy/clash26/h2h.c raylib-5.5_linux_amd64/lib/libraylib.a \
  -lGL -lX11 -lm -lpthread -ldl -o /workspace/h2h || { echo BUILD_FAIL; exit 1; }
export OMP_NUM_THREADS=16
H=/workspace/h2h; N0=$B/N0_final_v46.bin; N4=$B/N4_final_v46.bin; N5=$B/N5_final_v46.bin
T='Royal Giant,Goblin Gia,Giant,Golem,Balloon,Elite Barb,Mega Knigh,Hog Rider'
H2H_DRILL=1 H2H_ONLY="$T" $H 120 $N0 $N6 > $O/tanks_N6.txt
H2H_MIRROR=1 $H 1000 $N4 $N6 > $O/mirror_N6_vs_N4.txt
H2H_MIRROR=1 $H 1000 $N5 $N6 > $O/mirror_N6_vs_N5.txt
H2H_MIRROR=1 $H 1000 $N4 $N5 > $O/mirror_N5_vs_N4.txt
$H 1000 $N0 $N4 $N5 $N6 > $O/gary_vs_N0.txt
H2H_SCEN=1 $H 500 $N0 $N4 $N5 $N6 > $O/k1def.txt
H2H_SCEN=1 H2H_ATTACK=1 $H 500 $N0 $N4 $N5 $N6 > $O/k1att.txt
echo EVAL_DONE > $O/DONE
