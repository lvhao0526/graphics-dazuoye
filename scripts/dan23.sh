#!/bin/bash
# v24：站定 1.2s → 上台 → 三段主舞，五镜硬切（谢幕镜被砍，见下方注释）
B="--set stage --expose 0.86 --rimk 0.8 --shadowtint 0.55 0.50 0.68"
M=models/Michelle_multi.glb
run(){ timeout 1500 xvfb-run -a ./build/toon_player $M --fps 24 --size 1920 $B "$@" >/dev/null 2>&1; echo "rc=$? $1"; }
rm -rf k81 k82 k83 k84 k85
run -o k81 --anim-name X_idle     --dur 1.2 --start 0    --pos 0.4 0 0.2  --dist 4.0 --aimy 1.02 --aimz 0.2 --elev 2 --yaw 0  --follow 0.80 --followbone hips --zoom 1.0 --zoomend 0.94
run -o k82 --anim-name X_walk     --dur 2.5 --start 0    --pos -0.2 0 0.2 --dist 3.9 --aimy 1.20 --aimz 0.2 --elev 3 --yaw 12 --follow 0.90 --followbone hips --zoom 1.0 --zoomend 0.97
run -o k83 --anim-name SambaDance --dur 6.0 --start 0    --pos 0.4 0 0.2  --dist 4.2 --aimy 1.00 --aimz 0.2 --elev 2 --yaw 0  --follow 0.78 --followbone hips --zoom 1.0 --zoomend 0.92
run -o k84 --anim-name SambaDance --dur 6.0 --start 6.0  --pos -0.2 0 0.2 --dist 3.7 --aimy 1.18 --aimz 0.2 --elev 3 --yaw 8  --follow 0.92 --followbone hips --zoom 1.0 --zoomend 0.97
run -o k85 --anim-name SambaDance --dur 6.0 --start 12.0 --pos -0.2 0 0.2 --dist 3.4 --aimy 1.26 --aimz 0.2 --elev 2 --yaw 0  --follow 0.95 --followbone hips --zoom 1.0 --zoomend 1.02
# 谢幕镜已废：X_agree 幅度太小，3.6 秒里运动量只有桑巴段的 1/11，整段近乎静止
# run -o k86 --anim-name X_agree --dur 3.6 --start 0 --pos -0.2 0 0.2 --dist 3.4 --aimy 1.05 --aimz 0.2 --elev 3 --yaw -6 --follow 0.90 --followbone hips --zoom 1.0 --zoomend 1.06
echo SHOTSDONE
