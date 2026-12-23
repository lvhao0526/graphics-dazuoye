#!/bin/bash
B="--set stage --expose 0.86 --rimk 0.8 --shadowtint 0.55 0.50 0.68"
M=models/Michelle_multi.glb
run(){ timeout 900 xvfb-run -a ./build/toon_player $M --fps 24 --size 960 $B "$@" >/dev/null 2>&1; echo "rc=$? $1"; }
rm -rf p81 p82 p83 p84 p85 p86
run -o p81 --anim-name X_idle     --dur 2.5 --start 0    --pos 0.4 0 0.2  --dist 4.4 --aimy 1.02 --aimz 0.2 --elev 2 --yaw 0  --follow 0.80 --followbone hips --zoom 1.0 --zoomend 0.94
run -o p82 --anim-name X_walk     --dur 2.5 --start 0    --pos -0.2 0 0.2 --dist 4.0 --aimy 1.20 --aimz 0.2 --elev 3 --yaw 12 --follow 0.90 --followbone hips --zoom 1.0 --zoomend 0.97
run -o p83 --anim-name SambaDance --dur 6.0 --start 0    --pos 0.4 0 0.2  --dist 4.4 --aimy 1.00 --aimz 0.2 --elev 2 --yaw 0  --follow 0.78 --followbone hips --zoom 1.0 --zoomend 0.92
run -o p84 --anim-name SambaDance --dur 6.0 --start 6.0  --pos -0.2 0 0.2 --dist 3.4 --aimy 1.18 --aimz 0.2 --elev 3 --yaw 8  --follow 0.92 --followbone hips --zoom 1.0 --zoomend 0.97
run -o p85 --anim-name SambaDance --dur 6.0 --start 12.0 --pos -0.2 0 0.2 --dist 3.2 --aimy 1.30 --aimz 0.2 --elev 2 --yaw 0  --follow 0.97 --followbone head --zoom 1.0 --zoomend 1.02
run -o p86 --anim-name X_agree    --dur 3.6 --start 0    --pos -0.2 0 0.2 --dist 3.8 --aimy 1.05 --aimz 0.2 --elev 3 --yaw -6 --follow 0.90 --followbone hips --zoom 1.0 --zoomend 1.06
echo PREVDONE
