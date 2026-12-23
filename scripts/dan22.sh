#!/bin/bash
B="--set stage --expose 0.86 --rimk 0.8 --shadowtint 0.55 0.50 0.68"
run(){ timeout 900 xvfb-run -a ./build/toon_player models/Michelle.glb --fps 24 --size 1920 --anim-name SambaDance $B "$@"; echo "rc=$? $2"; }
rm -rf h71 h72 h73
run -o h71 --dur 4 --start 0    --pos 0.4 0 0.2  --dist 5.0 --aimy 1.02 --aimz 0.2 --elev 2 --yaw 0 --follow 0.4 --followbone hips --zoom 1.0 --zoomend 0.90
run -o h72 --dur 4 --start 9.4  --pos -0.2 0 0.2 --dist 2.8 --aimy 1.05 --aimz 0.2 --elev 3 --yaw 8 --follow 0.45 --followbone hips --zoom 1.0 --zoomend 0.96
run -o h73 --dur 4 --start 13.4 --pos -0.2 0 0.2 --dist 2.5 --aimy 1.25 --aimz 0.2 --aimx -0.25 --elev 2 --yaw 0 --follow 0.9 --followbone head --zoom 1.0 --zoomend 0.95
for d in h71 h72 h73; do
  ffmpeg -y -loglevel error -framerate 24 -i $d/frame_%04d.png -vf "scale=960:960:flags=lanczos" -crf 18 -pix_fmt yuv420p $d.mp4
done
echo "file 'h71.mp4'
file 'h72.mp4'
file 'h73.mp4'" > list22.txt
ffmpeg -y -loglevel error -f concat -safe 0 -i list22.txt -c copy raw22.mp4
ffmpeg -y -loglevel error -i raw22.mp4 -vf "fade=in:0:17,fade=out:271:24,format=yuv420p" -crf 18 桑巴女孩_v22.mp4
echo ALLDONE
