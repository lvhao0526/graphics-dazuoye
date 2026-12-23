#!/bin/bash
# 片头 + 六镜合成：并成一条连续序列，一次编码
set -e
OUT=${1:-成片.mp4}
rm -rf n82 n83 n84 n85 n86 seq23 && mkdir -p n82 n83 n84 n85 n86 seq23
./title.sh >/dev/null 2>&1
for m in "k82 n82" "k83 n83" "k84 n84" "k85 n85" "k86 n86"; do set -- $m
  ffmpeg -y -loglevel error -framerate 24 -i $1/frame_%04d.png -vf scale=960:960:flags=lanczos -vsync 0 $2/frame_%04d.png
done
python3 -c "
import os,shutil
files=['t71/'+f for f in sorted(os.listdir('t71')) if f.startswith('title_')]
for d in ['k81','n82','n83','n84','n85','n86']:
    files += [d+'/'+f for f in sorted(os.listdir(d)) if f.startswith('frame_')]
for i,f in enumerate(files,1): shutil.copyfile(f,'seq23/frame_%04d.png'%i)
print('total frames',len(files))"
N=$(ls seq23 | wc -l); FO=$(( N - 24 ))
ffmpeg -y -loglevel error -framerate 24 -i seq23/frame_%04d.png \
 -vf "fade=in:66:14,fade=out:$FO:24,format=yuv420p" -crf 18 "$OUT"
ffprobe -v error -show_entries format=duration,size -of csv=p=0 "$OUT"
