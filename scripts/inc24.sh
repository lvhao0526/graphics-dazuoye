#!/bin/bash
# v24：去掉两段近乎静止的头尾，桑巴跳完直接淡出
set -e
OUT=${1:-成片.mp4}
rm -rf m82 m83 m84 m85 seq24 && mkdir -p m82 m83 m84 m85 seq24
./title.sh >/dev/null 2>&1
for m in "k82 m82" "k83 m83" "k84 m84" "k85 m85"; do set -- $m
  ffmpeg -y -loglevel error -framerate 24 -i $1/frame_%04d.png -vf scale=960:960:flags=lanczos -vsync 0 $2/frame_%04d.png
done
python3 -c "
import os,shutil
files=['t71/'+f for f in sorted(os.listdir('t71')) if f.startswith('title_')]
for d in ['k81','m82','m83','m84','m85']:
    files += [d+'/'+f for f in sorted(os.listdir(d)) if f.startswith('frame_')]
for i,f in enumerate(files,1): shutil.copyfile(f,'seq24/frame_%04d.png'%i)
print('total frames',len(files))"
N=$(ls seq24 | wc -l); FO=$(( N - 24 ))
ffmpeg -y -loglevel error -framerate 24 -i seq24/frame_%04d.png \
 -vf "fade=in:66:14,fade=out:$FO:24,format=yuv420p" -crf 18 "$OUT"
ffprobe -v error -show_entries format=duration,size -of csv=p=0 "$OUT"
