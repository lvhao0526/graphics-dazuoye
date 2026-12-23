#!/bin/bash
# 片头 + 三镜合成一条成片：把四段帧并成连续序列，一次编码（避免二次压缩）
# 用法: ./inc.sh <输出名.mp4>   依赖 dan19.sh 已生成的 h71/h72/h73（1920²）
set -e
OUT=${1:-成片.mp4}
rm -rf t72 t73 seq && mkdir -p t72 t73 seq
./title.sh
for m in "h71 t71" "h72 t72" "h73 t73"; do set -- $m
  ffmpeg -y -loglevel error -framerate 24 -i $1/frame_%04d.png -vf scale=960:960:flags=lanczos -vsync 0 $2/frame_%04d.png
done
python3 -c "
import os,shutil
files=['t71/'+f for f in sorted(os.listdir('t71')) if f.startswith('title_')]
for d in ['t71','t72','t73']:
    files += [d+'/'+f for f in sorted(os.listdir(d)) if f.startswith('frame_')]
for i,f in enumerate(files,1): shutil.copyfile(f,'seq/frame_%04d.png'%i)
print('total frames',len(files))"
N=$(ls seq | wc -l); FO=$(( N - 24 ))
# 第 66 帧起 14 帧淡入接片头黑场；末尾 24 帧淡出
ffmpeg -y -loglevel error -framerate 24 -i seq/frame_%04d.png \
 -vf "fade=in:66:14,fade=out:$FO:24,format=yuv420p" -crf 18 "$OUT"
ffprobe -v error -show_entries format=duration,size -of csv=p=0 "$OUT"
