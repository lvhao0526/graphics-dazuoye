import json,struct,sys
def load(p):
    d=open(p,'rb').read(); off=12; js=None; bn=b''
    while off<len(d):
        ln,ty=struct.unpack_from('<II',d,off); off+=8
        c=d[off:off+ln]
        if ty==0x4E4F534A: js=json.loads(c)
        elif ty==0x004E4942: bn=c
        off+=ln
    return js,bn
NC={'SCALAR':1,'VEC3':3,'VEC4':4}
FMT={5126:'f'}
g,bn=load(sys.argv[1])
nodes=g['nodes']
for a in g['animations']:
    dur=0; hips=None
    for ch in a['channels']:
        s=a['samplers'][ch['sampler']]
        acc=g['accessors'][s['input']]; dur=max(dur,acc['max'][0])
        if ch['target']['path']=='translation' and 'Hips' in nodes[ch['target']['node']].get('name',''):
            o=g['accessors'][s['output']]
            hips=(o['min'],o['max'])
    h=''
    if hips: h=' hipsX[%.2f,%.2f] Y[%.2f,%.2f] Z[%.2f,%.2f]'%(hips[0][0],hips[1][0],hips[0][1],hips[1][1],hips[0][2],hips[1][2])
    print('%-12s %5.2fs%s'%(a['name'],dur,h))
