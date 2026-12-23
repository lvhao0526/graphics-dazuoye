import json,struct,sys
def load(p):
    d=open(p,'rb').read()
    assert d[:4]==b'glTF'
    off=12; js=None
    while off<len(d):
        ln,ty=struct.unpack_from('<II',d,off); off+=8
        if ty==0x4E4F534A: js=json.loads(d[off:off+ln])
        off+=ln
    return js
for p in sys.argv[1:]:
    g=load(p)
    nodes=g.get('nodes',[])
    anims=[a.get('name','?') for a in g.get('animations',[])]
    skins=g.get('skins',[])
    print('==',p)
    print('  nodes',len(nodes),'skins',len(skins),'anims',len(anims))
    print('  anims:',anims[:8])
    if skins:
        joints=skins[0]['joints']
        names=[nodes[j].get('name','?') for j in joints]
        print('  joints',len(names))
        print('  first:',names[:6])
        print('  has mixamorig:',any('mixamorig' in n for n in names))
