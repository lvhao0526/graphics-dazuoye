import json, struct, sys

def load(p):
    d = open(p,'rb').read()
    off, js, bn = 12, None, b''
    while off < len(d):
        ln, ty = struct.unpack_from('<II', d, off); off += 8
        chunk = d[off:off+ln]
        if ty == 0x4E4F534A: js = json.loads(chunk)
        elif ty == 0x004E4942: bn = chunk
        off += ln
    return js, bn

NC = {'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}
FMT = {5126:'f',5123:'H',5125:'I',5121:'B',5122:'h',5120:'b'}

def read_acc(g, bn, ai):
    a = g['accessors'][ai]; bv = g['bufferViews'][a['bufferView']]
    base = bv.get('byteOffset',0) + a.get('byteOffset',0)
    n = NC[a['type']]; f = FMT[a['componentType']]; sz = struct.calcsize(f)
    stride = bv.get('byteStride') or n*sz
    return [struct.unpack_from('<'+f*n, bn, base+i*stride) for i in range(a['count'])]

def qmul(a, b):
    ax,ay,az,aw = a; bx,by,bz,bw = b
    return (aw*bx+ax*bw+ay*bz-az*by,
            aw*by-ax*bz+ay*bw+az*bx,
            aw*bz+ax*by-ay*bx+az*bw,
            aw*bw-ax*bx-ay*by-az*bz)

def qconj(q): return (-q[0], -q[1], -q[2], q[3])

def qrot(q, v):
    """用单位四元数旋转向量"""
    x,y,z,w = q; vx,vy,vz = v
    tx = 2*(y*vz - z*vy); ty = 2*(z*vx - x*vz); tz = 2*(x*vy - y*vx)
    return (vx + w*tx + (y*tz - z*ty),
            vy + w*ty + (z*tx - x*tz),
            vz + w*tz + (x*ty - y*tx))

def rest_rot(node):
    r = node.get('rotation')
    return tuple(r) if r else (0.0, 0.0, 0.0, 1.0)

def rest_trans(node):
    t = node.get('translation')
    return tuple(t) if t else (0.0, 0.0, 0.0)

def main(dst, srcs):
    ms, mb = load(dst)
    buf = bytearray(mb)
    while len(buf) % 4: buf.append(0)
    ms.setdefault('bufferViews', []); ms.setdefault('accessors', []); ms.setdefault('animations', [])
    names = {n.get('name'): i for i, n in enumerate(ms['nodes'])}

    def add(rows, n, typ):
        data = b''.join(struct.pack('<'+'f'*n, *r) for r in rows)
        off = len(buf); buf.extend(data)
        while len(buf) % 4: buf.append(0)
        ms['bufferViews'].append({'buffer':0,'byteOffset':off,'byteLength':len(data)})
        ms['accessors'].append({'bufferView':len(ms['bufferViews'])-1,'componentType':5126,
            'count':len(rows),'type':typ,
            'min':[min(r[i] for r in rows) for i in range(n)],
            'max':[max(r[i] for r in rows) for i in range(n)]})
        return len(ms['accessors'])-1

    for src, prefix in srcs:
        xs, xb = load(src)
        for anim in xs.get('animations', []):
            samplers, channels, missed = [], [], 0
            for ch in anim['channels']:
                sn = xs['nodes'][ch['target']['node']]
                nm = sn.get('name'); mi = names.get(nm)
                if mi is None: missed += 1; continue
                path = ch['target']['path']
                if path not in ('translation', 'rotation'): continue
                s = anim['samplers'][ch['sampler']]
                it = read_acc(xs, xb, s['input']); ot = read_acc(xs, xb, s['output'])
                dn = ms['nodes'][mi]

                if path == 'rotation':
                    # 关键：动画给的旋转是相对“源骨架 rest”的，直接搬会带着 90° 朝向差。
                    # 先消掉源 rest，再乘目标 rest：q = rest_dst * rest_src^-1 * q_anim
                    qs = rest_rot(sn); qd = rest_rot(dn)
                    fix = qmul(qd, qconj(qs))
                    ot = [qmul(fix, q) for q in ot]
                    if not channels or True:
                        pass
                    out = add(ot, 4, 'VEC4')
                else:
                    # 位移只取 Hips，且只取“相对 rest 的增量”，再转到目标局部坐标系
                    if 'Hips' not in (nm or ''): continue
                    ts = rest_trans(sn); td = rest_trans(dn)
                    qd = rest_rot(dn)
                    t0 = ot[0]   # 以该动画首帧为原点：不同动画的 hips 绝对高度不一样，
                                 # 直接用 rest 当基准会让 walk 整个抬高 15cm，人浮在半空
                    ot = [tuple(td[i] + qrot(qconj(qd), tuple(o[i]-t0[i] for i in range(3)))[i]
                                for i in range(3)) for o in ot]
                    out = add(ot, 3, 'VEC3')

                samplers.append({'input':add(it,1,'SCALAR'),'output':out,
                                 'interpolation':s.get('interpolation','LINEAR')})
                channels.append({'sampler':len(samplers)-1,'target':{'node':mi,'path':path}})
            if not channels: continue
            name = prefix + anim.get('name','anim')
            ms['animations'].append({'name':name,'samplers':samplers,'channels':channels})
            print(f'  + {name:<18} ch={len(channels):<4} missed={missed}')

    ms['buffers'] = [{'byteLength':len(buf)}]
    js = json.dumps(ms, separators=(',',':')).encode()
    while len(js) % 4: js += b' '
    while len(buf) % 4: buf.append(0)
    total = 12 + 8 + len(js) + 8 + len(buf)
    out = struct.pack('<III', 0x46546C67, 2, total)
    out += struct.pack('<II', len(js), 0x4E4F534A) + js
    out += struct.pack('<II', len(buf), 0x004E4942) + bytes(buf)
    dst_out = dst.replace('.glb','_multi.glb')
    open(dst_out,'wb').write(out)
    print('written', dst_out, len(out))

main(sys.argv[1], [(a, b) for a, b in (x.split(':') for x in sys.argv[2:])])
