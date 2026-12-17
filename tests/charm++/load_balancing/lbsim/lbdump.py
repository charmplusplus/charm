#!/usr/bin/env python3
"""Parse a Charm++ +LBDump file (CentralLB::writeStatsMsgs layout) and summarise it.

Layouts:
  --layout recharm     : v3 or v4 header (v4 adds an int gpuLayout), LDStats without n_nodes,
                         LDObjData without position (non-GPU build, COMPRESS_LDB=1, no CPU timer)
  --layout pos         : as recharm but LDObjData carries std::vector<double> position
                         (charm diffusionlb branch 2024-10-14 .. 2025-10-16, Maya's 2024 centroid branch)
  --layout pos-nnodes  : as pos plus int n_nodes after n_migrateobjs (diffusionlb branch from 2025-10-17)
Exit status 0 when the whole file was consumed exactly.
"""
import struct, sys, argparse

class R:
    def __init__(s, b): s.b, s.o = b, 0
    def take(s, fmt):
        n = struct.calcsize(fmt)
        if s.o + n > len(s.b):
            raise EOFError("read past end at offset %d" % s.o)
        v = struct.unpack_from(fmt, s.b, s.o); s.o += n
        return v if len(v) > 1 else v[0]
    def i(s): return s.take('<i')
    def sz(s): return s.take('<Q')
    def d(s): return s.take('<d')
    def b1(s): return s.take('<B')

def parse(b, layout):
    r = R(b)
    magic = r.take('<16s')
    ver = r.i()
    gpu = None
    if ver > 3:
        gpu = r.i()
    nmsg = r.i()
    nmig = r.i()
    nnodes = r.i() if layout == 'pos-nnodes' else None
    nprocs = r.sz()
    if nprocs > 10**7: raise ValueError("implausible procs count %d" % nprocs)
    procs = []
    for _ in range(nprocs):
        tw, idle, bg, speed = r.d(), r.d(), r.d(), r.d()
        avail = r.b1(); nobj = r.i(); pe = r.i() if ver >= 2 else -1
        procs.append((tw, idle, bg, speed, avail, nobj, pe))
    nobj = r.sz()
    if nobj > 10**9: raise ValueError("implausible object count %d" % nobj)
    objs = []
    for _ in range(nobj):
        om, omh, oid, h = r.i(), r.i(), r.take('<Q'), r.i()
        wall = r.d()
        pos = []
        if layout in ('pos', 'pos-nnodes'):
            npos = r.sz()
            if npos > 16: raise ValueError("implausible position size %d" % npos)
            pos = [r.d() for _ in range(npos)]
        mig = r.b1(); asy = r.b1(); psz = r.take('<H')
        objs.append(dict(om=om, omh=omh, id=oid, h=h, wall=wall, pos=pos, mig=mig, asy=asy, psz=psz))
    nfrom = r.sz()
    if nfrom != nobj: raise ValueError("from_proc size %d != objects %d" % (nfrom, nobj))
    frm = [r.i() for _ in range(nfrom)]
    ncomm = r.sz()
    comm = []
    for _ in range(ncomm):
        src = r.i(); som, sid = r.i(), r.take('<Q')
        t = r.take('<b')
        if t == 1:
            dest = ('proc', r.i())
        elif t == 2:
            dom, did, dproc = r.i(), r.take('<Q'), r.i()
            dest = ('obj', (dom, did), dproc)
        elif t == 3:
            n = r.i(); dest = ('list', [(r.i(), r.take('<Q')) for _ in range(n)])
        else:
            raise ValueError("bad comm type %d at %d" % (t, r.o))
        msgs, nbytes = r.i(), r.i()
        comm.append((src, (som, sid), dest, msgs, nbytes))
    return dict(magic=magic, ver=ver, gpu=gpu, nmsg=nmsg, nmig=nmig, nnodes=nnodes, procs=procs, objs=objs,
                frm=frm, comm=comm, consumed=r.o, size=len(b))


def write_recharm(D, path, ver=3):
    """Write D in recharm layout (no position, no n_nodes); ver 4 adds gpuLayout=0."""
    out = bytearray()
    w = lambda fmt, *v: out.extend(struct.pack(fmt, *v))
    out.extend(D['magic']); w('<i', ver)
    if ver > 3: w('<i', 0)
    w('<i', D['nmsg']); w('<i', D['nmig']); w('<Q', len(D['procs']))
    for tw, idle, bg, speed, avail, nobj, pe in D['procs']:
        w('<dddd', tw, idle, bg, speed); w('<B', avail); w('<i', nobj); w('<i', pe)
    w('<Q', len(D['objs']))
    for o in D['objs']:
        w('<iiQi', o['om'], o['omh'], o['id'], o['h']); w('<d', o['wall'])
        w('<BBH', o['mig'], o['asy'], o['psz'])
    w('<Q', len(D['frm']))
    for p in D['frm']: w('<i', p)
    w('<Q', len(D['comm']))
    for src, (som, sid), dest, msgs, nb in D['comm']:
        w('<i', src); w('<iQ', som, sid)
        if dest[0] == 'proc': w('<b', 1); w('<i', dest[1])
        elif dest[0] == 'obj': w('<b', 2); w('<iQi', dest[1][0], dest[1][1], dest[2])
        else:
            w('<b', 3); w('<i', len(dest[1]))
            for a, b in dest[1]: w('<iQ', a, b)
        w('<ii', msgs, nb)
    open(path, 'wb').write(out)

def write_simjson(D, path):
    """JSON in the layout pgms lb_sim read_from_json() expects (one PE per node)."""
    import json
    P = max(D['frm']) + 1
    objd = {}
    for o, p in zip(D['objs'], D['frm']):
        objd[str(o['id'])] = dict(omHandle=o['om'], id=o['id'], migratable=bool(o['mig']),
                                  position=o['pos'], wallTime=o['wall'], oldpe=p, newpe=p)
    comm = {}
    for k, (src, (som, sid), dest, msgs, nb) in enumerate(D['comm']):
        if dest[0] != 'obj': continue
        comm[str(k)] = dict(src_proc=src, msg_size=nb, sender_obj=dict(omID=som, objID=sid),
                            receiver_obj=dict(omID=dest[1][0], objID=dest[1][1], type=2))
    json.dump(dict(n_nodes=P, n_procs=P, n_migratable=D['nmig'], objData=objd, commData=comm),
              open(path, 'w'))

def summary(D):
    P = max(D['frm']) + 1 if D['frm'] else 0
    load = [0.0] * P
    for o, p in zip(D['objs'], D['frm']):
        load[p] += o['wall']
    idx = {(o['om'], o['id']): k for k, o in enumerate(D['objs'])}
    cut = internal = 0; nobjmsg = other = 0
    for src, s, dest, msgs, nb in D['comm']:
        if src != -1 or dest[0] != 'obj':
            other += 1; continue
        nobjmsg += 1
        a, b = idx.get(s), idx.get(dest[1])
        if a is None or b is None: continue
        if D['frm'][a] == D['frm'][b]: internal += nb
        else: cut += nb
    posdim = sorted({len(o['pos']) for o in D['objs']})
    avg = sum(load) / P if P else 0
    print("version %d gpuLayout %s stats_msg_count %d n_migrateobjs %d n_nodes %s procs %d" %
          (D['ver'], D['gpu'], D['nmsg'], D['nmig'], D['nnodes'], len(D['procs'])))
    print("objects %d (PEs used %d), position dims %s, comm records %d (obj-to-obj %d, other %d)" %
          (len(D['objs']), P, posdim, len(D['comm']), nobjmsg, other))
    print("load: total %.6f max %.6f avg %.6f max/avg %.4f" % (sum(load), max(load), avg, max(load) / avg if avg else 0))
    print("bytes: internal %.3f MB, cut (cross-PE) %.3f MB" % (internal / 2**20, cut / 2**20))
    print("consumed %d of %d bytes" % (D['consumed'], D['size']))

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('file'); ap.add_argument('--layout', default='auto',
                    choices=['auto', 'recharm', 'pos', 'pos-nnodes'])
    ap.add_argument('--write-recharm'); ap.add_argument('--write-version', type=int, default=3)
    ap.add_argument('--write-json')
    a = ap.parse_args()
    b = open(a.file, 'rb').read()
    layouts = ['recharm', 'pos', 'pos-nnodes'] if a.layout == 'auto' else [a.layout]
    ok = False
    for L in layouts:
        try:
            D = parse(b, L)
        except Exception as e:
            print("layout %-10s: fails (%s)" % (L, e)); continue
        if D['consumed'] != D['size']:
            print("layout %-10s: parses but leaves %d bytes" % (L, D['size'] - D['consumed'])); continue
        print("layout %-10s: parses exactly" % L); summary(D); ok = True
        if a.write_recharm: write_recharm(D, a.write_recharm, a.write_version); print("wrote", a.write_recharm)
        if a.write_json: write_simjson(D, a.write_json); print("wrote", a.write_json)
    sys.exit(0 if ok else 1)
