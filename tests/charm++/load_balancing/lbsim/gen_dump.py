#!/usr/bin/env python3
"""Synthetic +LBDump in recharm layout (format 3 or 4) for lbsim tests.

  gen_dump.py nx ny nodes out.dat [--map chain|block] [--load uniform|step|disc] [--factor F]
              [--bytes B] [--version 3|4] [--json out.json]

An nx x ny grid of objects (id = i*ny + j), four-point communication, B bytes per edge.
--map chain : node = j * nodes // ny (strips along y; the node graph is a line)
--map block : px x py blocks (px = largest divisor of nodes not above sqrt(nodes))
--load step : weight F for j < ny/2, 1 otherwise (first half of a chain F times heavier)
--load disc : weight F inside a disc of radius 0.22*min(nx,ny) centred at (0.3nx, 0.3ny)
--map-json  : the object->node map of phase 0 of an lbsim.json (lbsim's METIS start), so the
              dump and lbsim start from the same placement
--userdata-centroid : every object carries 12 bytes of LB user data, its centroid (i, j, 0) as
              three floats, as a CMK_LB_USER_DATA build writes ChaNGa's TaggedVector3D
--disc-centre CX CY : the disc's centre as fractions of nx, ny (default 0.3 0.3)
"""
import argparse, math, struct, json

ap = argparse.ArgumentParser()
ap.add_argument('nx', type=int); ap.add_argument('ny', type=int); ap.add_argument('nodes', type=int)
ap.add_argument('out'); ap.add_argument('--map', default='block', choices=['chain', 'block'])
ap.add_argument('--load', default='uniform', choices=['uniform', 'step', 'disc'])
ap.add_argument('--factor', type=float, default=2.0); ap.add_argument('--bytes', type=int, default=4096)
ap.add_argument('--version', type=int, default=3); ap.add_argument('--json')
ap.add_argument('--unit', type=float, default=1e-3, help='seconds per unit of weight')
ap.add_argument('--map-json', help='take the object->node map from phase 0 of an lbsim.json')
ap.add_argument('--json-nocomm', action='store_true', help='omit commData from --json output')
ap.add_argument('--userdata-centroid', action='store_true')
ap.add_argument('--disc-centre', type=float, nargs=2, default=[0.3, 0.3])
a = ap.parse_args()
nx, ny, P = a.nx, a.ny, a.nodes
N = nx * ny
oid = lambda i, j: i * ny + j
if a.map == 'chain':
    node = lambda i, j: j * P // ny
else:
    px = int(math.isqrt(P))
    while px > 1 and P % px: px -= 1
    py = P // px
    node = lambda i, j: (i * px // nx) * py + (j * py // ny)
def weight(i, j):
    if a.load == 'step': return a.factor if j < ny // 2 else 1.0
    if a.load == 'disc':
        cx, cy, r = nx * a.disc_centre[0], ny * a.disc_centre[1], 0.22 * min(nx, ny)
        return a.factor if (i - cx) ** 2 + (j - cy) ** 2 <= r * r else 1.0
    return 1.0
own = [0] * N; w = [0.0] * N
if a.map_json:
    _m = json.load(open(a.map_json))['phases'][0]['map']
    assert len(_m) == N, "map length %d != %d objects" % (len(_m), N)
    node = lambda i, j: _m[oid(i, j)]
for i in range(nx):
    for j in range(ny):
        own[oid(i, j)] = node(i, j); w[oid(i, j)] = weight(i, j) * a.unit
out = bytearray()
W = lambda fmt, *v: out.extend(struct.pack(fmt, *v))
out.extend(bytes([0x10, 0xea, 0xbd, 0xf9, 1, 1, 2, 4, 8, 16, 1, 4, 8, 1, 1, 8]))  # machineInfo (arm64/x86_64 LE)
W('<i', a.version)
if a.version > 3: W('<i', 0)
W('<i', P); W('<i', N); W('<Q', P)
pl = [0.0] * P; pn = [0] * P
for k in range(N): pl[own[k]] += w[k]; pn[own[k]] += 1
for p in range(P):
    W('<dddd', pl[p], 0.0, 0.0, 1.0); W('<B', 1); W('<i', pn[p]); W('<i', p)
W('<Q', N)
for k in range(N):
    W('<iiQi', 10, 0, k, k); W('<d', w[k]); W('<BB', 1, 0)
    if a.userdata_centroid: W('<Q', 12); W('<fff', float(k // ny), float(k % ny), 0.0)
    W('<H', 0)
W('<Q', N)
for k in range(N): W('<i', own[k])
edges = []
for i in range(nx):
    for j in range(ny):
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ii, jj = i + di, j + dj
            if 0 <= ii < nx and 0 <= jj < ny: edges.append((oid(i, j), oid(ii, jj)))
W('<Q', len(edges))
for s, d in edges:
    W('<i', -1); W('<iQ', 10, s); W('<b', 2); W('<iQi', 10, d, own[d]); W('<ii', 1, a.bytes)
open(a.out, 'wb').write(out)
mx, avg = max(pl), sum(pl) / P
print("wrote %s: %d objects, %d nodes, %d edges, max/avg %.3f" % (a.out, N, P, len(edges), mx / avg))
if a.json:
    objd = {str(k): dict(omHandle=10, id=k, migratable=True, position=[float(k // ny), float(k % ny), 0.0],
                         wallTime=w[k], oldpe=own[k], newpe=own[k]) for k in range(N)}
    comm = {} if a.json_nocomm else {str(n): dict(src_proc=-1, msg_size=a.bytes, sender_obj=dict(omID=10, objID=s),
                         receiver_obj=dict(omID=10, objID=d, type=2)) for n, (s, d) in enumerate(edges)}
    json.dump(dict(n_nodes=P, n_procs=P, n_migratable=N, objData=objd, commData=comm), open(a.json, 'w'))
    print("wrote", a.json)
