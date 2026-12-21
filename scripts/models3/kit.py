"""Mesh kit for the W3 models (metres, z up, origin = launch-ring axis on the ground, see scripts/w3_frame.py).
K = Kit("GRP_name"); K.mat("steel"); K.box(...); ...; K.done() -> one object per material under an empty."""
import math, bpy
import numpy as np
COL = dict(sand=(.55,.47,.37), pipeB=(.42,.36,.31), water=(.05,.10,.14), foam=(.85,.87,.88), conc=(.72,.68,.60), concD=(.47,.45,.41), concL=(.80,.77,.71), steel=(.72,.74,.76), steelD=(.36,.37,.39), white=(.88,.88,.87), black=(.055,.058,.065),
  dark=(.13,.135,.15), rust=(.30,.17,.12), frost=(.93,.95,.97), red=(.65,.06,.07), tan=(.66,.56,.43), grey=(.60,.61,.62), roof=(.34,.37,.40), pad=(.60,.58,.54),
  soil=(.42,.36,.28), grass=(.30,.33,.19), sea=(.06,.18,.28), beach=(.74,.69,.58), yellow=(.75,.55,.1), blue=(.12,.25,.5), glass=(.06,.08,.1), asphalt=(.38,.37,.36))
V = lambda *a: np.array(a, float)
def unit(v): return v / (np.linalg.norm(v) or 1)
class Kit:
    def __init__(s, name): s.name = name; s.d = {}; s.T = np.eye(4); s.mat("steel")
    def mat(s, m): s.cur = s.d.setdefault(m, [[], []]); return s
    def frame(s, o=(0,0,0), yaw=0):
        c, t = math.cos(math.radians(yaw)), math.sin(math.radians(yaw)); s.T = np.array([[c,-t,0,o[0]],[t,c,0,o[1]],[0,0,1,o[2]],[0,0,0,1.]]); return s
    def add(s, v, f):
        v = np.asarray(v, float) @ s.T[:3,:3].T + s.T[:3,3]; n = len(s.cur[0]); s.cur[0].extend(v.tolist()); s.cur[1].extend([tuple(i+n for i in q) for q in f])
    def hexa(s, p): s.add(p, [(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)])          # bottom 4 ccw, top 4 ccw
    def box(s, a, b):
        x0,y0,z0 = a; x1,y1,z1 = b; s.hexa([(x0,y0,z0),(x1,y0,z0),(x1,y1,z0),(x0,y1,z0),(x0,y0,z1),(x1,y0,z1),(x1,y1,z1),(x0,y1,z1)])
    def cbox(s, c, d): s.box([c[i]-d[i]/2 for i in range(3)], [c[i]+d[i]/2 for i in range(3)])
    def _fr(s, p, q, up=None):
        t = unit(q-p); u = V(0,0,1) if up is None else V(*up)
        if abs(t@u) > .99: u = V(0,1,0) if abs(t[1]) < .9 else V(1,0,0)
        a = unit(np.cross(t,u)); return t, a, np.cross(a,t)
    def beam(s, p, q, w=.3, h=None, up=None):
        p, q = V(*p), V(*q); h = h or w; t,a,b = s._fr(p,q,up); a = a*w/2; b = b*h/2
        s.hexa([p-a-b,p+a-b,p+a+b,p-a+b,q-a-b,q+a-b,q+a+b,q-a+b])
    def ibeam(s, p, q, w=.4, h=.6):
        p, q = V(*p), V(*q); t,a,b = s._fr(p,q); tf = h*.09
        s.beam(p+b*(h/2-tf/2),q+b*(h/2-tf/2),w,tf); s.beam(p-b*(h/2-tf/2),q-b*(h/2-tf/2),w,tf); s.beam(p,q,w*.12,h-2*tf)
    def tube(s, p, q, r, n=8, r2=None, cap=True): s.lathe(p, q, [(0,r),(1,r if r2 is None else r2)], n, cap)
    def lathe(s, p, q, prof, n=24, cap=True):
        """prof: (fraction along p->q, radius)"""
        p, q = V(*p), V(*q); t,a,b = s._fr(p,q); an = [2*math.pi*i/n for i in range(n)]; v = []; f = []
        for u, r in prof: v += [p+(q-p)*u+a*r*math.cos(k)+b*r*math.sin(k) for k in an]
        m = len(prof)
        for j in range(m-1): f += [(j*n+i, j*n+(i+1)%n, (j+1)*n+(i+1)%n, (j+1)*n+i) for i in range(n)]
        if cap: f += [tuple(range(n-1,-1,-1)), tuple((m-1)*n+i for i in range(n))]
        s.add(v, f)
    def tank(s, p, q, r, dome=.5, n=28):
        """capsule with 2:1-ish elliptical heads; p,q = extreme ends"""
        L = np.linalg.norm(V(*q)-V(*p)); d = r*dome/L; th = [i*math.pi/2/6 for i in range(7)]
        s.lathe(p, q, [(d*(1-math.sin(a)), max(r*math.cos(a),.02)) for a in th[::-1]] + [(1-d*(1-math.sin(a)), max(r*math.cos(a),.02)) for a in th], n)
    def pipe(s, pts, r, n=8, bend=2.2):
        """polyline pipe with rounded elbows"""
        P = [V(*p) for p in pts]; out = [P[0]]
        for a, b, c in zip(P, P[1:], P[2:]):
            la, lc = np.linalg.norm(a-b), np.linalg.norm(c-b); R = min(bend*r, .45*la, .45*lc); s0, s1 = b+unit(a-b)*R, b+unit(c-b)*R
            out += [s0*(1-t)**2+2*b*t*(1-t)+s1*t*t for t in (0,.33,.67,1)]
        out.append(P[-1]); v = []; f = []; a = None
        for i, p in enumerate(out):
            t = unit(out[min(i+1,len(out)-1)]-out[max(i-1,0)])
            if a is None: _, a, _ = s._fr(p, p+t)
            a = unit(a - t*(a@t)); b = np.cross(a, t); v += [p+(a*math.cos(2*math.pi*k/n)+b*math.sin(2*math.pi*k/n))*r for k in range(n)]
        for j in range(len(out)-1): f += [(j*n+i, (j+1)*n+i, (j+1)*n+(i+1)%n, j*n+(i+1)%n) for i in range(n)]
        s.add(v, f + [tuple(range(n)), tuple((len(out)-1)*n+i for i in range(n-1,-1,-1))])
    def prism(s, poly, z0, z1):
        n = len(poly); z0 = z0 if hasattr(z0,"__len__") else [z0]*n; z1 = z1 if hasattr(z1,"__len__") else [z1]*n
        s.add([(*p,z) for p,z in zip(poly,z0)]+[(*p,z) for p,z in zip(poly,z1)], [tuple(range(n-1,-1,-1)), tuple(range(n,2*n))]+[(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)])
    def extr(s, prof, a, b, axis="x"):
        """profile extruded along x (prof = y,z) or y (prof = x,z)"""
        n = len(prof); P = (lambda t: [(t,u,w) for u,w in prof]) if axis == "x" else (lambda t: [(u,t,w) for u,w in prof])
        s.add(P(a)+P(b), [tuple(range(n)), tuple(range(2*n-1,n-1,-1))]+[(i+n,(i+1)%n+n,(i+1)%n,i) for i in range(n)])
    def slab(s, q, t):
        """quad q (4 pts, ccw seen from outside) with thickness t inwards"""
        q = [V(*p) for p in q]; n = unit(np.cross(q[1]-q[0], q[3]-q[0])) if np.linalg.norm(q[3]-q[0]) > 1e-6 else unit(np.cross(q[1]-q[0], q[2]-q[0])); s.hexa([p-n*t for p in q]+q)
    def panels(s, q, rows, cols, t=.15, gap=.04, jit=.05, seed=0, stagger=False):
        """quad (bl,br,tr,tl from outside) covered by individual slabs"""
        rg = np.random.default_rng(seed); q = [V(*p) for p in q]
        P = lambda u, v: (q[0]*(1-u)+q[1]*u)*(1-v)+(q[3]*(1-u)+q[2]*u)*v
        n = unit(np.cross(q[1]-q[0], q[3]-q[0])); H = max(np.linalg.norm(q[3]-q[0]),.1)
        for j in range(rows):
            v0, v1 = j/rows+gap/H/2, (j+1)/rows-gap/H/2; W = np.linalg.norm(P(1,(v0+v1)/2)-P(0,(v0+v1)/2)); g = gap/max(W,.2)/2
            es = [i/cols for i in range(cols+1)]
            if stagger and j%2: es = [0]+[(i+.5)/cols for i in range(cols)]+[1]
            for a, b in zip(es, es[1:]):
                o = n*(rg.random()*jit); f = [P(a+g,v0)+o, P(b-g,v0)+o, P(b-g,v1)+o*.3, P(a+g,v1)+o*.3]; s.hexa([p-n*t for p in f]+f)
    def rail(s, pts, h=1.1, r=.035, post=1.8, mid=2):
        P = [V(*p) for p in pts]; up = V(0,0,1)
        for a, b in zip(P, P[1:]):
            L = np.linalg.norm(b-a); n = max(1, round(L/post))
            for k in range(1, mid+1): s.beam(a+up*h*k/mid, b+up*h*k/mid, r*2)
            for i in range(n+1): p = a+(b-a)*i/n; s.beam(p, p+up*h, r*2)
    def ladder(s, p, h, w=.5, d=(1,0)):
        p = V(*p); a = V(d[0],d[1],0)*w/2; up = V(0,0,1)
        s.beam(p-a,p-a+up*h,.07); s.beam(p+a,p+a+up*h,.07)
        for i in range(int(h/.4)): s.beam(p-a+up*.4*(i+.5), p+a+up*.4*(i+.5), .04)
    def stair(s, a, b, w=.9):
        a, b = V(*a), V(*b); d = unit(V(b[0]-a[0],b[1]-a[1],0)); n = V(-d[1],d[0],0)*w/2; m = max(2,int(abs(b[2]-a[2])/.25))
        for q in (-n,n): s.beam(a+q,b+q,.06,.28); s.beam(a+q+V(0,0,1),b+q+V(0,0,1),.06)
        for i in range(m): p = a+(b-a)*(i+.5)/m; s.beam(p-n,p+n,.26,.05)
    def truss(s, A, B, C, D, n, w=.35, wd=.22, plane=True):
        """box truss: 4 chords, each (start,end); A,B top (front,back) C,D bottom (front,back)"""
        L = [(V(*x[0]),V(*x[1])) for x in (A,B,C,D)]; at = lambda k,t: L[k][0]+(L[k][1]-L[k][0])*t
        for k in range(4): s.beam(*L[k], w)
        for i in range(n+1):
            t = i/n
            for a,b in ((0,2),(1,3),(0,1),(2,3)): s.beam(at(a,t),at(b,t),wd)
            if i < n:
                u = (i+1)/n; e = i%2
                for a,b in ((0,2),(1,3)): s.beam(at(a,t if e else u),at(b,u if e else t),wd)
                s.beam(at(0,t),at(1,u),wd*.8); s.beam(at(2,t),at(3,u),wd*.8)
    def rack(s, p, q, w, levels, bay=6, post=.35, pipes=5, rmax=.3, seed=0, pm=("dark","white"), brace=True):
        """pipe rack p->q (ground points), levels = beam heights; fills each level with pipes"""
        rg = np.random.default_rng(seed); p, q = V(*p), V(*q); d = unit(q-p); a = V(-d[1],d[0],0)*w/2; L = np.linalg.norm(q-p); n = max(1,round(L/bay)); up = V(0,0,1); m0 = s.cur
        for i in range(n+1):
            c = p+(q-p)*i/n
            for e in (-a,a): s.beam(c+e,c+e+up*(levels[-1]+.5),post)
            for z in levels: s.ibeam(c-a+up*z,c+a+up*z,post*.8,post)
            if brace and i < n and i%2 == 0:
                e = p+(q-p)*(i+1)/n
                for o in (-a,a): s.beam(c+o,e+o+up*levels[0],post*.45); s.beam(e+o,c+o+up*levels[0],post*.45)
        for z in levels:
            for e in (-a,a): s.beam(p+e+up*z,q+e+up*z,post*.7)
            x = -.9
            for k in range(pipes):
                r = rmax*(.45+.55*rg.random()); s.mat(pm[0] if rg.random()<.65 else pm[1]); o = a*(-.86+1.72*(k+.5)/pipes)+up*(z+post/2+r)
                t0, t1 = (0,1) if rg.random()<.7 else sorted(rg.random(2)*.9+.05); s.pipe([p+(q-p)*t0+o,p+(q-p)*t1+o],r,8)
                for t in np.arange(t0+.04,t1,.13):                       # flange pairs
                    if rg.random()<.5: c = p+(q-p)*t+o; s.mat("steelD"); s.tube(c-d*.08,c+d*.08,r*1.35,8)
                s.cur = m0
        s.cur = m0
    def done(s):
        root = bpy.data.objects.new(s.name, None); bpy.context.scene.collection.objects.link(root); nf = 0
        for m, (v, f) in s.d.items():
            if not v: continue
            me = bpy.data.meshes.new(s.name[4:]+"_"+m); me.from_pydata(v, [], f); me.validate()
            import bmesh; bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(me); bm.free()
            ma = bpy.data.materials.get(m) or bpy.data.materials.new(m); ma.diffuse_color = (*COL[m],1); ma.use_nodes = True
            b = ma.node_tree.nodes.get("Principled BSDF"); b.inputs["Base Color"].default_value = (*[c**1.9*.95 for c in COL[m]],1); b.inputs["Roughness"].default_value = .75
            me.materials.append(ma); me.shade_smooth(); me.set_sharp_from_angle(angle=math.radians(35))
            o = bpy.data.objects.new(me.name, me); o.color = (*COL[m],1); o.parent = root; bpy.context.scene.collection.objects.link(o); nf += len(f)
        print("BUILT %s faces %d" % (s.name, nf)); return root
