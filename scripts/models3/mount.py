"""Pad 2 launch mount: hollow truncated pyramid over an E-W flame trench. Local frame: ring centre, yaw -7.5.
South-face corners triangulated in f1..f700, west portal from the RGV photo, trench plan from the satellite."""
from kit import *
Z = 15.0; XW, XE = -10.4, 8.9; YS, YN = -12.9, 7.2; FS, FN = -18.8, 13.0; TS, TN = -7.6, 6.6   # deck edges, feet, tunnel walls
def build():
    K = Kit("GRP_mount"); K.frame((0,0,0), -7.5); rg = np.random.default_rng(1); up = V(0,0,1)
    # deck with ring hole
    n = 48; R = 5.25; ring = [(R*math.cos(2*math.pi*i/n), R*math.sin(2*math.pi*i/n)) for i in range(n)]
    def out(a):
        c, s = math.cos(a), math.sin(a); t = min((XE if c>0 else XW)/c if abs(c)>1e-6 else 1e9, (YN if s>0 else YS)/s if abs(s)>1e-6 else 1e9); return (c*t, s*t)
    an = sorted({2*math.pi*i/n for i in range(n)} | {math.atan2(y,x)%(2*math.pi) for x in (XW,XE) for y in (YS,YN)}); m = len(an)
    inn = [(R*math.cos(a),R*math.sin(a)) for a in an]; ou = [out(a) for a in an]
    v = [(*p,Z) for p in inn]+[(*p,Z) for p in ou]+[(*p,Z-2.2) for p in inn]+[(*p,Z-2.2) for p in ou]; f = []
    for i in range(m): j=(i+1)%m; f += [(i,i+m,j+m,j),(i+2*m,j+2*m,j+3*m,i+3*m),(i,j,j+2*m,i+2*m),(i+m,i+3*m,j+3*m,j+m)]
    K.mat("steelD").add(v,f)
    K.mat("rust")
    for a,b in (((XW,YS),(XE,YS)),((XE,YS),(XE,YN)),((XE,YN),(XW,YN)),((XW,YN),(XW,YS))): K.beam((*a,Z+.05),(*b,Z+.05),.5,.3)
    # hold-down ring: shell, flange, 20 clamps with hydraulic boxes
    K.mat("steelD"); K.lathe((0,0,Z-3),(0,0,Z+.45),[(0,5.3),(1,5.3)],64,False); K.lathe((0,0,Z+.45),(0,0,Z-3),[(0,4.95),(1,4.95)],64,False)
    K.lathe((0,0,Z+.45),(0,0,Z+.46),[(0,4.95),(0,5.75),(1,5.75)],64,False); K.lathe((0,0,Z),(0,0,Z+.45),[(0,6.0),(1,5.75)],64,False)
    for i in range(20):
        a = 2*math.pi*(i+.5)/20; e = V(math.cos(a),math.sin(a),0); t = V(-e[1],e[0],0)
        K.mat("dark").beam(e*5.9+up*(Z+.7),e*4.75+up*(Z+.85),.75,.6); K.mat("steelD").beam(e*5.45+up*(Z+.3),e*5.45+up*(Z+1.25),.45,.5); K.mat("steel").tube(e*6.3+t*.35+up*(Z+.3),e*5.3+t*.35+up*(Z+1.0),.09,6)
        if i%2: K.mat("white").pipe([e*7.0+up*(Z+.1),e*6.6+up*(Z+.55),e*5.8+up*(Z+.6)],.1,6)
    # south & north ribbed faces
    def sface(s, yt, yf):
        P = lambda x,z,o=0: (x, yt+(yf-yt)*(1-z/Z)+s*o, z)
        def pan(x0,x1,z0,z1,r,c,o,seed,mat="conc"):
            q = [P(x0,z0,o),P(x1,z0,o),P(x1,z1,o),P(x0,z1,o)]; K.mat(mat).panels(q if s<0 else [q[1],q[0],q[3],q[2]],r,c,.4,.05,.09,seed)
        K.mat("concD").add([P(XW,0,-.6),P(XE,0,-.6),P(XE,Z-.3,-.6),P(XW,Z-.3,-.6),P(XW,0,-1.6),P(XE,0,-1.6),P(XE,Z-.3,-1.6),P(XW,Z-.3,-1.6)],[(0,1,2,3),(7,6,5,4),(0,4,5,1),(3,2,6,7),(0,3,7,4),(1,5,6,2)])
        zs = 13.2
        pan(XW,XE,zs,Z-.1,1,3,.15,1)
        pan(-9.35,-6.55,0,zs,11,1,.35,2); pan(5.25,8.15,0,zs,11,1,.35,3); pan(-2.55,1.35,0,zs,11,1,.35,4)        # piers
        pan(-6.5,-2.6,4.2,zs,8,1,0,5); pan(1.4,5.2,4.2,zs,8,1,0,6)                                                   # recessed bays above doors
        pan(XW,-9.4,0,zs,20,1,.5,7,"concL"); pan(8.2,XE,0,zs,20,1,.5,8,"concL")                                     # corner quoins
        K.mat("rust")
        for x in (-6.52,-2.58,1.38,5.22): K.beam(P(x,.1,.1),P(x,zs,.1),.09)
        return P
    P = sface(-1,YS,FS); PN = sface(1,YN,FN)
    # doors in deep reveals with dark cheeks, hoods
    for x0,x1 in ((-6.45,-2.65),(1.45,5.15)):
        K.mat("dark").add([(x0,-15.7,0),(x1,-15.7,0),(x1,-15.7,4.3),(x0,-15.7,4.3)],[(0,1,2,3)]); K.box((x0-.05,-18.2,0),(x0+.03,-15.6,4.3))
        K.mat("white").slab([(x0+.35,-17.6,.1),(x1-.1,-17.6,.1),(x1-.1,-16.2,4.05),(x0+.35,-16.2,4.05)],.15); K.mat("steelD").beam((x0+.55,-17.3,1.6),(x0+.55,-17.2,1.95),.22); K.beam((x0,-16.1,4.2),(x1,-16.1,4.2),.3)
        K.mat("conc").box((x0,-16.8,4.15),(x1,-15.2,4.35))
    def hood(x0,x1,z0,z1,o,flare=0):
        a,b,c,d = P(x0-flare,z0,o),P(x1+flare,z0,o),P(x1,z1,.35),P(x0,z1,.35); e,g = P(x0-flare,z0,.1),P(x1+flare,z0,.1)
        K.mat("white").add([a,b,c,d,e,g],[(0,1,2,3),(0,3,4),(1,5,2)]); K.mat("black").add([a,b,g,e],[(0,1,2,3)])
    hood(-9.7,-6.7,4.4,6.9,1.25); hood(5.55,8.5,4.4,6.9,1.25); hood(-4.3,-3.3,13,15.1,1.1,.55); hood(2.3,3.2,13,15.1,1.1,.55)
    # wings: triangular panelled flanks from the deck corner to the trench legs
    for s,yt,yf,yl in ((-1,YS,FS,-9.6),(1,YN,FN,8.6)):
        for sx,xc,xf in ((-1,XW,-25.2),(1,XE,23.4)):
            A,B,C = V(xc,yt,Z), V(xc,yf,0), V(xf,yl,0); D = V(xc+sx*.6,yl if s<0 else yt+.2,Z); cols = 4; rows = 11
            N = unit(np.cross(B-A,C-A)); N *= np.sign(N[1]*s) or 1
            K.mat("concD").add([A,B,C,A-N*1.2,B-N*1.2,C-N*1.2],[(0,1,2),(5,4,3),(0,3,4,1),(1,4,5,2),(2,5,3,0)])
            for c in range(cols):
                e0,e1 = B+(C-B)*(c/cols+.006), B+(C-B)*((c+1)/cols-.006)
                for r in range(rows):                                # courses converge on the deck corner strip
                    lim = 1-.93*((c+.5)/cols)**1.1*0; t0,t1 = r/rows+.004,(r+1)/rows-.004; q = [e0+(A-e0)*t0,e1+(A-e1)*t0,e1+(A-e1)*t1,e0+(A-e0)*t1]
                    if (c+r)%5==0 or np.linalg.norm(q[1]-q[0])<.12: j=.02
                    else: j=.02+.13*rg.random()
                    q=[p+N*j for p in q]; K.mat("conc" if rg.random()<.75 else "tan").add(q+[p-N*.4 for p in q],[(0,1,2,3),(7,6,5,4),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)])
            # sloped leg along the tunnel edge: thick frame with rust capping
            y0,y1 = (yl,TS) if s<0 else (TN,yl); th = 1.7
            K.mat("conc").add([(xc,yt if s<0 else y0,Z-.1),(xf,y0,0),(xf+sx*1.2,y0,0),(xc+sx*1.0,yt if s<0 else y0,Z-.1),(xc,y1 if s<0 else max(yt,y1),Z-.1),(xf,y1,0),(xf+sx*1.2,y1,0),(xc+sx*1.0,y1 if s<0 else max(yt,y1),Z-.1)],[(0,1,2,3),(7,6,5,4),(0,4,5,1),(3,2,6,7),(0,3,7,4),(1,5,6,2)])
            K.mat("rust"); ye = y0 if s<0 else y1; K.beam((xc+sx*.9,yt if s<0 else max(yt,y1),Z),(xf+sx*1.2,ye,.1),.35)
            for i in range(9):
                t0,t1 = (i+.04)/9,(i+.96)/9; yo0 = yt if s<0 else max(yt,y1); yo1 = y0 if s<0 else y1; yi = y1 if s<0 else y0; Q = lambda t,k: V(xc+sx*1.0+(xf-xc+sx*.2)*t, (yo0+(yo1-yo0)*t)*(1-k)+yi*k, Z-.1-(Z-.1)*t)
                K.mat("concL" if i%2 else "conc"); q=[Q(t0,.06),Q(t0,.97),Q(t1,.97),Q(t1,.06)]; w=V(sx*.08,0,.08); K.add([p+w for p in q]+[p-w for p in q],[(0,1,2,3),(7,6,5,4),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)])
        # hatch on the south-east wing
    a = V(XE,YS,Z); c = V(23.4,-9.6,0); b = V(XE,FS,0); N = unit(np.cross(b-a,c-a)); N *= -np.sign(N[1]); q = [a+(b-a)*u+(c-a)*w+N*.3 for u,w in ((.17,.075),(.075,.17),(.02,.12),(.10,.03))]
    q = [V(10.0,-14.1,12.9)*0+x for x in q]; K.mat("white").add(q+[p-N*.5 for p in q],[(0,1,2,3),(7,6,5,4),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)])
    # tunnel walls following the slope, header walls, trench walls with black parapets
    for y,s in ((TS,-1),(TN,1)):
        y0,y1 = (y-1,y) if s<0 else (y,y+1); w = [(XW-.5,Z-2),(-25.5,0),(-42.3,0),(-42.3,-.8),(-13,-9.5),(12,-9.5),(38.6,-.8),(38.6,0),(23.8,0),(XE+.5,Z-2)]
        K.mat("concD").extr(w,y0,y1,"y")
        for a,b in ((-41.8,-25),(23.5,38.6)):
            K.mat("conc").box((a,y0-.1,0),(b,y1+.1,1.15)); K.mat("black").box((a-.1,y0-.25,1.15),(b+.1,y1+.25,1.5)); yo = y0-.3 if s<0 else y1+.02; K.box((a,yo,.25),(b,yo+.28,1.15))
        K.mat("concL")
        for x in np.arange(-9,9.5,3): K.box((x-.3,(y1 if s<0 else y0-.35),-9),(x+.3,(y1+.35 if s<0 else y0),Z-2.2))
    K.mat("concD").add([(-42.3,TS,-.3),(-13,TS,-9),(12,TS,-9),(38.6,TS,-.3),(-42.3,TN,-.3),(-13,TN,-9),(12,TN,-9),(38.6,TN,-.3)],[(0,1,5,4),(1,2,6,5),(2,3,7,6)])
    for sx,x in ((-1,XW-.6),(1,XE+.6)):
        K.mat("white").panels([(x,TN,8.0),(x,TS,8.0),(x,TS,Z-1.7),(x,TN,Z-1.7)] if sx<0 else [(x,TS,8.0),(x,TN,8.0),(x,TN,Z-1.7),(x,TS,Z-1.7)],1,4,.5,.03,.02,4)
        K.box((x-.3,TS,7.7),(x+.3,TN,8.05)); K.mat("rust").beam((x,TS,Z-1.5),(x,TN,Z-1.5),.6,.4); K.mat("steelD")
        for y in np.arange(TS+.5,TN,.95): K.beam((x-sx*.2,y,Z-1.6),(x+sx*.5,y,Z-1.1),.25)
        for y in (TS+.35,TN-.35): K.mat("white").box((x-.25,y-.3,-6),(x+.25,y+.3,8))
    # water-cooled flame deflector: two-sided ridge of close-packed pipes over a steel frame
    ap, ft, zb = 2.6, 10.5, -8.6
    K.mat("steelD").extr([(-ft,zb),(ft,zb),(.8,ap-.3),(-.8,ap-.3)],TS+.4,TN-.4,"y")
    K.mat("tan")
    for y in np.arange(TS+.7,TN-.4,.42): K.pipe([(-ft-.8,y,zb+.1),(-ft*.55,y,-2.95),(-1.4,y,ap-.4),(0,y,ap+.1),(1.4,y,ap-.4),(ft*.55,y,-2.95),(ft+.8,y,zb+.1)],.2,6,4)
    K.mat("rust").tube((0,TS+.3,ap+.4),(0,TN-.3,ap+.4),.4,12)
    for sx in (-1,1): K.tube((sx*(ft+.9),TS+.3,zb+.2),(sx*(ft+.9),TN-.3,zb+.2),.5,12)
    # deluge / purge umbilical housings: tall white hooded box (south) and the SE hood
    pr = [(-14.6,8.0),(-15.35,8.0),(-15.35,15.0),(-11.0,19.7),(-6.9,19.7),(-6.9,15.0),(-12.8,14.9)]
    K.mat("white").extr(pr,-2.6,1.05); K.mat("steelD").box((1.05,-12.6,15),(1.3,-7,19.4)); K.mat("tan").box((-2.45,-10.9,15),(.95,-6.75,19.85))
    K.mat("steelD"); K.beam((-.8,-15.4,15),(-.8,-15.4,15.1),3.65,.1); K.beam((-.8,-11,19.75),(-.8,-15.3,15.08),3.4,.05)
    K.mat("white").extr([(-12.2,15.0),(-8.6,18.4),(-7,18.2),(-7,15)],1.3,2.6)                                       # right-hand side hood
    K.mat("tan").box((5.7,-9.6,Z),(9.9,-3.1,19.35)); K.mat("concD").box((5.6,-9.7,19.3),(10,-3.0,19.55)); K.mat("concL").panels([(5.7,-9.65,Z),(9.9,-9.65,Z),(9.9,-9.65,19.3),(5.7,-9.65,19.3)],2,2,.1,.04,.03,3)
    K.mat("white").add([(9.9,-9.6,19.2),(9.9,-3.1,19.2),(14.7,-3.4,15.2),(14.7,-9.0,15.2),(9.9,-9.6,15),(9.9,-3.1,15),(12.6,-3.4,9.6),(12.6,-9.0,9.6),(14.7,-3.4,10.4),(14.7,-9.0,10.4)],[(0,3,2,1),(0,4,7,9,3),(1,2,8,6,5),(4,5,6,7),(0,1,5,4)])
    K.mat("dark").add([(14.72,-9.0,15.2),(14.72,-3.4,15.2),(14.72,-3.4,10.4),(14.72,-9.0,10.4)],[(0,1,2,3)]); K.mat("steelD").add([(9.95,-9.3,19.24),(14.6,-8.7,15.36),(14.6,-3.7,15.36),(9.95,-3.4,19.24)],[(0,1,2,3)])
    # BQD plumbing between the SE housing and the ring
    for i in range(5): K.mat("dark" if i%2 else "steel").pipe([(6.4,-8.4+i*.9,16.2+i*.35),(5.4,-7+i*.8,16.8+i*.3),(4.4,-5.4+i*.7,16.2+i*.5)],.17,8,4)
    K.mat("dark").cbox((5.2,-5.6,16.4),(1.0,1.6,2.0)); K.mat("steel").cbox((5.0,-7.2,17.2),(.8,.8,.9))
    # north-side services: pipes down the face, stairs, handrail
    for i in range(6): K.mat("white" if i%2 else "steelD").pipe([(-7+i*2.4,YN-1,Z+.3),(-7+i*2.4,YN+.5,Z+.4),(-7+i*2.4,FN+.4,.8),(-7+i*2.4,FN+4,.5)],.22+.05*(i%3),8)
    K.mat("steelD").rail([(XW+.2,YN-.2,Z+.2),(XE-.2,YN-.2,Z+.2)],1.1,.035,1.6)
    return K.done()
