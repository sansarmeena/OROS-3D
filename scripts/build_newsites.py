"""Cut the new test windows exactly as the 48 old ones (centre 120 x 120 m of a tile, same labels, slopes and file format).
A window counts only if it has ground and vegetation labels and at least 500 reference cells (1 m) on slopes >= 30 degrees; the first 4 that pass form the site.
Sites with fewer than 4 are dropped and the region's reserve site takes the place. Reserves are read only when needed. Eight sites are read at a time; the result does not depend on the order. No model is involved."""
import json,os,re,shutil,sys,time
import urllib.error,urllib.request
from multiprocessing import Pool,Semaphore
from pathlib import Path
import laspy,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tile_tools import download_tile_to_tmp,compute_slope_and_canopy_masks
H=Path(__file__).resolve().parent; OUT=Path(os.environ['NEWCACHE']); TMP=Path(os.environ['TMPDIR'])
rows=[json.loads(l) for l in open(H/'newsites.jsonl',encoding='utf-8')]; sites={}
for r in rows: sites.setdefault(r['site'],[]).append(r)
W=OUT/'work'; W.mkdir(parents=True,exist_ok=True); assert not (OUT/'cache_index.json').exists(),'already built'
SEM=Semaphore(2)   # shared by the workers (fork)
def cut(r):
    T=TMP/r['site']; T.mkdir(parents=True,exist_ok=True)
    k=waits=0
    while k<3:
        try:
            if 'geopf.fr' in r['url']:   # the French service limits requests: two downloads at a time, and wait when it says so
                with SEM: p=download_tile_to_tmp(r['url'],T); time.sleep(2)
            else: p=download_tile_to_tmp(r['url'],T)
            n=p.stat().st_size
            if n!=r['bytes']:   # a newer release may differ from our list: then the server's own size must match
                h=urllib.request.urlopen(urllib.request.Request(r['url'],method='HEAD',headers={'User-Agent':'research-prep'}),timeout=60).headers.get('Content-Length')
                if h is None or int(h)!=n: raise OSError(f"size {n}, server says {h}, list says {r['bytes']}")
            las=laspy.read(p); break
        except urllib.error.HTTPError as e:
            if e.code in(404,410): return None,'no longer offered'
            if e.code==429 and waits<60:
                waits+=1; w=e.headers.get('Retry-After') or ''; time.sleep(min(int(w),600) if w.isdigit() else 30+5*waits); continue
            print('retry',r['tile_id'],e.code,flush=True); k+=1; time.sleep(300)
        except Exception as e: print('retry',r['tile_id'],repr(e)[:200],flush=True); k+=1; time.sleep(300)
    else: raise RuntimeError('download failed three times: '+r['tile_id'])   # stop: a skipped tile would change the rule
    x,y,z=(np.asarray(v,dtype=np.float64) for v in(las.x,las.y,las.z)); cls=np.asarray(las.classification,dtype=np.uint8); p.unlink()
    cx,cy=(x.min()+x.max())/2,(y.min()+y.max())/2; w=(abs(x-cx)<=60)&(abs(y-cy)<=60); q=np.column_stack([x[w],y[w],z[w]]); c=cls[w]
    if len(q)<5000 or (c==2).sum()<500 or np.isin(c,[3,4,5]).sum()<500: return None,'too few points or labels'
    area=max(float(np.ptp(q[:,0])*np.ptp(q[:,1])),1.); ev=np.isin(c,[2,3,4,5]); g=(c==2); steep,can=compute_slope_and_canopy_masks(q); rel=(q-q.min(0)).astype(np.float32)
    s=ev&g&steep; cells=len(np.unique(np.floor(rel[s,:2]).astype(int),axis=0)) if s.any() else 0
    if len(q)/area<8: return None,'below 8 points/m2'
    if cells<500: return None,f'{cells} steep cells'
    return dict(xyz=rel,gt_g=g.astype(np.uint8),eval_mask=ev.astype(np.uint8),steep_m=steep.astype(np.uint8),under_can_m=can.astype(np.uint8)),dict(n_pts=len(q),density_ppm=round(len(q)/area,2),steep_cells=cells)
def site(a):
    s,T=a; got=[]; log=[]
    for r in sorted(T,key=lambda r:r['order']):
        d,info=cut(r); log.append(dict(site=s,tile=r['tile_id'],result=info)); print(s,r['tile_id'],info,flush=True)
        if d is not None: got.append((r,d,info))
        if len(got)==4: break
    return s,T[0]['catchment'],got,log
order=sorted(sites.items(),key=lambda a:(a[1][0]['catchment'],a[1][0]['reserve'],a[0]))
main=[a for a in order if not a[1][0]['reserve']]; done=[]
with Pool(8) as pool:
    done+=pool.map(site,main,chunksize=1); full={}
    for s,reg,got,l in done: full[reg]=full.get(reg,0)+(len(got)==4)
    done+=pool.map(site,[a for a in order if a[1][0]['reserve'] and full[a[1][0]['catchment']]<3],chunksize=1)
index=[]; byreg={}; log=[]
for s,reg,got,l in done:
    log+=l
    if byreg.get(reg,0)>=3: continue
    if len(got)<4: print('DROPPED',s,len(got),flush=True); continue
    byreg[reg]=byreg.get(reg,0)+1
    for r,d,info in got:
        i=len(index)+1; name=f"tile_{i:03d}_{s}_{re.sub(r'[^A-Za-z0-9._-]+','_',r['tile_id'])[:40]}.npz"; np.savez_compressed(OUT/name,**d)
        index.append(dict(idx=i,npz=name,catchment_id=s,region=reg,domain_type='new_site',tile_id=r['tile_id'],label_scheme='ASPRS_2_vs_345',**info))
(OUT/'selection_log.json').write_text(json.dumps(log,indent=1)); print('sites per region',byreg,'windows',len(index),flush=True)
if len(index)<72: raise SystemExit('fewer than 18 sites: stop and tell the author before scoring')
t=OUT/'cache_index.json.tmp'; t.write_text(json.dumps(dict(n_tiles=len(index),tiles=index),indent=2)); os.replace(t,OUT/'cache_index.json')
shutil.rmtree(W,ignore_errors=True)
