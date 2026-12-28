"""Compare CPU and GPU natural language judgments on the same paired inputs."""
from r7_analysis import np,load,MS,R,read,save,effect,robust,get
def main():
    d,y,W=load('natural7',MS,'n')
    gpu=[];check=[];out=[]
    for m,b in zip(MS,d):
        a=read(R/f'replica7_{m}_0_160.jsonl') if m!='q14' else b
        def ident(q):return [(r['ids'],r['digest']) for r in q]
        assert ident(a)==ident(b)
        assert len(a)==160 and all(len(r['scores'])==8 and r['device']=='cuda' for r in a)
        assert all(r['device']==('cuda' if m=='q14' else 'cpu') for r in b)
        gpu.append(a)
        if m=='q14':continue
        def scores(rows):return np.array([[r['scores'][k][0] for k in sorted(r['scores'])] for r in rows])
        x,z=scores(a),scores(b)
        assert np.isfinite(x).all()
        check.append(dict(model=m,n=x.size,sign_change=((x>0)!=(z>0)).sum(),mae=abs(x-z).mean(),max_delta=abs(x-z).max()))
    for keys in [['plain','answer','source_first','source_last'],['source_first','source_last']]:
        robust(out,MS,W,'n','four' if len(keys)==4 else 'swap',[get(gpu,k) for k in keys],y,[get(gpu,k,2) for k in keys])
    save('device_check',check);save('gpu_natural',out)
    rows=[]
    for tag,arr in [('original',d),('gpu',gpu)]:
        z=np.stack([get(arr,k) for k in ('plain','answer','source_first','source_last')],axis=2)
        a=z>0;flip=a.any(2)!=a.all(2)
        gap=z[...,0]-z[...,1]
        strict=(gap.min(2)>0)|(gap.max(2)<0)
        different=(z[...,0].min(2)>z[...,1].max(2))|(z[...,1].min(2)>z[...,0].max(2))
        rows.append(dict(device=tag,pairs=flip.any(2).size,changed=flip.any(2).sum(),
            passages=flip.any((0,2)).sum(),right_changed=flip[...,0].sum(),wrong_changed=flip[...,1].sum(),
            both_changed=flip.all(2).sum(),strict=strict.sum(),strict_when_changed=(strict&flip.any(2)).sum(),
            disjoint_when_changed=(different&flip.any(2)).sum(),right_lost=(a[:,:,3,0]&~a[:,:,2,0]).sum(),
            right_gained=(a[:,:,2,0]&~a[:,:,3,0]).sum()))
    save('natural_events',rows)
if __name__=='__main__':main()
