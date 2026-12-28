"""Post hoc conditioning on separate bare-answer scores, outside the eight renderings."""
from r7_analysis import load,MS,get,save,np,pack,avg
def main():
    rows=[]
    for t in 'nb':
        d,y,W=load('panel7',MS,t)
        z=np.stack([get(d,f'{s}_{k}_{p}') for s in ('short','ground') for k in ('00','11') for p in ('end','front')],axis=2)
        bare=get(d,'bare')
        gap=np.abs(bare[...,0]-bare[...,1])
        low=gap<=np.median(gap,axis=1,keepdims=True)
        diff=z[...,0]-z[...,1]
        strict=(diff.min(-1)>0)|(diff.max(-1)<0)
        change=((z>0).all(2)!=(z>0).any(2)).any(-1)
        for tag,mask in [('lower',low),('upper',~low)]:
            for i,m in enumerate(MS+['pooled']):
                sel=[i] if i<4 else list(range(4))
                a=mask[sel];b=a&change[sel];c=b&strict[sel]
                r=dict(task=t,model=m,group=tag,n=a.sum(),changed=b.sum(),preserved=c.sum())
                for k,u,v in [('unstable',b,a),('conditional',c,b)]:
                    num=avg(W,u.sum(0));den=avg(W,v.sum(0))
                    if den[0]>0:pack(r,k,num[den>0]/den[den>0])
                    else:r[k]=r[k+'_lo']=r[k+'_hi']=''
                rows.append(r)
    save('gap',rows)
if __name__=='__main__':main()
