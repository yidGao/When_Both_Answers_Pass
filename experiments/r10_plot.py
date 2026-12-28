"""A vector event matrix and signed-dose curves at the ACL two-column width."""
from r10_check import table
from pathlib import Path
def main():
    q=[x for x in table('confusion') if x['frame']=='route10']
    groups={r['group']:r for r in table('groups')}
    tex=[r'\begin{figure*}[t]',r'\centering',r'\definecolor{ctr}{HTML}{125C93}',r'\definecolor{gap}{HTML}{783997}',
         r'\definecolor{slate}{HTML}{152F47}',r'\definecolor{gridline}{HTML}{B6C5D1}',
         r'\begin{tikzpicture}[x=1bp,y=-1bp,every node/.style={inner sep=0pt,text=slate,font=\fontsize{9}{10.4}\selectfont}]']
    def txt(x,y,text,style=''):
        tex.append(r'\node[%s] at (%.3f,%.3f) {%s};'%(style,x,y,text))
    def segment(points,style='gridline,line width=.4pt'):
        tex.append(r'\draw[%s] '%style+' -- '.join('(%.4f,%.4f)'%p for p in points)+';')
    def dot(x,y,c):
        if c=='ctr':tex.append(r'\fill[ctr,draw=white,line width=.4pt] (%.4f,%.4f) circle[radius=2.65bp];'%(x,y))
        else:tex.append(r'\fill[gap,draw=white,line width=.4pt] (%.4f,%.4f) rectangle ++(4.6,4.6);'%(x-2.3,y-2.3))
    txt(0,6,r'\textbf{A\quad Which intervention reproduced the switch?}','anchor=west,font=\\small')
    txt(235,6,r'\textbf{B\quad Reproduction rate by intervention strength}','anchor=west,font=\\small')
    segment([(223,1),(223,143)])
    txt(0,28,'Output test','anchor=west')
    for j,v in enumerate(['S only','C only','Both','Neither']):txt(77.5+38*j,28,v)
    for i,key in enumerate(['center','gap','either','joint']):
        v=next(t for t in q if t['group']==key)
        y=47+22*i
        txt(0,y,['Center only','Gap only','Either','Both needed'][i],'anchor=west')
        n=int(groups[key]['n'])
        for j,k in enumerate(['s_only','c_only','both','neither']):
            count=int(v[k]);x=77.5+38*j
            pc=round(8+89*count/n)
            tex.append(r'\path[fill=marine!%d,rounded corners=1.6bp] (%.3f,%.3f) rectangle ++(36,20);'%(pc,x-18,y-10))
            txt(x,y,str(count),('text=white,' if pc>52 else '')+r'font=\small'+(r'\bfseries' if i==j else ''))
    txt(0,137,r'Each cell counts judge--question pairs.','anchor=west')
    for j,k in enumerate(['center','gap']):
        v=groups[k];n=int(v['n'])
        left=255+106*j
        txt(left+36,26,(r'Center only' if not j else r'Gap only')+r' ($n=%d$)'%n)
        for y in [0,50,100]:
            yp=110-.72*y
            segment([(left-1,yp),(left+73,yp)],'gridline,line width=.42pt'+(',dashed' if y==50 else ''))
            if not j:txt(left-4,yp,str(y)+r'\%','anchor=east')
        for x,s in [(0,'-1'),(36,'0'),(54,'0.5'),(72,'1')]:
            txt(left+x,119,'$'+s+'$')
        for name,c in [('contrast','gap'),('shared','ctr')]:
            a=[int(v['minus_'+name]),0,int(v['half_'+name]),int(v[name])]
            p=[(left+x,110-72.0*y/n) for x,y in zip([0,36,54,72],a)]
            segment(p,c+',line width=1.3pt'+(',densely dashed' if name=='contrast' else ''))
            for x,y in p:dot(x,y,c)
            txt(p[-1][0]+4,p[-1][1],str(a[-1]),'anchor=west,text='+c+r',font=\small\bfseries')
    for x,desc,c in [(248,'Shared (S)','ctr'),(347,'Contrast (C)','gap')]:
        segment([(x,137),(x+16,137)],c+',line width=1.3pt'+(',densely dashed' if c=='gap' else ''))
        dot(x+8,137,c);txt(x+21,137,desc,'anchor=west,text='+c)
    tex += [r'\end{tikzpicture}',
            r'\caption{\textbf{An aggregate near tie conceals opposite effects.} (A) Rows use only unmodified scores. Columns record which single-component patches produced double acceptance. Color gives the fraction in each row. (B) A multiplier of $-1$ reverses the vector, zero leaves the source unchanged and one applies the original change. End labels count successes. Both plots use the new generated answers.}',
            r'\label{fig:routes}',r'\end{figure*}']
    Path('tables/generated/routes_plot.tex').write_bytes(('\n'.join(tex)+'\n').encode('ascii'))
if __name__=='__main__':main()
