"""Read the published supplementary tables by layout and verify each cell by its PDF coordinates."""
from pathlib import Path
import re, subprocess, tempfile, hashlib
from xml.etree import ElementTree
import pandas as pd
HERE=Path(__file__).resolve().parent
BETA="TAWYANFEKLLR"
PDF=HERE/"inputs/Liao_SI.pdf"
def wdoc(page,kind):
    return subprocess.check_output(["pdftotext","-f",str(page),"-l",str(page),kind,str(PDF),"-"])
def extract():
    if hashlib.md5(PDF.read_bytes()).hexdigest()!="989c30285d78ad93be52a8f8031eb84c":
        raise ValueError("Source supplement digest mismatch")
    txt=wdoc(4,"-layout").decode()
    words=ElementTree.fromstring(wdoc(4,"-bbox-layout"))
    words=[(w.text,(float(w.get("xMin"))+float(w.get("xMax")))/2,(float(w.get("yMin"))+float(w.get("yMax")))/2)
           for w in words.iter() if w.tag.endswith("}word")]
    aa="ACDEFHIKLMNPQRSTVWY"
    header={w[0]:w[1] for w in words if 214<w[2]<226 and w[0] in list(aa)}
    out=[]
    for line in txt.splitlines():
        fields=line.split()
        if len(fields)!=20 or not re.fullmatch("[A-Z]([1-9]|1[0-2])",fields[0]): continue
        row=fields[0];pos=int(row[1:]);wt=row[0]
        assert wt==BETA[pos-1]
        row_y=next(w[2] for w in words if w[0]==row)
        for to,token in zip(aa,fields[1:]):
            candidates=[w for w in words if abs(w[1]-header[to])<9 and abs(w[2]-row_y)<4]
            assert len(candidates)==1 and candidates[0][0]==token, (row,to,token,candidates)
            x,y=candidates[0][1:]
            typ="FP_ratio";value=None
            if to==wt: typ="repeated_parent";assert float(token)==1
            elif token=="--":typ="not_tested"
            elif token=="NB":typ="FP_NB"
            elif token.startswith("["):typ="SPR_ratio";value=float(token[1:-1])
            else:value=float(token)
            out.append(dict(site=pos,wt=wt,sub=to,variant=row+to,sequence=BETA[:pos-1]+to+BETA[pos:],
                            status=typ,ratio=value,original_token=token,
                            pdf_page=4,pdf_center_x_pt=round(x,2),pdf_center_y_pt=round(y,2)))
    t=pd.DataFrame(out)
    assert len(t)==12*19 and (t.status=="repeated_parent").sum()==12
    t.to_csv(HERE/"inputs/Liao_tableS1.csv",index=False)
    txt=wdoc(5,"-layout").decode()
    spr=[]
    for line in txt.splitlines():
        for name,kd,se in re.findall(r'(DPMI-\S+-OH|[A-Z]\d{1,2}[A-Z]-OH)\s+(\d+)±(\d+)',line):
            name="parent" if name.startswith("DPMI-") else name[:-3]
            spr.append(dict(variant=name,kd_nm=int(kd),sem_nm=int(se),replicates=3,assay="competition SPR",table="S2"))
    d=pd.DataFrame(spr)
    assert len(d)==14 and d.variant.is_unique
    d.to_csv(HERE/"inputs/Liao_tableS2.csv",index=False)
    obs=t[t.status=="SPR_ratio"].set_index("variant")
    for r in d.query("variant!='parent'").itertuples():assert abs(r.kd_nm/5590-obs.loc[r.variant,"ratio"])<0.007
    print(t.status.value_counts())
if __name__=="__main__":
    extract()
