from audit import *
import tempfile
from pathlib import Path
def check():
    with tempfile.TemporaryDirectory() as root:
        src=Path(root)/'example.csv'
        dest=Path(root)/'outputs'
        rows=[]
        for i in range(7):
            row=dict.fromkeys(sizes+parts,0)
            row.update(dict(zip(meta,['A','1',1,1,2,1,0,62,'F',24])))
            row.update(id=str(i//2),side='RL'[i%2],visit='V00')
            rows.append(row)
        rows[0].update(size_MTA=2,fraction_MTA=3)
        rows[1].update(size_MTA=2,fraction_MTA=0)
        rows[2].update(size_MFP=3,fraction_MFP='')
        rows[3].update(size_MFP='')
        rows[4].update(pa_ok=0)
        rows[5].update(kl='')
        rows[6].update(size_LTC=1)
        pd.DataFrame(rows).to_csv(src,index=False)
        audit(src,dest)
        a=pd.read_csv(dest/'counts.csv').iloc[0]
        assert list(a[['knees','people','positives','positive_people','tibial_ge2','dominant_ge2','dominant_unknown']])==[4,3,3,2,2,1,1]
        for bad in [rows+[rows[0]], [dict(rows[0],size_MTC=-1)],[dict(rows[0],side='?')]]:
            pd.DataFrame(bad).to_csv(src,index=False)
            try: audit(src,Path(root)/'bad')
            except ValueError: continue
            raise AssertionError()
        print('Synthetic checks passed')
if __name__=='__main__': check()
