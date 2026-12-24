"""Local, read-only candidate search. Prints only table names and counts."""
from pathlib import Path
from collections import Counter
from zipfile import ZipFile, BadZipFile
import sys,re
stems=['kMRI_SQ_MOAKS_BICL00','kXR_SQ_BU00','AllClinical00','Enrollees','kMRI_FNIH_SQ_MOAKS_BICL00']
def norm(x):
    return re.sub('[^a-z0-9]','',x.lower())
def scan(root):
    hits=Counter()
    def match(name):
        p=Path(name)
        if p.suffix.lower() in ['.txt','.csv','.tsv','.sas7bdat','.xpt','.xlsx','.rds','.sav','.dta','.dat']:
            for key in stems:
                if norm(p.stem)==norm(key): hits[key]+=1
    if not root.is_dir(): raise SystemExit('Provide a valid raw data directory')
    for p in root.rglob('*'):
        if p.is_symlink() or not p.is_file(): continue
        if p.suffix.lower()=='.zip':
            try:
                with ZipFile(p) as z:
                    for f in z.namelist(): match(f)
            except (BadZipFile,OSError):
                hits['unreadable']+=1
        else: match(p.name)
    return hits
if __name__=='__main__':
    h=scan(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'data'/'raw')
    for s in stems: print(s,h[s],'candidate(s)' if h[s] else 'check download or alternate name')
    print('Unreadable ZIPs',h['unreadable'])
    print('Only filename matches, including first-level ZIP members. Verify dictionaries, release, nested archives and image manifests manually.')
