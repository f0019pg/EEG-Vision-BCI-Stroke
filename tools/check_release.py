"""Static source and public-release checks; does not run laboratory hardware."""
from pathlib import Path
import argparse, ast, hashlib, json, re, sys

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    ap.add_argument('--report',type=Path)
    args=ap.parse_args();root=args.root.resolve();errors=[];sources=[]
    forbidden={'.xdf','.fif','.npz','.npy','.pkl','.pickle','.pt','.pth','.xlsx','.xls','.docx','.pptx','.bundle'}
    private_paths=re.compile(r'[A-Za-z]:[\\/](?:Users|Global_patient)|/home/[^/\s]+/|/mnt/[a-z]/',re.I)
    token_patterns=[re.compile(r'gh[pousr]_[A-Za-z0-9]{30,}'),re.compile(r'github_pat_[A-Za-z0-9_]{40,}'),re.compile(r'-----BEGIN (?:RSA |OPENSSH )?PRIVATE KEY-----')]
    for p in sorted(root.rglob('*')):
        if not p.is_file() or '.git' in p.parts or '__pycache__' in p.parts:continue
        rel=p.relative_to(root).as_posix();data=p.read_bytes()
        if p.suffix.lower() in forbidden:errors.append({'file':rel,'error':'private/binary input type in public release'})
        if p.suffix.lower() not in {'.py','.md','.txt','.json','.csv','.toml','.yaml','.yml','.ps1','.mjs','.js'}:continue
        try:text=data.decode('utf-8-sig')
        except UnicodeDecodeError:errors.append({'file':rel,'error':'non-UTF8 text'});continue
        if p.suffix=='.py':
            try:ast.parse(text,filename=rel)
            except SyntaxError as e:errors.append({'file':rel,'error':str(e)})
        # The scanner contains these patterns by design.
        if p.resolve()!=Path(__file__).resolve():
            for n,line in enumerate(text.splitlines(),1):
                if private_paths.search(line):errors.append({'file':rel,'line':n,'error':'machine-specific absolute path'})
                if any(pat.search(line) for pat in token_patterns):errors.append({'file':rel,'line':n,'error':'credential-shaped text'})
        sources.append({'path':rel,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
    report={'passed':not errors,'checked_text_files':len(sources),'errors':errors,'files':sources,
            'scope':'Static syntax, source hashes, obvious local paths and credential patterns. Not a scientific rerun or complete privacy audit.'}
    if args.report:
        args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='files'},indent=2))
    return 0 if not errors else 1

if __name__=='__main__':sys.exit(main())
