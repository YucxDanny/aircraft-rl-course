"""Create and verify the source-only archive without environments or weights."""
from pathlib import Path
import zipfile

def main():
    root=Path(__file__).resolve().parents[1]
    target=root.parent/(root.name+'-source.zip');staging=target.with_suffix('.zip.tmp')
    files=['docs/history/NVIDIA_HANDOFF.md','README.md','docs/history/AUDIT.md','docs/history/VERIFICATION.md','requirements.txt','pyproject.toml','.gitignore']
    for directory in ('aircraft_rl','scripts','tests','configs','launch','analysis','data','results'):
        files.extend(str(p.relative_to(root)) for p in (root/directory).rglob('*')
                     if p.is_file() and '__pycache__' not in p.parts and not p.name.startswith('.') and p.suffix in {'.py','.sh','.md','.json','.jsonl','.yaml','.png'})
    with zipfile.ZipFile(staging,'w',zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(files):archive.write(root/name,root.name+'/'+name)
    with zipfile.ZipFile(staging) as archive:
        if archive.testzip() is not None:raise ValueError('Archive integrity failure')
        for name in files:
            if archive.read(root.name+'/'+name)!=(root/name).read_bytes():raise ValueError('Source changed during packaging')
    staging.replace(target)
    print(f'Verified {len(files)} source files: {target}')

if __name__=='__main__':main()
