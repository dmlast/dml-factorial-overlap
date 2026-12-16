"""Загрузка открытого IST и фиксированной версии upstream ARI; проверка исходных байтов."""
import hashlib,json,subprocess,urllib.request,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
URLS={'IST_corrected.csv':'eca52b56-6d1b-47b3-814a-0b7089f8c870','IST_variables.csv':'069dc665-f3c8-4c95-8ec0-bf6736e0c8ac','LICENSE.txt':'4ea1fbdb-9b64-4172-aa85-aa0f89dab6c4'}
def main():
    dest=ROOT/'data_raw/ist';dest.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((dest/'manifest.json').read_text())
    checks={f['file']:f['sha256'] for f in manifest['files']}
    for name,bit in URLS.items():
        p=dest/name
        if not p.exists():
            with urllib.request.urlopen('https://datashare.ed.ac.uk/server/api/core/bitstreams/'+bit+'/content',timeout=120) as r:p.write_bytes(r.read())
        h=hashlib.sha256(p.read_bytes()).hexdigest()
        if h!=checks[name]:raise ValueError(f'Изменились байты {name}: {h}')
    vendor=ROOT/'vendor/Multiagent_ARI';commit='01288b578a97e76cf30acfbb422ee6bdc4ee72a6'
    if not vendor.exists():
        vendor.parent.mkdir(exist_ok=True);subprocess.run(['git','clone','https://github.com/vnleonenko/Multiagent_ARI',str(vendor)],check=True)
        subprocess.run(['git','-C',str(vendor),'checkout','--detach',commit],check=True)
    found=subprocess.check_output(['git','-C',str(vendor),'rev-parse','HEAD'],text=True).strip()
    if found!=commit:raise ValueError('Нужен зафиксированный upstream commit '+commit)
    target=ROOT/'data_raw/ari_people.txt';shutil.copy2(vendor/'data/synthetic_sample_4000/people.txt',target)
    print('IST hashes and ARI commit verified')
if __name__=='__main__':main()
