# One-time preprocessing of CelebA into a uint8 tensor that main.py can load directly.
# Downloads the aligned CelebA images from a Hugging Face mirror (the official Google Drive
# links usually hit their download quota), center-crops to 140x140 and resizes to 64x64.
# Needs pyarrow on top of the main.py dependencies: pip install pyarrow
import io, os, sys, urllib.request
from multiprocessing import Pool
import torch
import pyarrow.parquet as pq
from PIL import Image

URL = 'https://huggingface.co/datasets/nielsr/CelebA-faces/resolve/main/data/train-0000{}-of-00003.parquet'
RAW = './data/celeba_hf'
OUT = './data/celeba64.pt'
SIZE, CROP = 64, 140
NUM_TRAIN, NUM_TEST = 162770, 19962 # sizes of the official train and test splits

def process(jpeg):
    im = Image.open(io.BytesIO(jpeg)).convert('RGB') # 178x218
    w, h = im.size
    l, t = (w - CROP) // 2, (h - CROP) // 2
    im = im.crop((l, t, l + CROP, t + CROP)).resize((SIZE, SIZE), Image.BICUBIC)
    return im.tobytes()

if __name__ == '__main__':
    os.makedirs(RAW, exist_ok=True)
    jpegs = []
    for i in range(3):
        path = f'{RAW}/train-{i}.parquet'
        if not os.path.exists(path):
            print(f'downloading {path}')
            urllib.request.urlretrieve(URL.format(i), path)
        jpegs += [x['bytes'] for x in pq.read_table(path).column('image').to_pylist()]
    assert len(jpegs) == 202599, len(jpegs)
    with Pool() as pool:
        imgs = pool.map(process, jpegs, chunksize=256)
    X = torch.frombuffer(bytearray(b''.join(imgs)), dtype=torch.uint8).view(-1, SIZE, SIZE, 3).permute(0, 3, 1, 2).contiguous()
    # the mirror keeps the original file order (000001.jpg, ...), so split like the official partition
    torch.save({'train': X[:NUM_TRAIN].clone(), 'test': X[-NUM_TEST:].clone()}, OUT)
    print(f'wrote {OUT}: train {NUM_TRAIN}, test {NUM_TEST}, {SIZE}x{SIZE}')
