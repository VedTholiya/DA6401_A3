import json
import sys

with open('MA23M021_A3_Attention.ipynb', 'r', encoding='utf-8') as f:
    data = json.load(f)

with open('extracted_torch.py', 'w', encoding='utf-8') as f:
    for cell in data['cells']:
        if cell['cell_type'] == 'code':
            f.write("".join(cell['source']) + "\n\n")
